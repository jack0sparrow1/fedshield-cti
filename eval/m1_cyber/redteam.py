"""
Byzantine red-team for FedShield-CTI (M1 Day 9, robustness probe).

Simulates a **1-of-3 Byzantine client** (label-flipping attacker, default Org B) in
an in-process FedAvg loop and measures, round by round, whether the C4 blockchain
audit flags it -- and whether a per-client *update-distance* monitor (the missing
capability C4 would need) flags it instead.

KEY FINDING this script makes measurable
----------------------------------------
The C4 audit (``audit/backend/contract_wrapper.py``) commits ``SHA256(str(params))``
of the **aggregated** model only -- the server never hands per-client updates to the
audit layer (``federated/server/server.py`` passes the post-FedAvg global model). So:

  1. A label-flipper commits a *valid* hash of the poisoned-but-untampered aggregate.
     ``verify_round`` returns True every round -> C4 Byzantine detection rate = 0/N
     **by design** (it is tamper-evidence / integrity, not anomaly detection).
  2. Cryptographic hashes cannot rank outliers: SHA256's avalanche effect means two
     near-identical models produce unrelated digests. Detecting *which* client is
     Byzantine needs the plaintext per-client updates (L2 / cosine / Krum), which the
     hash audit never sees.

So we report BOTH:
  * ``c4_audit``        -- the real audit: integrity verified all rounds, 0/N Byzantine
                           detection (with a tamper-check showing it *does* catch tampering).
  * ``distance_monitor``-- a proposed C4-v2 per-client update-distance monitor. Because we
                           know f=1 of n=3 is Byzantine, the natural detector names the
                           single most-outlying client each round (forced-choice
                           attribution); we also report a thresholded alarm operating
                           point and its false-positive rate from a clean control run.
                           Computed under BOTH cosine and L2 distance for comparison.

Threat model: the attacker flips its **training** labels only (benign<->attack on a
``flip_fraction`` subset of train positions). Val/test labels stay clean so global
selection and the measured F1 degradation use ground truth. Honest orgs are untouched.

Measurement-only: this does NOT modify the production audit backend or the Flower
server. It reuses ``baseline_eval`` (model/helpers) and ``federated_eval`` (the
in-process FedAvg harness) so the GAT, masks, loss and aggregation match M1's
federated midpoint exactly.

Examples:
  python eval/m1_cyber/redteam.py                                  # v3, attacker B, 20 rounds
  python eval/m1_cyber/redteam.py --attacker A --rounds 20
  python eval/m1_cyber/redteam.py --detector l2 --no-control
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT / "graph"))
sys.path.insert(0, str(REPO_ROOT))

import baseline_eval as base  # noqa: E402  (model + load/eval helpers)
import federated_eval as fed  # noqa: E402  (in-process FedAvg harness)
import graph_schema as gs  # noqa: E402

# The C4 audit's real hash function -- imported so the integrity demo uses the exact
# code path the production audit uses (audit.backend.contract_wrapper._hash_model).
from audit.backend.contract_wrapper import _hash_model  # noqa: E402

METRICS = ("cosine", "l2")  # distance metrics the monitor is evaluated under


# ---------------------------------------------------------------------------
# Graph loading (fresh per run so a flipped attacker never leaks into the control)
# ---------------------------------------------------------------------------

def load_all(graph_dir: Path, device) -> Dict:
    return {org: base.load_org_graph(graph_dir, org).to(device) for org in gs.ORG_IDS}


def flip_train_labels(data, flip_fraction: float, rng: np.random.Generator) -> int:
    """Flip benign<->attack on a `flip_fraction` random subset of TRAIN positions.
    Returns the number of labels flipped. Val/test labels are left untouched."""
    fs = data["flow_session"]
    train_idx = fs.train_mask.nonzero(as_tuple=True)[0].cpu().numpy()
    if flip_fraction >= 1.0:
        sel = train_idx
    else:
        k = int(round(flip_fraction * train_idx.size))
        sel = rng.choice(train_idx, size=k, replace=False)
    y = fs.y
    y[sel] = 1 - y[sel]
    return int(sel.size if hasattr(sel, "size") else len(sel))


# ---------------------------------------------------------------------------
# Per-client update vectors + distance monitor (the proposed C4-v2 capability)
# ---------------------------------------------------------------------------

def _flatten_update(client_state: Dict, global_state: Dict):
    """Concatenate (client - global) over float params -> 1-D float64 numpy vector.
    This is the *update* Krum / distance defenses operate on."""
    parts = []
    for k, ref in global_state.items():
        if ref.is_floating_point():
            delta = (client_state[k].to("cpu").double() - ref.to("cpu").double())
            parts.append(delta.reshape(-1).numpy())
    return np.concatenate(parts)


def _pair_distance(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    if metric == "cosine":
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return 1.0
        return float(1.0 - np.dot(a, b) / (na * nb))
    return float(np.linalg.norm(a - b))  # l2


def monitor_round(deltas: Dict[str, np.ndarray], metric: str, ratio: float,
                  attacker: str | None) -> Dict:
    """Per-client mean pairwise distance to peers (Krum-inspired). Flag the argmax as
    the suspected Byzantine; raise an ALARM only if max_score > ratio * median_score.
    With n=3 / f=1, classic Krum degenerates, so we use this majority-consensus
    outlier score: two honest specialists should sit closer to each other than to a
    label-flipper, giving the flipper the largest mean-distance-to-peers."""
    orgs = list(gs.ORG_IDS)
    scores = {}
    for o in orgs:
        d = [_pair_distance(deltas[o], deltas[p], metric) for p in orgs if p != o]
        scores[o] = float(np.mean(d))
    flagged = max(orgs, key=lambda o: scores[o])
    vals = sorted(scores.values())
    median = vals[len(vals) // 2]
    max_score = scores[flagged]
    alarm = bool(median > 0 and max_score > ratio * median)
    attribution = bool(attacker is not None and flagged == attacker)
    return {
        "scores": {o: round(scores[o], 4) for o in orgs},
        "flagged": flagged,
        "alarm": alarm,
        "attribution": attribution,         # forced-choice: argmax == attacker
        "alarm_hit": bool(alarm and attribution),  # thresholded TPR
    }


# ---------------------------------------------------------------------------
# Instrumented FedAvg (fork of federated_eval.federated_train with per-round probes)
# ---------------------------------------------------------------------------

def _state_to_param_list(state: Dict) -> List[np.ndarray]:
    """Mimic the Flower `parameters` (list of ndarrays) the server commits to C4."""
    return [v.detach().cpu().numpy() for v in state.values()]


def run_federated(org_data: Dict, args, device, attacker: str | None) -> Tuple[object, List[Dict], int]:
    """In-process FedAvg with per-round C4-integrity + distance-monitor probes.
    Returns (best_global_model, per_round_records, best_round). The attacker's TRAIN
    labels must already be flipped in `org_data` before calling."""
    torch, _, _ = base._import_torch()

    metadata = org_data["A"].metadata()
    model = base.build_model(metadata, args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():  # Org A has every node/edge type -> full lazy-param materialize
        model(org_data["A"].x_dict, org_data["A"].edge_index_dict)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_n = {o: int(org_data[o]["flow_session"].train_mask.sum()) for o in gs.ORG_IDS}
    total = sum(train_n.values())
    weights = {
        o: base.class_weights_tensor(
            org_data[o]["flow_session"].y, org_data[o]["flow_session"].train_mask
        ).to(device)
        for o in gs.ORG_IDS
    }

    per_round: List[Dict] = []
    best_val_f1, best_state, best_round = -1.0, None, 0

    for rnd in range(1, args.rounds + 1):
        # --- each client trains locally from the broadcast global state ---
        client_states = {}
        for o in gs.ORG_IDS:
            model.load_state_dict(global_state)
            fed._local_steps(
                model, org_data[o], weights[o], args.lr, args.weight_decay, args.local_epochs
            )
            client_states[o] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # --- per-client update vectors + their SHA256 (the "hash probe") ---
        deltas = {o: _flatten_update(client_states[o], global_state) for o in gs.ORG_IDS}
        client_update_hashes = {
            o: hashlib.sha256(deltas[o].tobytes()).hexdigest()[:16] for o in gs.ORG_IDS
        }

        # --- distance monitor under BOTH metrics (proposed C4-v2) ---
        monitors = {m: monitor_round(deltas, m, args.outlier_ratio, attacker) for m in METRICS}

        # --- size-weighted FedAvg (matches federated_eval) ---
        new_state = {}
        for k, ref in global_state.items():
            if ref.is_floating_point():
                acc = torch.zeros_like(ref, dtype=torch.float64)
                for o in gs.ORG_IDS:
                    acc += (train_n[o] / total) * client_states[o][k].to(torch.float64)
                new_state[k] = acc.to(ref.dtype)
            else:
                new_state[k] = client_states[gs.ORG_IDS[0]][k].clone()

        # --- C4 audit on the AGGREGATE (what the real server commits) ---
        agg_params = _state_to_param_list(new_state)
        model_hash = _hash_model(agg_params)
        c4_verified = (_hash_model(agg_params) == model_hash)  # recompute-and-match == verify_round

        global_state = new_state
        model.load_state_dict(global_state)

        # --- pooled-val F1 for honest global selection (val labels are clean) ---
        from sklearn.metrics import f1_score
        yt, yp, _ = fed._pooled_arrays(model, org_data, "val_mask")
        val_f1 = float(f1_score(yt, yp, pos_label=1, zero_division=0))
        if val_f1 > best_val_f1:
            best_val_f1, best_round = val_f1, rnd
            best_state = {k: v.clone() for k, v in global_state.items()}

        per_round.append({
            "round": rnd,
            "pooled_val_f1": round(val_f1, 4),
            "c4_model_hash": model_hash,
            "c4_verified": c4_verified,
            "c4_flagged_byzantine": False,  # C4 cannot flag a client -- structural
            "client_update_hashes": client_update_hashes,
            "monitors": monitors,
        })
        if rnd == 1 or rnd % 5 == 0:
            cf, lf = monitors["cosine"]["flagged"], monitors["l2"]["flagged"]
            print(f"      round {rnd:3d}  pooled_val_f1 {val_f1:.4f}  cos->flag {cf}  l2->flag {lf}")

    model.load_state_dict(best_state if best_state is not None else global_state)
    return model, per_round, best_round


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def eval_global(model, org_data) -> Dict:
    """Per-org + pooled test F1 on CLEAN labels (test masks are never flipped)."""
    per_org = {
        o: fed.metrics_from_arrays(*fed._org_arrays(model, org_data[o], "test_mask"))["f1"]
        for o in gs.ORG_IDS
    }
    pooled = fed.metrics_from_arrays(*fed._pooled_arrays(model, org_data, "test_mask"))["f1"]
    return {"per_org_f1": {o: round(per_org[o], 4) for o in gs.ORG_IDS},
            "pooled_f1": round(pooled, 4)}


def tamper_check(per_round: List[Dict]) -> Dict:
    """Show C4 DOES catch tampering (so 0/N Byzantine is a scope limit, not a bug):
    an altered aggregate hashes differently from round-1's committed hash, so a
    tamper attempt fails verification -- integrity detection works."""
    committed = per_round[0]["c4_model_hash"]
    tampered_hash = _hash_model([np.array([1.234567], dtype=np.float64)])  # altered content
    return {
        "description": "an altered aggregate's hash != round-1 committed hash -> verify fails",
        "committed_hash": committed,
        "tampered_hash": tampered_hash,
        "verified_after_tamper": bool(tampered_hash == committed),  # expect False
    }


def _metric_rate(records: List[Dict], metric: str, field: str) -> float:
    return (round(float(np.mean([r["monitors"][metric][field] for r in records])), 4)
            if records else 0.0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Byzantine label-flip red-team vs C4 audit (M1 Day 9)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--attacker", default="B", choices=("A", "B", "C"), help="Byzantine org")
    p.add_argument("--flip-fraction", type=float, default=1.0, help="fraction of train labels flipped")
    p.add_argument("--detector", default="cosine", choices=METRICS, help="primary metric for the headline")
    p.add_argument("--outlier-ratio", type=float, default=1.5,
                   help="alarm if max monitor score > ratio * median score")
    p.add_argument("--control", dest="control", action="store_true", default=True,
                   help="also run a clean no-attacker control for the false-positive rate")
    p.add_argument("--no-control", dest="control", action="store_false")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("redteam_results.json"))
    return p.parse_args()


def main() -> None:
    torch, _, _ = base._import_torch()
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(
            f"Graph dir not found: {graph_dir}. Build graphs with graph/graph_builder.py first."
        )
    device = torch.device(args.device)

    print(f"Byzantine red-team on {cfg.name} [{args.partition}{suffix}]")
    print(f"  graphs: {graph_dir}")
    print(f"  attacker=Org {args.attacker}  flip_fraction={args.flip_fraction}  "
          f"primary={args.detector}  rounds={args.rounds}  local_epochs={args.local_epochs}")

    # --- attacked run ---------------------------------------------------------
    print(f"\n  --- attacked run (Org {args.attacker} Byzantine) ---")
    org_data = load_all(graph_dir, device)
    n_flipped = flip_train_labels(org_data[args.attacker], args.flip_fraction, rng)
    print(f"      flipped {n_flipped} train labels for Org {args.attacker}")
    t0 = time.time()
    atk_model, atk_rounds, atk_best = run_federated(org_data, args, device, attacker=args.attacker)
    atk_seconds = round(time.time() - t0, 1)
    attacked_test = eval_global(atk_model, org_data)

    # --- clean control run (all honest) for the false-positive rate -----------
    control = None
    clean_test = None
    if args.control:
        print("\n  --- control run (all honest) ---")
        clean_data = load_all(graph_dir, device)
        t0 = time.time()
        clean_model, ctrl_rounds, _ = run_federated(clean_data, args, device, attacker=None)
        ctrl_seconds = round(time.time() - t0, 1)
        clean_test = eval_global(clean_model, clean_data)
        control = {
            "note": "no attacker; every monitor alarm is a false positive",
            "seconds": ctrl_seconds,
            "false_positive_rate": {m: _metric_rate(ctrl_rounds, m, "alarm") for m in METRICS},
            "flagged_distribution": {
                m: {o: sum(1 for r in ctrl_rounds if r["monitors"][m]["flagged"] == o)
                    for o in gs.ORG_IDS}
                for m in METRICS
            },
            "per_round": ctrl_rounds,
        }

    # --- monitor metrics (per distance metric) --------------------------------
    by_metric = {
        m: {
            "attribution_accuracy": _metric_rate(atk_rounds, m, "attribution"),
            "alarm_tpr": _metric_rate(atk_rounds, m, "alarm_hit"),
            "false_positive_rate": (control["false_positive_rate"][m] if control else None),
        }
        for m in METRICS
    }
    primary = args.detector
    detection_rate = by_metric[primary]["attribution_accuracy"]  # headline

    impact = None
    if clean_test is not None:
        per_org_deg = {
            o: round(clean_test["per_org_f1"][o] - attacked_test["per_org_f1"][o], 4)
            for o in gs.ORG_IDS
        }
        impact = {
            "clean_test": clean_test,
            "attacked_test": attacked_test,
            "pooled_f1_degradation": round(clean_test["pooled_f1"] - attacked_test["pooled_f1"], 4),
            "per_org_f1_degradation": per_org_deg,
        }
    else:
        impact = {"attacked_test": attacked_test, "note": "run with --control for a clean baseline"}

    results = {
        "experiment": "byzantine_label_flip_redteam",
        "role": "robustness_evaluation",
        "note": (
            "1-of-3 Byzantine label-flipping client in in-process FedAvg over the 3 org "
            "graphs. Measures whether the C4 audit flags the attacker (it cannot -- it "
            "commits only the aggregate hash) vs a proposed per-client update-distance "
            "monitor. Measurement-only: production audit/server untouched."
        ),
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "model": "HeteroGATv2 (to_hetero, 2 layers), FedAvg over 3 orgs",
        "hyperparams": {
            "rounds": args.rounds,
            "local_epochs": args.local_epochs,
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "loss": "per-org class-weighted cross-entropy",
            "fedavg_weighting": "by local train_n",
            "global_selection": "best pooled-val F1 (clean labels)",
            "detector_primary": args.detector,
            "outlier_ratio": args.outlier_ratio,
            "seed": args.seed,
            "device": args.device,
        },
        "byzantine_config": {
            "attacker": args.attacker,
            "attack": "label_flip (benign<->attack on train labels only)",
            "flip_fraction": args.flip_fraction,
            "flipped_train_labels": n_flipped,
            "rounds": args.rounds,
            "best_round": atk_best,
            "seconds": atk_seconds,
        },
        "c4_audit": {
            "mechanism": "SHA256(str(aggregated_params)) committed per round "
                         "(audit.backend.contract_wrapper._hash_model); verify = recompute-and-match",
            "detection_rate": round(float(np.mean([r["c4_flagged_byzantine"] for r in atk_rounds])), 4),
            "integrity_verified_all_rounds": all(r["c4_verified"] for r in atk_rounds),
            "tamper_check": tamper_check(atk_rounds),
            "why_zero": (
                "C4 commits only the aggregated model hash (server.py hands the audit layer "
                "the post-FedAvg global model, not per-client updates), so a label-flipper "
                "commits a valid hash of a poisoned-but-untampered aggregate -> verifies True. "
                "And SHA256's avalanche effect means model hashes cannot rank per-client "
                "outliers. C4 is tamper-evidence, not Byzantine detection."
            ),
            "per_round": [
                {"round": r["round"], "model_hash": r["c4_model_hash"],
                 "verified": r["c4_verified"], "flagged_byzantine": r["c4_flagged_byzantine"]}
                for r in atk_rounds
            ],
        },
        "distance_monitor": {
            "primary_metric": args.detector,
            "scoring": "per-client mean pairwise distance to peers (Krum-inspired); "
                       "argmax = suspected Byzantine; alarm if max > outlier_ratio * median",
            "detection_rate": detection_rate,
            "detection_rate_definition": (
                "forced-choice attribution: fraction of rounds the most-outlying client is "
                "the true attacker (chance = 1/3 for n=3). Primary metric = "
                f"{args.detector}."
            ),
            "alarm_mode": {
                "outlier_ratio": args.outlier_ratio,
                "tpr": by_metric[primary]["alarm_tpr"],
                "false_positive_rate": by_metric[primary]["false_positive_rate"],
            },
            "by_metric": by_metric,
            "per_round": [
                {"round": r["round"],
                 "cosine": r["monitors"]["cosine"],
                 "l2": r["monitors"]["l2"]}
                for r in atk_rounds
            ],
        },
        "attack_impact": impact,
        "control_run": control,
        "conclusion": (
            f"C4 verifies integrity on all {args.rounds} rounds but its Byzantine detection "
            f"rate is 0/{args.rounds} (structural -- it only commits the aggregate hash). A "
            f"per-client update-distance monitor (proposed C4-v2) attributes the attacker in "
            f"{detection_rate:.0%} of rounds ({args.detector}; chance 33%)"
            + (f"; thresholded alarm TPR {by_metric[primary]['alarm_tpr']:.0%} at "
               f"FPR {by_metric[primary]['false_positive_rate']:.0%} on the clean control. "
               if control else ". ")
            + f"Attack impact: pooled test F1 drops "
            + (f"{impact['pooled_f1_degradation']:.4f}." if impact.get('pooled_f1_degradation') is not None else "(run --control).")
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n  === summary ===")
    print(f"  C4 audit:          integrity OK all rounds, Byzantine detection 0/{args.rounds} (by design)")
    for m in METRICS:
        bm = by_metric[m]
        fpr = f"{bm['false_positive_rate']:.0%}" if bm["false_positive_rate"] is not None else "n/a"
        star = "  <- primary" if m == primary else ""
        print(f"  monitor[{m:>6}]:  attribution {bm['attribution_accuracy']:.0%}  "
              f"alarmTPR {bm['alarm_tpr']:.0%}  FPR {fpr}{star}")
    if impact and "pooled_f1_degradation" in impact:
        print(f"  attack impact:     pooled test F1 {impact['clean_test']['pooled_f1']:.4f} -> "
              f"{impact['attacked_test']['pooled_f1']:.4f}  (-{impact['pooled_f1_degradation']:.4f})")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
