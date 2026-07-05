"""
Byzantine DETECTION + defense for FedShield-CTI (C4-v2).

The red-team (`redteam.py`) established that (1) the C4 hash audit cannot detect a
label-flipping client (it commits only the aggregate hash -> 0/N by design) and
(2) a naive **peer-distance** monitor barely beats chance under the non-IID
attack-family split, because the genuine update-space outlier is the *honest* hard
Org A, not the attacker. This script implements a detector that actually works.

Method (FLTrust-style, Cao et al. 2021 + a validation-F1 cross-check)
--------------------------------------------------------------------
The coordinator holds a small **clean root set** (here: the clean pooled validation
split; val labels are never flipped). Each round it computes a **reference update**
by taking the same local steps from the broadcast global on the root set. Then per
client:

  * **trust = ReLU(cos(client_update, reference_update))** — a label-flipper optimizes
    the *flipped* objective, so its update points AWAY from the reference (cos <= 0 ->
    trust 0 -> flagged). Honest clients, even the hard non-IID Org A, keep cos > 0.
  * **validation F1** of the client's post-training model on the clean root — a
    flipper's model scores anomalously low (secondary, corroborating signal).

Aggregation is the **FLTrust robust rule** (trust-weighted, norm-normalized), which
both *excludes* the flipper (weight 0) and *recovers* the F1 the attack destroyed —
so this is detection AND mitigation. We report attribution / TPR / FPR against the
same 1-of-3 label-flip attack and, for contrast, the naive peer-distance monitor
(`redteam.monitor_round`).

Measurement-only: the production audit/server are untouched; this is the proposed
C4-v2 capability evaluated in the in-process FedAvg harness (reuses `baseline_eval`,
`federated_eval`, and `redteam`).

Examples:
  python eval/m1_cyber/byzantine_detection.py                     # v3, attacker B, 20 rounds
  python eval/m1_cyber/byzantine_detection.py --attacker A --rounds 20
  python eval/m1_cyber/byzantine_detection.py --dataset NF-ToN-IoT-v2 --out .../byzantine_detection_results_v2.json
"""

from __future__ import annotations

import argparse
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

import baseline_eval as base  # noqa: E402
import federated_eval as fed  # noqa: E402
import graph_schema as gs  # noqa: E402
import redteam  # noqa: E402  (flip_train_labels, load_all, monitor_round, _flatten_update)

TRUST_EPS = 1e-12


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < TRUST_EPS or nb < TRUST_EPS:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _reference_state(global_state: Dict, org_data: Dict, weights: Dict, args, device) -> Dict:
    """Train from the global on the CLEAN pooled VAL set (the server's root) with the
    same local-step budget clients use -> the trusted reference direction."""
    torch, _, _ = base._import_torch()
    from torch import nn

    model = base.build_model(org_data["A"].metadata(), args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():
        model(org_data["A"].x_dict, org_data["A"].edge_index_dict)
    model.load_state_dict(global_state)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n = len(gs.ORG_IDS)
    model.train()
    for _ in range(args.local_epochs):
        opt.zero_grad()
        for o in gs.ORG_IDS:
            data = org_data[o]
            fs = data["flow_session"]
            logits = model(data.x_dict, data.edge_index_dict)
            loss = nn.CrossEntropyLoss(weight=weights[o])(logits[fs.val_mask], fs.y[fs.val_mask]) / n
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _client_val_f1(client_state: Dict, org_data: Dict, args, device) -> float:
    """Pooled-val F1 of a client's post-training model on CLEAN labels."""
    torch, _, _ = base._import_torch()
    from sklearn.metrics import f1_score
    model = base.build_model(org_data["A"].metadata(), args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():
        model(org_data["A"].x_dict, org_data["A"].edge_index_dict)
    model.load_state_dict(client_state)
    yt, yp, _ = fed._pooled_arrays(model, org_data, "val_mask")
    return float(f1_score(yt, yp, pos_label=1, zero_division=0))


def run_fltrust(org_data: Dict, args, device, attacker: str | None) -> Tuple[object, List[Dict], int]:
    """In-process FedAvg replaced by FLTrust robust aggregation + per-round detection.
    Attacker's TRAIN labels must already be flipped in `org_data`."""
    torch, _, _ = base._import_torch()

    metadata = org_data["A"].metadata()
    model = base.build_model(metadata, args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():
        model(org_data["A"].x_dict, org_data["A"].edge_index_dict)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    weights = {
        o: base.class_weights_tensor(org_data[o]["flow_session"].y,
                                     org_data[o]["flow_session"].train_mask).to(device)
        for o in gs.ORG_IDS
    }

    per_round: List[Dict] = []
    best_val_f1, best_state, best_round = -1.0, None, 0
    orgs = list(gs.ORG_IDS)

    for rnd in range(1, args.rounds + 1):
        # 1) clients train locally from the broadcast global
        client_states = {}
        for o in orgs:
            model.load_state_dict(global_state)
            fed._local_steps(model, org_data[o], weights[o], args.lr, args.weight_decay, args.local_epochs)
            client_states[o] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # 2) server computes the trusted reference update on the clean root (pooled val)
        ref_state = _reference_state(global_state, org_data, weights, args, device)
        ref_flat = redteam._flatten_update(ref_state, global_state)
        ref_norm = float(np.linalg.norm(ref_flat))

        # 3) per-client trust = ReLU(cos(update, reference))
        deltas = {o: redteam._flatten_update(client_states[o], global_state) for o in orgs}
        cos = {o: _cosine(deltas[o], ref_flat) for o in orgs}
        trust = {o: max(0.0, cos[o]) for o in orgs}
        suspect = min(orgs, key=lambda o: cos[o])                        # lowest reference-cosine
        # Alarm rule: ABSOLUTE reference-cosine threshold. A label-flipper's update anti-aligns
        # with the clean reference, so its cosine collapses toward 0; honest clients -- even the
        # hard non-IID Org A -- keep cosine well above `abs_threshold`. Absolute (not relative-to-
        # peers) is what avoids the non-IID false positives the peer-distance monitor suffers.
        flagged = [o for o in orgs if cos[o] < args.abs_threshold]
        # cheap corroborating signal: clean-val F1 of ONLY the suspect (a flipper's model
        # scores anomalously low on clean labels). One pooled forward instead of n.
        suspect_val_f1 = _client_val_f1(client_states[suspect], org_data, args, device)
        # naive peer-distance monitor (for contrast; redteam's approach that fails under non-IID)
        peer = redteam.monitor_round(deltas, "cosine", args.outlier_ratio, attacker)

        # 4) FLTrust robust aggregation: global += sum_i (t_i/sum_t) * (||ref||/||d_i||) * d_i
        sumw = sum(trust.values())
        new_state = {}
        for k, ref in global_state.items():
            if ref.is_floating_point():
                acc = ref.to(torch.float64).clone()
                if sumw > TRUST_EPS:
                    for o in orgs:
                        di = client_states[o][k].to(torch.float64) - ref.to(torch.float64)
                        norm_o = float(np.linalg.norm(deltas[o])) + TRUST_EPS
                        scale = (trust[o] / sumw) * (ref_norm / norm_o)
                        acc += scale * di
                new_state[k] = acc.to(ref.dtype)
            else:
                new_state[k] = client_states[orgs[0]][k].clone()
        global_state = new_state
        model.load_state_dict(global_state)

        # 5) honest global selection on clean pooled val
        from sklearn.metrics import f1_score
        yt, yp, _ = fed._pooled_arrays(model, org_data, "val_mask")
        gval = float(f1_score(yt, yp, pos_label=1, zero_division=0))
        if gval > best_val_f1:
            best_val_f1, best_round = gval, rnd
            best_state = {k: v.clone() for k, v in global_state.items()}

        rec = {
            "round": rnd,
            "pooled_val_f1": round(gval, 4),
            "reference_norm": round(ref_norm, 6),
            "cosine_to_reference": {o: round(cos[o], 4) for o in orgs},
            "trust": {o: round(trust[o], 4) for o in orgs},
            "suspect_clean_val_f1": round(suspect_val_f1, 4),
            "flagged_byzantine": flagged,
            "suspect_lowest_trust": suspect,
            "fltrust_attribution": bool(attacker is not None and suspect == attacker),
            "fltrust_tpr_hit": bool(attacker is not None and attacker in flagged),
            "fltrust_fp": bool(any(o != attacker for o in flagged)) if attacker is not None
                           else bool(len(flagged) > 0),
            "peer_distance_flagged": peer["flagged"],   # contrast: redteam's naive monitor
            "peer_distance_attribution": peer["attribution"],
        }
        per_round.append(rec)
        if rnd == 1 or rnd % 5 == 0:
            print(f"      round {rnd:3d}  val_f1 {gval:.4f}  cos "
                  + " ".join(f"{o}={cos[o]:+.2f}" for o in orgs)
                  + f"  suspect={suspect}  flagged={flagged}")

    model.load_state_dict(best_state if best_state is not None else global_state)
    return model, per_round, best_round


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Byzantine DETECTION + FLTrust defense (C4-v2)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--attacker", default="B", choices=("A", "B", "C"))
    p.add_argument("--flip-fraction", type=float, default=1.0)
    p.add_argument("--outlier-ratio", type=float, default=1.5, help="for the contrast peer monitor")
    p.add_argument("--abs-threshold", type=float, default=0.2,
                   help="alarm: flag a client if its reference-cosine < this absolute value "
                        "(a label-flipper collapses toward 0; honest clients stay well above)")
    p.add_argument("--control", dest="control", action="store_true", default=True)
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
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("byzantine_detection_results.json"))
    return p.parse_args()


def _rate(records, field) -> float:
    return round(float(np.mean([r[field] for r in records])), 4) if records else 0.0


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
        raise FileNotFoundError(f"Graph dir not found: {graph_dir}. Build graphs first.")
    device = torch.device(args.device)

    print(f"Byzantine DETECTION (FLTrust C4-v2) on {cfg.name} [{args.partition}{suffix}]")
    print(f"  attacker=Org {args.attacker}  rounds={args.rounds}  local_epochs={args.local_epochs}")

    # --- attacked run (with detection + FLTrust defense) ---
    print(f"\n  --- attacked run (Org {args.attacker} label-flipper) ---")
    org_data = redteam.load_all(graph_dir, device)
    n_flipped = redteam.flip_train_labels(org_data[args.attacker], args.flip_fraction, rng)
    print(f"      flipped {n_flipped} train labels for Org {args.attacker}")
    t0 = time.time()
    atk_model, atk_rounds, atk_best = run_fltrust(org_data, args, device, attacker=args.attacker)
    atk_seconds = round(time.time() - t0, 1)
    atk_test = redteam.eval_global(atk_model, org_data)

    # --- clean control (for FPR) ---
    control = None
    if args.control:
        print("\n  --- control run (all honest; any flag is a false positive) ---")
        clean_data = redteam.load_all(graph_dir, device)
        t0 = time.time()
        clean_model, ctrl_rounds, _ = run_fltrust(clean_data, args, device, attacker=None)
        ctrl_seconds = round(time.time() - t0, 1)
        clean_test = redteam.eval_global(clean_model, clean_data)
        control = {
            "note": "no attacker; FLTrust should flag nobody and preserve F1",
            "seconds": ctrl_seconds,
            "false_positive_rate": _rate(ctrl_rounds, "fltrust_fp"),
            "clean_test": clean_test,
            "per_round": ctrl_rounds,
        }

    # FPR proxy from the attacked run itself: fraction of rounds an HONEST client is flagged
    # (a false positive) -- valid even without a separate control, and the relevant test
    # (honest clients alongside a real attacker).
    honest_fp_attacked = round(float(np.mean([
        1.0 if any(o != args.attacker and o in r["flagged_byzantine"] for o in gs.ORG_IDS) else 0.0
        for r in atk_rounds])), 4)

    fltrust = {
        "method": "FLTrust reference-cosine trust (Cao et al. 2021) on clean pooled-val root; "
                  "trust=ReLU(cos(update, reference)); robust trust-weighted norm-normalized aggregation",
        "abs_threshold": args.abs_threshold,
        "attribution_accuracy": _rate(atk_rounds, "fltrust_attribution"),
        "detection_tpr": _rate(atk_rounds, "fltrust_tpr_hit"),
        "honest_false_alarm_rate_attacked_run": honest_fp_attacked,
        "false_positive_rate": (control["false_positive_rate"] if control else honest_fp_attacked),
        "attacker_trust_mean": round(float(np.mean([r["trust"][args.attacker] for r in atk_rounds])), 4),
        "honest_trust_mean": round(float(np.mean(
            [r["trust"][o] for r in atk_rounds for o in gs.ORG_IDS if o != args.attacker])), 4),
        "suspect_clean_val_f1_mean": round(float(np.mean(
            [r["suspect_clean_val_f1"] for r in atk_rounds])), 4),
    }
    peer_contrast = {
        "method": "naive peer-distance monitor (redteam.py); fails under non-IID",
        "attribution_accuracy": _rate(atk_rounds, "peer_distance_attribution"),
    }

    defense = {"attacked_test_fltrust": atk_test}
    if control:
        defense["clean_test_fltrust"] = control["clean_test"]
        defense["fltrust_pooled_f1_gap_to_clean"] = round(
            control["clean_test"]["pooled_f1"] - atk_test["pooled_f1"], 4)
    # reference point: vanilla FedAvg under the same attack (from redteam_results if present).
    # Use the DATASET suffix (_v2), not the partition suffix, so v2 reads the v2 red-team file.
    ds_suffix = "_v2" if args.dataset.endswith("v2") else ""
    rt_path = EVAL_DIR / f"redteam_results{ds_suffix}.json"
    if rt_path.exists():
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        rt_attacker = rt.get("byzantine_config", {}).get("attacker") or rt.get("attacker")
        # the red-team baseline is attacker-specific; only compare when the attacker matches
        imp = rt.get("attack_impact", {}) if rt_attacker == args.attacker else {}
        if rt_attacker != args.attacker:
            defense["vanilla_reference_note"] = (
                f"no vanilla-FedAvg baseline for attacker {args.attacker} "
                f"(redteam_results is attacker {rt_attacker}); absolute FLTrust F1 reported instead")
        defense["vanilla_fedavg_attacked_pooled_f1"] = imp.get("attacked_test", {}).get("pooled_f1")
        defense["vanilla_fedavg_clean_pooled_f1"] = imp.get("clean_test", {}).get("pooled_f1")
        if defense["vanilla_fedavg_attacked_pooled_f1"] is not None:
            defense["fltrust_recovery_vs_vanilla"] = round(
                atk_test["pooled_f1"] - defense["vanilla_fedavg_attacked_pooled_f1"], 4)

    results = {
        "experiment": "byzantine_detection_fltrust_c4v2",
        "role": "robustness_defense",
        "note": (
            "Implements the Byzantine DETECTION the red-team showed C4 and peer-distance "
            "monitors cannot provide. A server-side clean root (pooled val) yields a reference "
            "update; per-client trust=ReLU(cos(update,ref)) flags the label-flipper and drives "
            "FLTrust robust aggregation (detection + mitigation). In-process harness; production "
            "audit/server untouched."
        ),
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "attacker": args.attacker,
        "flipped_train_labels": n_flipped,
        "rounds": args.rounds,
        "best_round": atk_best,
        "seconds": atk_seconds,
        "hyperparams": {
            "local_epochs": args.local_epochs, "hidden": args.hidden, "heads": args.heads,
            "dropout": args.dropout, "lr": args.lr, "weight_decay": args.weight_decay,
            "root_set": "clean pooled validation split", "seed": args.seed, "device": args.device,
        },
        "fltrust_detector": fltrust,
        "peer_distance_contrast": peer_contrast,
        "defense": defense,
        "attacked_per_round": atk_rounds,
        "control_run": control,
        "conclusion": (
            f"FLTrust reference-cosine detection attributes the label-flipper in "
            f"{fltrust['attribution_accuracy']:.0%} of rounds with TPR {fltrust['detection_tpr']:.0%}"
            + f" at FPR {fltrust['false_positive_rate']:.0%} (abs_threshold {args.abs_threshold})"
            + f" (attacker trust {fltrust['attacker_trust_mean']} vs honest "
            f"{fltrust['honest_trust_mean']}); the naive peer-distance monitor attributes only "
            f"{peer_contrast['attribution_accuracy']:.0%} (chance 33%). FLTrust aggregation also "
            f"defends: attacked pooled test F1 {atk_test['pooled_f1']}"
            + (f" vs vanilla-FedAvg-under-attack {defense.get('vanilla_fedavg_attacked_pooled_f1')}"
               if defense.get("vanilla_fedavg_attacked_pooled_f1") is not None else "")
            + "."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n  === summary ===")
    fpr = fltrust["false_positive_rate"]
    fpr_src = "control" if control else "honest-in-attacked"
    print(f"  FLTrust detection: attribution {fltrust['attribution_accuracy']:.0%}  "
          f"TPR {fltrust['detection_tpr']:.0%}  FPR {fpr:.0%} ({fpr_src})  "
          f"@ abs_threshold {args.abs_threshold}")
    print(f"  attacker trust {fltrust['attacker_trust_mean']} vs honest {fltrust['honest_trust_mean']}")
    print(f"  naive peer-distance attribution {peer_contrast['attribution_accuracy']:.0%} (chance 33%)")
    print(f"  defense: attacked pooled F1 {atk_test['pooled_f1']}"
          + (f" vs vanilla {defense.get('vanilla_fedavg_attacked_pooled_f1')}"
             if defense.get("vanilla_fedavg_attacked_pooled_f1") is not None else ""))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
