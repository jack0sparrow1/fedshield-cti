"""
eval/robust_aggregation_baselines.py -- FLTrust (C4-v2) against the standard robust-aggregation
rules, under the identical 1-of-3 label-flip attack.

Why this exists
---------------
`eval/m1_cyber/byzantine_detection.py` shows FLTrust recovers the F1 a label-flipper destroys.
It does not show that FLTrust was *necessary* -- a reviewer's first question is "why not Krum?".
This script answers it by running Krum, Multi-Krum, coordinate-wise trimmed mean, coordinate-wise
median, undefended FedAvg, and FLTrust through the SAME harness, attack, seeds and metric code.

The structural point the numbers make
-------------------------------------
The classical rules are peer-statistical: they assume the honest majority clusters and the
attacker is the outlier. Cross-organisational CTI breaks both halves of that assumption.

  * **n = 3 clients.** Krum's guarantee needs n >= 2f + 3, i.e. n >= 5 for a single attacker. At
    n = 3 the selection score is a sum over the n - f - 2 = 0 nearest neighbours -- undefined. We
    clamp k to 1 and report the arm, clearly labelled, because "Krum is inapplicable here" is
    itself the finding, not a reason to omit the row.
  * **Trimmed mean with beta = 1 at n = 3 IS the coordinate-wise median** -- trimming the max and
    the min of three values leaves the middle one. Both arms are run anyway and asserted to
    coincide, so the collapse is demonstrated rather than asserted.
  * **The honest clients do not cluster.** Under the `attack_family` split each org is a
    specialist, so the genuine update-space outlier is the honest hard Org A, not the attacker --
    the finding `redteam.py` established for the peer-distance monitor. Peer-statistical rules
    inherit that failure; FLTrust does not, because its reference is a server-side clean root
    rather than the other clients.

Every rule is scored on the same three things: the pooled test F1 it salvages, the effective
aggregation weight it hands the attacker (0 = fully excluded), and whether it *attributes* the
attack to the right client -- an audit requirement, not just a robustness one.

Usage:
  python eval/robust_aggregation_baselines.py --rules all --rounds 15
  python eval/robust_aggregation_baselines.py --rules fltrust,krum --no-control
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
M1_DIR = REPO_ROOT / "eval" / "m1_cyber"
sys.path.insert(0, str(M1_DIR))
sys.path.insert(0, str(REPO_ROOT / "graph"))

import baseline_eval as base       # noqa: E402
import byzantine_detection as bz   # noqa: E402
import federated_eval as fed       # noqa: E402
import graph_schema as gs          # noqa: E402
import redteam                     # noqa: E402

EPS = 1e-12

RULES = {
    "fedavg":       "undefended size-uniform FedAvg (reference: what the attack does unopposed)",
    "krum":         "Krum (Blanchard et al. 2017): pick the single client minimising the sum of "
                    "squared distances to its k nearest peers; k = max(1, n-f-2)",
    "multikrum":    "Multi-Krum: average the m = n-f lowest-scoring clients",
    "trimmed_mean": "coordinate-wise trimmed mean, beta = 1 (drop per-coordinate max and min)",
    "median":       "coordinate-wise median",
    "fltrust":      "FLTrust (Cao et al. 2021) on a clean server root; ours (C4-v2)",
}


# ---------------------------------------------------------------------------
# Aggregation rules. Each returns (new_global_state, effective_weight_per_client).
#
# `effective weight` is defined uniformly so the rules are comparable: for the scalar
# rules it is the coefficient the client's update carries into the aggregate; for the
# coordinate-wise rules there is no such scalar, so it is the FRACTION OF COORDINATES on
# which that client's value survived. Both are in [0,1] and sum to ~1 across clients.
# ---------------------------------------------------------------------------

def _pairwise_sq(deltas: Dict[str, np.ndarray], orgs: List[str]) -> Dict[str, Dict[str, float]]:
    return {a: {b: float(np.sum((deltas[a] - deltas[b]) ** 2)) for b in orgs if b != a}
            for a in orgs}


def _krum_scores(deltas, orgs, f: int) -> Tuple[Dict[str, float], int]:
    """Krum score: sum of squared distances to the k nearest peers.

    The textbook k is n - f - 2, which is 0 at n = 3, f = 1 -- the rule is undefined at this
    client count. We clamp to 1 and record `k` in the output so the degeneracy is visible in
    the JSON rather than hidden behind a number.
    """
    n = len(orgs)
    k = max(1, n - f - 2)
    d = _pairwise_sq(deltas, orgs)
    return {o: float(np.sum(sorted(d[o].values())[:k])) for o in orgs}, k


def _apply_scalar_weights(global_state, client_states, w: Dict[str, float], torch):
    """global + sum_i w_i * (client_i - global), over float params only."""
    out = {}
    orgs = list(w)
    for key, ref in global_state.items():
        if not ref.is_floating_point():
            out[key] = client_states[orgs[0]][key].clone()
            continue
        acc = ref.to(torch.float64).clone()
        for o in orgs:
            acc += w[o] * (client_states[o][key].to(torch.float64) - ref.to(torch.float64))
        out[key] = acc.to(ref.dtype)
    return out


def _coordinatewise(global_state, client_states, orgs, torch, mode: str):
    """Coordinate-wise median / trimmed-mean over the client STATES.

    Also counts, per client, the fraction of float coordinates on which that client's value
    was the surviving one -- the only meaningful analogue of an aggregation weight here.
    """
    out, survived, total = {}, {o: 0 for o in orgs}, 0
    for key, ref in global_state.items():
        if not ref.is_floating_point():
            out[key] = client_states[orgs[0]][key].clone()
            continue
        stack = torch.stack([client_states[o][key].to(torch.float64) for o in orgs], dim=0)
        if mode == "median":
            agg = stack.median(dim=0).values
        else:  # trimmed mean, beta = 1
            n = stack.shape[0]
            if n <= 2:
                agg = stack.mean(dim=0)
            else:
                srt, _ = stack.sort(dim=0)
                agg = srt[1:n - 1].mean(dim=0)
        out[key] = agg.to(ref.dtype)
        # attribution bookkeeping: whose value is the aggregate closest to, coordinate-wise
        diff = (stack - agg.unsqueeze(0)).abs()
        winner = diff.argmin(dim=0).reshape(-1)
        total += winner.numel()
        counts = torch.bincount(winner, minlength=len(orgs))
        for i, o in enumerate(orgs):
            survived[o] += int(counts[i].item())
    frac = {o: (survived[o] / total if total else 0.0) for o in orgs}
    return out, frac


def aggregate(rule: str, global_state, client_states, deltas, orgs, args, torch,
              ref_flat=None, ref_norm=None) -> Tuple[Dict, Dict[str, float], Dict]:
    """Dispatch. Returns (new_state, effective_weights, diagnostics)."""
    diag: Dict = {}

    if rule == "fedavg":
        w = {o: 1.0 / len(orgs) for o in orgs}
        return _apply_scalar_weights(global_state, client_states, w, torch), w, diag

    if rule in ("krum", "multikrum"):
        scores, k = _krum_scores(deltas, orgs, args.num_byzantine)
        diag = {"krum_scores": {o: round(scores[o], 6) for o in orgs}, "krum_k": k,
                "krum_well_posed": len(orgs) >= 2 * args.num_byzantine + 3}
        ranked = sorted(orgs, key=lambda o: scores[o])
        m = 1 if rule == "krum" else max(1, len(orgs) - args.num_byzantine)
        chosen = ranked[:m]
        diag["selected"] = chosen
        w = {o: (1.0 / m if o in chosen else 0.0) for o in orgs}
        return _apply_scalar_weights(global_state, client_states, w, torch), w, diag

    if rule in ("median", "trimmed_mean"):
        new_state, frac = _coordinatewise(global_state, client_states, orgs, torch, rule)
        return new_state, frac, diag

    if rule == "fltrust":
        cos = {o: bz._cosine(deltas[o], ref_flat) for o in orgs}
        trust = {o: max(0.0, cos[o]) for o in orgs}
        s = sum(trust.values())
        diag = {"cosine_to_reference": {o: round(cos[o], 4) for o in orgs},
                "flagged": [o for o in orgs if cos[o] < args.abs_threshold]}
        w = {o: ((trust[o] / s) * (ref_norm / (float(np.linalg.norm(deltas[o])) + EPS))
                 if s > EPS else 0.0) for o in orgs}
        new_state = _apply_scalar_weights(global_state, client_states, w, torch)
        # report the trust share, not the norm-rescaled coefficient, as the comparable weight
        share = {o: (trust[o] / s if s > EPS else 0.0) for o in orgs}
        return new_state, share, diag

    raise ValueError(f"unknown rule {rule}")


# ---------------------------------------------------------------------------
# One (rule, scenario) run
# ---------------------------------------------------------------------------

def run_rule(rule: str, org_data: Dict, args, device, attacker: str | None) -> Dict:
    torch, _, _ = base._import_torch()
    orgs = list(gs.ORG_IDS)

    metadata = org_data["A"].metadata()
    model = base.build_model(metadata, args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():
        model(org_data["A"].x_dict, org_data["A"].edge_index_dict)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    weights = {o: base.class_weights_tensor(org_data[o]["flow_session"].y,
                                            org_data[o]["flow_session"].train_mask).to(device)
               for o in orgs}

    per_round: List[Dict] = []
    best_val, best_state, best_round = -1.0, None, 0
    from sklearn.metrics import f1_score

    for rnd in range(1, args.rounds + 1):
        client_states = {}
        for o in orgs:
            model.load_state_dict(global_state)
            fed._local_steps(model, org_data[o], weights[o], args.lr, args.weight_decay,
                             args.local_epochs)
            client_states[o] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        deltas = {o: redteam._flatten_update(client_states[o], global_state) for o in orgs}
        ref_flat = ref_norm = None
        if rule == "fltrust":
            ref_state = bz._reference_state(global_state, org_data, weights, args, device)
            ref_flat = redteam._flatten_update(ref_state, global_state)
            ref_norm = float(np.linalg.norm(ref_flat))

        global_state, eff_w, diag = aggregate(rule, global_state, client_states, deltas,
                                              orgs, args, torch, ref_flat, ref_norm)
        model.load_state_dict(global_state)

        yt, yp, _ = fed._pooled_arrays(model, org_data, "val_mask")
        gval = float(f1_score(yt, yp, pos_label=1, zero_division=0))
        if gval > best_val:
            best_val, best_round = gval, rnd
            best_state = {k: v.clone() for k, v in global_state.items()}

        lowest = min(orgs, key=lambda o: eff_w[o])
        rec = {
            "round": rnd,
            "pooled_val_f1": round(gval, 4),
            "effective_weight": {o: round(eff_w[o], 4) for o in orgs},
            "lowest_weight_client": lowest,
            # attribution: does the rule single out the actual attacker as least-trusted?
            "attribution": bool(attacker is not None and lowest == attacker
                                and eff_w[lowest] < min(eff_w[o] for o in orgs if o != attacker)),
            # suppression of an honest client: any honest client given (near) zero weight
            "honest_suppressed": bool(any(eff_w[o] <= 1e-6 for o in orgs if o != attacker)),
            **diag,
        }
        per_round.append(rec)
        if rnd == 1 or rnd % 5 == 0:
            print(f"      round {rnd:3d}  val_f1 {gval:.4f}  w "
                  + " ".join(f"{o}={eff_w[o]:.2f}" for o in orgs))

    model.load_state_dict(best_state if best_state is not None else global_state)
    test = redteam.eval_global(model, org_data)
    atk_w = ([r["effective_weight"][attacker] for r in per_round] if attacker else [])
    honest_w = [r["effective_weight"][o] for r in per_round for o in orgs if o != attacker]

    return {
        "rule": rule,
        "description": RULES[rule],
        "attacker": attacker,
        "best_round": best_round,
        "best_pooled_val_f1": round(best_val, 4),
        "test": test,
        "pooled_f1": test["pooled_f1"],
        "attribution_accuracy": bz._rate(per_round, "attribution") if attacker else None,
        "honest_suppression_rate": bz._rate(per_round, "honest_suppressed"),
        "attacker_weight_mean": round(float(np.mean(atk_w)), 4) if atk_w else None,
        "honest_weight_mean": round(float(np.mean(honest_w)), 4) if honest_w else None,
        "per_round": per_round,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Robust-aggregation baselines vs FLTrust (C4-v2)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--rules", default="all", help="comma-separated, or 'all'")
    p.add_argument("--attacker", default="B", choices=("A", "B", "C"))
    p.add_argument("--num-byzantine", type=int, default=1, help="f, assumed by Krum/Multi-Krum")
    p.add_argument("--flip-fraction", type=float, default=1.0)
    p.add_argument("--abs-threshold", type=float, default=0.2)
    p.add_argument("--control", dest="control", action="store_true", default=True)
    p.add_argument("--no-control", dest="control", action="store_false")
    p.add_argument("--control-rules", default=None,
                   help="subset of --rules to also run clean (default: all of them). The clean "
                        "run only tells you something for rules that CAN exclude a client, so "
                        "it is skippable for the coordinate-wise ones to save compute.")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--local-epochs", type=int, default=3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true",
                   help="load an existing --out file and merge into it instead of overwriting. "
                        "Each (rule, scenario) is checkpointed as it finishes, so a killed sweep "
                        "resumes by re-running only the arms that are missing.")
    p.add_argument("--skip-done", action="store_true",
                   help="with --resume, skip any arm already present in the loaded file")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "results" / "robust_aggregation.json")
    return p.parse_args()


def main() -> None:
    torch, _, _ = base._import_torch()
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    rules = list(RULES) if args.rules == "all" else [r.strip() for r in args.rules.split(",")]
    unknown = [r for r in rules if r not in RULES]
    if unknown:
        raise SystemExit(f"Unknown rule(s): {unknown}. Choose from {list(RULES)}")
    control_rules = ({r.strip() for r in args.control_rules.split(",")}
                     if args.control_rules else None)

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(f"Graph dir not found: {graph_dir}. Build graphs first.")
    device = torch.device(args.device)

    print(f"Robust-aggregation comparison on {cfg.name} [{args.partition}{suffix}]")
    print(f"  attacker=Org {args.attacker}  f={args.num_byzantine}  n={len(gs.ORG_IDS)}  "
          f"rounds={args.rounds}")
    if len(gs.ORG_IDS) < 2 * args.num_byzantine + 3:
        print(f"  NOTE: n={len(gs.ORG_IDS)} < 2f+3={2 * args.num_byzantine + 3} -- Krum's "
              f"guarantee does not hold at this client count; see the JSON's krum_well_posed flag")

    out: Dict = {
        "dataset": cfg.name, "partition": args.partition, "attacker": args.attacker,
        "num_clients": len(gs.ORG_IDS), "num_byzantine_assumed": args.num_byzantine,
        "krum_well_posed": len(gs.ORG_IDS) >= 2 * args.num_byzantine + 3,
        "hyperparams": {"rounds": args.rounds, "local_epochs": args.local_epochs,
                        "lr": args.lr, "seed": args.seed},
        "attacked": {}, "control": {},
    }
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        out["attacked"].update(prev.get("attacked", {}))
        out["control"].update(prev.get("control", {}))
        print(f"  resumed: {len(out['attacked'])} attacked / {len(out['control'])} control "
              f"arms already on disk")

    for rule in rules:
        if args.skip_done and rule in out["attacked"]:
            print(f"\n=== {rule} :: attacked ALREADY DONE, skipping ===")
        else:
            print(f"\n=== {rule} :: attacked (Org {args.attacker} flips all train labels) ===")
            torch.manual_seed(args.seed); np.random.seed(args.seed)
            rng = np.random.default_rng(args.seed)
            org_data = redteam.load_all(graph_dir, device)
            redteam.flip_train_labels(org_data[args.attacker], args.flip_fraction, rng)
            t0 = time.time()
            res = run_rule(rule, org_data, args, device, attacker=args.attacker)
            res["seconds"] = round(time.time() - t0, 1)
            out["attacked"][rule] = res
            print(f"    pooled_f1={res['pooled_f1']:.4f}  "
                  f"attribution={res['attribution_accuracy']}  "
                  f"attacker_w={res['attacker_weight_mean']}  ({res['seconds']}s)")
            del org_data
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")   # checkpoint

        want_control = args.control and (control_rules is None or rule in control_rules)
        if want_control and args.skip_done and rule in out["control"]:
            print(f"=== {rule} :: control ALREADY DONE, skipping ===")
        elif want_control:
            print(f"=== {rule} :: control (all honest; any exclusion is a false positive) ===")
            torch.manual_seed(args.seed); np.random.seed(args.seed)
            clean = redteam.load_all(graph_dir, device)
            t0 = time.time()
            cres = run_rule(rule, clean, args, device, attacker=None)
            cres["seconds"] = round(time.time() - t0, 1)
            out["control"][rule] = cres
            print(f"    clean pooled_f1={cres['pooled_f1']:.4f}  "
                  f"honest_suppression={cres['honest_suppression_rate']}  ({cres['seconds']}s)")
            del clean
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Summarise everything on disk, not just this invocation's rules, so a resumed sweep
    # produces the same file a single uninterrupted run would have.
    done = [r for r in RULES if r in out["attacked"]]

    # trimmed_mean with beta=1 at n=3 IS the coordinate-wise median; assert rather than assume
    if {"median", "trimmed_mean"} <= set(done):
        a = out["attacked"]["median"]["pooled_f1"]
        b = out["attacked"]["trimmed_mean"]["pooled_f1"]
        out["trimmed_mean_equals_median"] = bool(abs(a - b) < 1e-9)
        out["trimmed_mean_equals_median_note"] = (
            f"beta=1 trimming of n={len(gs.ORG_IDS)} values leaves the middle one, so the two "
            f"rules are identical by construction at this client count "
            f"(pooled F1 {a:.4f} vs {b:.4f})")

    out["summary"] = {
        r: {"attacked_pooled_f1": out["attacked"][r]["pooled_f1"],
            "clean_pooled_f1": out["control"].get(r, {}).get("pooled_f1"),
            "attribution_accuracy": out["attacked"][r]["attribution_accuracy"],
            "attacker_weight_mean": out["attacked"][r]["attacker_weight_mean"],
            "honest_suppression_rate_clean": out["control"].get(r, {}).get(
                "honest_suppression_rate")}
        for r in done
    }
    if "fedavg" in done:
        undef = out["attacked"]["fedavg"]["pooled_f1"]
        clean_undef = out["control"].get("fedavg", {}).get("pooled_f1")
        for r in done:
            out["summary"][r]["recovery_vs_undefended"] = round(
                out["attacked"][r]["pooled_f1"] - undef, 4)
            # the standing cost of running the rule when nobody is attacking
            cr = out["summary"][r]["clean_pooled_f1"]
            out["summary"][r]["clean_cost_vs_fedavg"] = (
                round(cr - clean_undef, 4) if (cr is not None and clean_undef is not None) else None)

    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n" + "=" * 104)
    print(f"{'rule':14s} {'attacked F1':>12s} {'clean F1':>10s} {'recovery':>9s} "
          f"{'clean cost':>11s} {'attrib':>7s} {'attacker w':>11s}")
    print("-" * 104)
    for r in sorted(done, key=lambda r: -out["summary"][r]["attacked_pooled_f1"]):
        s = out["summary"][r]
        cf = "n/a" if s["clean_pooled_f1"] is None else f"{s['clean_pooled_f1']:.4f}"
        rec, cc = s.get("recovery_vs_undefended"), s.get("clean_cost_vs_fedavg")
        print(f"{r:14s} {s['attacked_pooled_f1']:12.4f} {cf:>10s} "
              f"{'n/a' if rec is None else f'{rec:+.4f}':>9s} "
              f"{'n/a' if cc is None else f'{cc:+.4f}':>11s} "
              f"{str(s['attribution_accuracy']):>7s} {str(s['attacker_weight_mean']):>11s}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
