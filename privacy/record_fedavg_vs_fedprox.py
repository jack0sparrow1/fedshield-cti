"""
record_fedavg_vs_fedprox.py

Day 7, Task 2 — Record F1 and per-org variance: FedAvg vs FedProx.

Reads the round-by-round history already saved by
fedavg_vs_fedprox_ablation.py (Task 1) and produces the formal recorded
comparison: a clean table, per-round deltas, and a finalized record
appended into psi_results.json under a new "fedavg_vs_fedprox" section
so it sits alongside your other PSI/F1 metrics for Day 11's summary.py.

This does NOT re-run training — it reads what Task 1 already produced.
Run Task 1 first:

    python -m federated.server.fedavg_vs_fedprox_ablation --real --rounds N

Then record it:

    python -m privacy.record_fedavg_vs_fedprox
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict


def load_ablation_results(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run Task 1 first:\n"
            f"  python -m federated.server.fedavg_vs_fedprox_ablation --real --rounds 5"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def build_record(ablation_data: Dict) -> Dict:
    """
    Build the formal record: per-round F1/variance for both strategies,
    deltas, and summary statistics.
    """
    fedavg = ablation_data["fedavg"]
    fedprox = ablation_data["fedprox"]
    mu = ablation_data.get("fedprox_mu", 0.01)

    rounds = fedavg["rounds"]
    per_round_record = []

    for i, round_num in enumerate(rounds):
        avg_f1 = fedavg["global_f1"][i]
        prox_f1 = fedprox["global_f1"][i]
        avg_var = fedavg["per_org_variance"][i]
        prox_var = fedprox["per_org_variance"][i]

        per_round_record.append({
            "round": round_num,
            "fedavg_global_f1": avg_f1,
            "fedprox_global_f1": prox_f1,
            "f1_delta": round(prox_f1 - avg_f1, 6),
            "fedavg_per_org_variance": avg_var,
            "fedprox_per_org_variance": prox_var,
            "variance_delta": round(prox_var - avg_var, 6),
            "fedavg_per_org_f1": fedavg["per_org_f1"][i],
            "fedprox_per_org_f1": fedprox["per_org_f1"][i],
        })

    record = {
        "fedprox_mu": mu,
        "num_rounds": len(rounds),
        "per_round": per_round_record,
        "summary": {
            "final_fedavg_f1":          fedavg["global_f1"][-1],
            "final_fedprox_f1":         fedprox["global_f1"][-1],
            "final_f1_delta":           round(fedprox["global_f1"][-1] - fedavg["global_f1"][-1], 6),
            "final_fedavg_variance":    fedavg["per_org_variance"][-1],
            "final_fedprox_variance":   fedprox["per_org_variance"][-1],
            "final_variance_delta":     round(fedprox["per_org_variance"][-1] - fedavg["per_org_variance"][-1], 6),
            "mean_fedavg_f1":           round(statistics.mean(fedavg["global_f1"]), 6),
            "mean_fedprox_f1":          round(statistics.mean(fedprox["global_f1"]), 6),
            "mean_fedavg_variance":     round(statistics.mean(fedavg["per_org_variance"]), 6),
            "mean_fedprox_variance":    round(statistics.mean(fedprox["per_org_variance"]), 6),
        },
    }
    return record


def print_record(record: Dict) -> None:
    print("=" * 76)
    print("RECORDED: FedAvg vs FedProx — F1 and Per-Org Variance")
    print("=" * 76)
    print(f"  FedProx mu = {record['fedprox_mu']}   |   Rounds = {record['num_rounds']}")

    print(f"\n  {'Rnd':<4} {'FedAvg F1':>10} {'FedProx F1':>11} {'F1 Δ':>9} "
          f"{'FedAvg Var':>11} {'FedProx Var':>12} {'Var Δ':>9}")
    print(f"  {'-'*4} {'-'*10} {'-'*11} {'-'*9} {'-'*11} {'-'*12} {'-'*9}")
    for r in record["per_round"]:
        print(
            f"  {r['round']:<4} {r['fedavg_global_f1']:>10.4f} {r['fedprox_global_f1']:>11.4f} "
            f"{r['f1_delta']:>+9.4f} {r['fedavg_per_org_variance']:>11.6f} "
            f"{r['fedprox_per_org_variance']:>12.6f} {r['variance_delta']:>+9.6f}"
        )

    s = record["summary"]
    print(f"\n  {'-'*76}")
    print("  FINAL ROUND")
    print(f"    F1:       FedAvg={s['final_fedavg_f1']:.4f}   FedProx={s['final_fedprox_f1']:.4f}   "
          f"Δ={s['final_f1_delta']:+.4f}")
    print(f"    Variance: FedAvg={s['final_fedavg_variance']:.6f}   FedProx={s['final_fedprox_variance']:.6f}   "
          f"Δ={s['final_variance_delta']:+.6f}")

    print("\n  MEAN ACROSS ALL ROUNDS")
    print(f"    F1:       FedAvg={s['mean_fedavg_f1']:.4f}   FedProx={s['mean_fedprox_f1']:.4f}")
    print(f"    Variance: FedAvg={s['mean_fedavg_variance']:.6f}   FedProx={s['mean_fedprox_variance']:.6f}")

    print(f"\n  {'-'*76}")
    if s["final_variance_delta"] < 0:
        print(f"  → FedProx REDUCED per-org variance by {abs(s['final_variance_delta']):.6f} "
              f"vs FedAvg (better non-IID handling)")
    elif s["final_variance_delta"] > 0:
        print(f"  → FedProx INCREASED per-org variance by {s['final_variance_delta']:.6f} "
              f"vs FedAvg (unexpected — check mu, may need a larger value)")
    else:
        print(f"  → No measurable variance difference at mu={record['fedprox_mu']} "
              f"— effect may need more local epochs or a larger mu to surface "
              f"(see Day 7 Task 1 notes: proximal term starts at 0 each round)")
    print("=" * 76)


def save_to_psi_results(record: Dict, psi_results_path: Path) -> None:
    """Merge this record into the main psi_results.json under its own section."""
    existing = {}
    if psi_results_path.exists():
        try:
            existing = json.loads(psi_results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    existing["fedavg_vs_fedprox"] = record

    psi_results_path.parent.mkdir(parents=True, exist_ok=True)
    psi_results_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\n  Recorded into → {psi_results_path}  (key: 'fedavg_vs_fedprox')")


def save_standalone(record: Dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"  Standalone record → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record FedAvg vs FedProx F1/variance")
    parser.add_argument(
        "--ablation-path", type=Path,
        default=Path("eval/m5_privacy/results/fedavg_vs_fedprox.json"),
        help="Output from Task 1's fedavg_vs_fedprox_ablation.py",
    )
    parser.add_argument(
        "--psi-results-path", type=Path,
        default=Path("eval/m5_privacy/results/psi_results.json"),
        help="Main results file to merge the record into",
    )
    parser.add_argument(
        "--record-out", type=Path,
        default=Path("eval/m5_privacy/results/fedavg_vs_fedprox_record.json"),
        help="Standalone formal record file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ablation_data = load_ablation_results(args.ablation_path)
    record = build_record(ablation_data)

    print_record(record)
    save_standalone(record, args.record_out)
    save_to_psi_results(record, args.psi_results_path)


if __name__ == "__main__":
    main()