"""
summarize_noniid_improvement.py

Day 7, Task 3 — Summarize non-IID improvement from FedProx.

Reads the formal record from Task 2 (fedavg_vs_fedprox_record.json) and
produces the actual paper-ready claim: does FedProx measurably help on
this project's non-IID partitioning (Org A attack-heavy, B balanced,
C benign-heavy, per M1's non-IID org assignment)?

This is the INTERPRETATION layer — Task 2 recorded the numbers, this
turns them into a defensible, appropriately-hedged claim with the
supporting evidence cited.

Definition used here for "non-IID improvement":
  A) Variance reduction — FedProx should reduce per-org F1 variance
     round-over-round, since the proximal term pulls divergent local
     updates back toward the global model. This is FedProx's PRIMARY
     claimed benefit (Li et al. 2018) — NOT necessarily higher global F1.
  B) Stability — does FedProx show LOWER round-to-round volatility in
     variance (i.e. doesn't just average out about the same as FedAvg,
     but consistently stays lower)?
  C) Global F1 — secondary signal. FedProx may trade a small amount of
     peak F1 for stability; this is a known, acceptable trade-off, not
     a failure, per the original paper.

Usage
-----
    python -m privacy.summarize_noniid_improvement
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List


def load_record(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run Task 2 first:\n"
            f"  python -m privacy.record_fedavg_vs_fedprox"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def analyze_variance_trend(per_round: List[dict]) -> Dict:
    """
    Check A + B: does FedProx consistently reduce variance, not just on
    average but round-by-round?
    """
    variance_deltas = [r["variance_delta"] for r in per_round]
    rounds_fedprox_lower = sum(1 for d in variance_deltas if d < 0)
    rounds_fedavg_lower = sum(1 for d in variance_deltas if d > 0)
    rounds_tied = sum(1 for d in variance_deltas if d == 0)

    consistency_pct = rounds_fedprox_lower / len(variance_deltas) * 100 if variance_deltas else 0

    return {
        "rounds_fedprox_lower_variance": rounds_fedprox_lower,
        "rounds_fedavg_lower_variance": rounds_fedavg_lower,
        "rounds_tied": rounds_tied,
        "total_rounds": len(variance_deltas),
        "consistency_pct": round(consistency_pct, 1),
        "mean_variance_delta": round(statistics.mean(variance_deltas), 6) if variance_deltas else 0,
        "is_consistent": consistency_pct >= 75.0,  # FedProx lower in at least 3/4 of rounds
    }


def analyze_f1_tradeoff(per_round: List[dict], summary: Dict) -> Dict:
    """Check C: what's the F1 cost (if any) of FedProx's variance reduction?"""
    f1_deltas = [r["f1_delta"] for r in per_round]
    return {
        "final_f1_delta": summary["final_f1_delta"],
        "mean_f1_delta": round(statistics.mean(f1_deltas), 6) if f1_deltas else 0,
        "f1_cost_acceptable": abs(summary["final_f1_delta"]) < 0.10,  # <10pt F1 drop = acceptable trade
    }


def build_verdict(variance_analysis: Dict, f1_analysis: Dict, mu: float) -> Dict:
    """
    Produce the actual claim, appropriately hedged based on what the
    evidence supports — not overstated.
    """
    consistent = variance_analysis["is_consistent"]
    mean_var_delta = variance_analysis["mean_variance_delta"]
    f1_cost_ok = f1_analysis["f1_cost_acceptable"]

    if consistent and mean_var_delta < 0:
        if f1_cost_ok:
            claim = (
                f"FedProx (mu={mu}) measurably reduces per-org F1 variance on this "
                f"project's non-IID partitions, lowering variance in "
                f"{variance_analysis['rounds_fedprox_lower_variance']}/"
                f"{variance_analysis['total_rounds']} rounds "
                f"({variance_analysis['consistency_pct']}% consistency), "
                f"with mean variance reduction of {abs(mean_var_delta):.6f}. "
                f"This came with an acceptable F1 cost of "
                f"{f1_analysis['final_f1_delta']:+.4f} at the final round — "
                f"consistent with FedProx's known stability-for-peak-F1 trade-off "
                f"(Li et al. 2018)."
            )
            strength = "SUPPORTED"
        else:
            claim = (
                f"FedProx (mu={mu}) reduces per-org F1 variance "
                f"({variance_analysis['consistency_pct']}% of rounds), but at a "
                f"larger-than-typical F1 cost ({f1_analysis['final_f1_delta']:+.4f}). "
                f"The variance-reduction benefit is real but the mu value may be "
                f"too aggressive — consider sweeping mu lower (project's "
                f"local_train.py docstring suggests 0.001, 0.01, 0.1, 1)."
            )
            strength = "PARTIALLY SUPPORTED — tune mu"
    elif mean_var_delta < 0:
        claim = (
            f"FedProx (mu={mu}) shows a lower MEAN variance than FedAvg "
            f"({mean_var_delta:+.6f}), but inconsistently — only "
            f"{variance_analysis['rounds_fedprox_lower_variance']}/"
            f"{variance_analysis['total_rounds']} rounds show the expected direction. "
            f"This is a weak signal, not yet a defensible claim. Recommend "
            f"more rounds and/or a mu sweep before citing in the paper."
        )
        strength = "WEAK — needs more rounds or mu tuning"
    else:
        claim = (
            f"At mu={mu}, FedProx did NOT show reduced variance vs FedAvg "
            f"(mean delta {mean_var_delta:+.6f}). Per Day 7 Task 1's finding, "
            f"the proximal term starts at zero at the beginning of each local "
            f"round (w == w_global), so with few local epochs the penalty may "
            f"never accumulate enough to matter. Recommend re-running with a "
            f"higher mu and/or more local epochs before concluding FedProx "
            f"doesn't help on this non-IID partitioning."
        )
        strength = "NOT SUPPORTED at this mu — see recommendation"

    return {"claim": claim, "strength": strength}


def build_summary(record: Dict) -> Dict:
    mu = record["fedprox_mu"]
    per_round = record["per_round"]
    summary = record["summary"]

    variance_analysis = analyze_variance_trend(per_round)
    f1_analysis = analyze_f1_tradeoff(per_round, summary)
    verdict = build_verdict(variance_analysis, f1_analysis, mu)

    return {
        "fedprox_mu_tested": mu,
        "num_rounds": record["num_rounds"],
        "variance_analysis": variance_analysis,
        "f1_tradeoff_analysis": f1_analysis,
        "verdict": verdict,
        "non_iid_context": (
            "Per M1's partitioner (data_partitioner.py / graph_schema.py): "
            "Org A = dos+scanning attacks, Org B = ddos+backdoor+mitm, "
            "Org C = xss+injection+password+ransomware — non-IID by design, "
            "confirmed via Jensen-Shannon divergence in M1's partition_stats.json."
        ),
    }


def print_summary(summary: Dict) -> None:
    print("=" * 76)
    print("SUMMARY: Non-IID Improvement from FedProx")
    print("=" * 76)
    print(f"\nContext: {summary['non_iid_context']}")
    print(f"\nTested: mu={summary['fedprox_mu_tested']}, {summary['num_rounds']} rounds")

    va = summary["variance_analysis"]
    print(f"\n--- Variance Analysis (FedProx's primary claimed benefit) ---")
    print(f"  FedProx lower variance : {va['rounds_fedprox_lower_variance']}/{va['total_rounds']} rounds "
          f"({va['consistency_pct']}%)")
    print(f"  FedAvg lower variance  : {va['rounds_fedavg_lower_variance']}/{va['total_rounds']} rounds")
    print(f"  Mean variance delta    : {va['mean_variance_delta']:+.6f}")
    print(f"  Consistent (≥75%)      : {va['is_consistent']}")

    fa = summary["f1_tradeoff_analysis"]
    print(f"\n--- F1 Trade-off Analysis ---")
    print(f"  Final F1 delta  : {fa['final_f1_delta']:+.4f}")
    print(f"  Mean F1 delta   : {fa['mean_f1_delta']:+.4f}")
    print(f"  Cost acceptable : {fa['f1_cost_acceptable']} (threshold: <0.10)")

    v = summary["verdict"]
    print(f"\n--- Verdict: {v['strength']} ---")
    print(f"  {v['claim']}")
    print("=" * 76)


def save(summary: Dict, psi_results_path: Path, standalone_path: Path) -> None:
    standalone_path.parent.mkdir(parents=True, exist_ok=True)
    standalone_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  Standalone summary → {standalone_path}")

    existing = {}
    if psi_results_path.exists():
        try:
            existing = json.loads(psi_results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    existing["noniid_improvement_summary"] = summary
    psi_results_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"  Merged into → {psi_results_path}  (key: 'noniid_improvement_summary')")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize non-IID improvement from FedProx")
    parser.add_argument(
        "--record-path", type=Path,
        default=Path("eval/m5_privacy/results/fedavg_vs_fedprox_record.json"),
    )
    parser.add_argument(
        "--psi-results-path", type=Path,
        default=Path("eval/m5_privacy/results/psi_results.json"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("eval/m5_privacy/results/noniid_improvement_summary.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record = load_record(args.record_path)
    summary = build_summary(record)
    print_summary(summary)
    save(summary, args.psi_results_path, args.out)


if __name__ == "__main__":
    main()