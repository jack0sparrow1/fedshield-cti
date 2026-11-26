"""
Paired five-seed comparison: new FedAvg+MLP vs frozen FedAvg hetero-GATv2.

Reads:
  results/competitive/fedavg_mlp_5seed.json
  results/paper/fedavg_5seed.json
  results/competitive/preflight.json (for provenance)

Writes:
  results/competitive/mlp_vs_heterogatv2.json

The statistical helpers are imported read-only from eval/paper/analyze.py so
the ddof, t-critical value, and exact Wilcoxon definitions are identical to
the frozen paper analysis. This script does not modify any frozen file.

The primary metric is organization_mean_f1. Pooled F1, class-macro F1, and
per-organization F1 are exploratory secondary comparisons.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (
    REPO_ROOT / "eval" / "paper",
    REPO_ROOT / "eval" / "m1_cyber",
    REPO_ROOT / "graph",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import analyze as pa
import graph_schema as gs

MLP_PATH = REPO_ROOT / "results" / "competitive" / "fedavg_mlp_5seed.json"
GAT_PATH = REPO_ROOT / "results" / "paper" / "fedavg_5seed.json"
PREFLIGHT_PATH = REPO_ROOT / "results" / "competitive" / "preflight.json"
OUT_PATH = REPO_ROOT / "results" / "competitive" / "mlp_vs_heterogatv2.json"

SEEDS = [42, 43, 44, 45, 46]
PARAM_MLP = 15_522
PARAM_GAT = 256_130


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_series(payload: Dict, metric: str, org: str | None = None) -> List[float]:
    values = []
    for seed in SEEDS:
        record = payload["per_seed"][str(seed)]
        if metric == "organization_mean_f1":
            values.append(float(record["organization_mean_f1"]))
        elif metric == "pooled_f1":
            values.append(float(record["pooled_f1"]))
        elif metric == "class_macro_f1":
            values.append(float(record["class_macro_f1"]))
        elif metric == "per_org_f1":
            values.append(float(record["orgs"][org]["f1"]))
        else:
            raise ValueError(f"Unknown metric: {metric}")
    return values


def compare_metric(
    mlp_values: List[float],
    gat_values: List[float],
    metric: str,
    role: str,
) -> Dict:
    diffs = [a - b for a, b in zip(mlp_values, gat_values)]
    mlp_summary = pa.mean_ci(mlp_values)
    gat_summary = pa.mean_ci(gat_values)
    paired = pa.paired_stats(diffs)
    wilcoxon = pa.wilcoxon_exact(diffs)
    dz = paired["mean"] / paired["sd"] if paired["sd"] > 0 else None
    return {
        "metric": metric,
        "role": role,
        "mlp": mlp_summary,
        "hetero_gatv2": gat_summary,
        "paired_difference_mlp_minus_gat": {
            **paired,
            "cohens_dz": dz,
            "cohens_dz_note": (
                "mean paired difference / sample SD of paired differences; "
                "descriptive only"
            ),
        },
        "wilcoxon_signed_rank": wilcoxon,
        "direction": {
            "mlp_higher": sum(1 for d in diffs if d > 0),
            "mlp_lower": sum(1 for d in diffs if d < 0),
            "equal": sum(1 for d in diffs if d == 0),
        },
        "per_seed": {
            str(seed): {
                "mlp": float(a),
                "hetero_gatv2": float(b),
                "difference_mlp_minus_gat": float(a - b),
            }
            for seed, a, b in zip(SEEDS, mlp_values, gat_values)
        },
    }


def main() -> None:
    mlp = load_json(MLP_PATH)
    gat = load_json(GAT_PATH)
    preflight = load_json(PREFLIGHT_PATH) if PREFLIGHT_PATH.exists() else None

    if mlp.get("seeds_completed") != SEEDS:
        raise RuntimeError(
            f"MLP campaign seeds_completed={mlp.get('seeds_completed')}, expected {SEEDS}"
        )
    if int(mlp.get("parameter_count", -1)) != PARAM_MLP:
        raise RuntimeError(
            f"MLP parameter_count={mlp.get('parameter_count')}, expected {PARAM_MLP}"
        )
    if int(gat.get("parameter_count", -1)) != PARAM_GAT:
        raise RuntimeError(
            f"GAT parameter_count={gat.get('parameter_count')}, expected {PARAM_GAT}"
        )

    comparisons = {
        "organization_mean_f1": compare_metric(
            metric_series(mlp, "organization_mean_f1"),
            metric_series(gat, "organization_mean_f1"),
            "organization_mean_f1",
            "primary",
        ),
        "pooled_f1": compare_metric(
            metric_series(mlp, "pooled_f1"),
            metric_series(gat, "pooled_f1"),
            "pooled_f1",
            "secondary_exploratory",
        ),
        "class_macro_f1": compare_metric(
            metric_series(mlp, "class_macro_f1"),
            metric_series(gat, "class_macro_f1"),
            "class_macro_f1",
            "secondary_exploratory",
        ),
    }
    for org in gs.ORG_IDS:
        comparisons[f"per_org_f1_{org}"] = compare_metric(
            metric_series(mlp, "per_org_f1", org),
            metric_series(gat, "per_org_f1", org),
            f"per_org_f1_{org}",
            "secondary_exploratory",
        )

    runtime = {
        "mlp_per_seed_seconds": {
            str(seed): float(mlp["per_seed"][str(seed)]["seconds"])
            for seed in SEEDS
        },
        "mlp_total_seconds": float(mlp.get("total_seconds", 0.0)),
        "mlp_data_load_seconds": float(mlp.get("data_load_seconds", 0.0)),
        "mlp_wall_clock_seconds": float(mlp.get("wall_clock_seconds", 0.0)),
        "hetero_gatv2_per_seed_seconds": {
            str(seed): float(gat["per_seed"][str(seed)]["seconds"])
            for seed in SEEDS
        },
        "hetero_gatv2_total_seconds": float(gat.get("total_seconds", 0.0)),
        "note": (
            "Descriptive only. The MLP and hetero-GATv2 perform different "
            "operations; runtime is not a controlled efficiency benchmark."
        ),
    }

    payload = {
        "comparison": "fedavg_mlp_5seed vs fedavg_5seed (hetero-GATv2)",
        "paired_by": "seed",
        "seeds": SEEDS,
        "primary_metric": "organization_mean_f1",
        "secondary_metric_role": "exploratory",
        "parameter_counts": {
            "mlp": PARAM_MLP,
            "hetero_gatv2": PARAM_GAT,
            "mlp_percent_of_gat": round(100.0 * PARAM_MLP / PARAM_GAT, 3),
            "ratio_gat_over_mlp": round(PARAM_GAT / PARAM_MLP, 3),
            "parameter_matched": False,
            "note": (
                "The MLP is not parameter-matched to hetero-GATv2. "
                "Capacity is a confound, especially if the MLP performs worse."
            ),
        },
        "comparisons": comparisons,
        "runtime": runtime,
        "provenance": {
            "mlp_result": str(MLP_PATH),
            "hetero_gatv2_result": str(GAT_PATH),
            "preflight": str(PREFLIGHT_PATH) if preflight else None,
            "preflight_status": preflight.get("status") if preflight else None,
            "mlp_git_commit": preflight.get("git_commit") if preflight else None,
            "statistics_helpers": "eval/paper/analyze.py (read-only import)",
            "ddof": 1,
            "t_critical_df4": 2.7764451051977987,
        },
        "notes": [
            "n=5 paired seeds; exploratory.",
            "The exact two-sided Wilcoxon has a minimum attainable p of 0.0625 at n=5.",
            "A nonsignificant comparison is not proof of equivalence.",
            "A nonsignificant comparison does not prove that graph structure is unnecessary.",
            "Pooled F1, class-macro F1, and per-organization tests are exploratory; "
            "they are not corrected for multiplicity and are not integration gates.",
            "The MLP has 15,522 parameters vs 256,130 for hetero-GATv2; the models are not "
            "parameter-matched. If the MLP performs worse, model capacity is a confound.",
            "The MLP uses no graph structure or edge tensors.",
        ],
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Paired comparison: FedAvg+MLP vs FedAvg hetero-GATv2")
    print("Metric | MLP | GAT | Diff (MLP-GAT) [95% CI] | dz | p_t | p_W")
    for key, comparison in comparisons.items():
        mlp_mean = comparison["mlp"]["mean"]
        gat_mean = comparison["hetero_gatv2"]["mean"]
        diff = comparison["paired_difference_mlp_minus_gat"]
        ci = diff["ci_95"]
        dz = diff["cohens_dz"]
        dz_text = "NA" if dz is None else f"{dz:.3f}"
        print(
            f"{key} | {mlp_mean:.6f} | {gat_mean:.6f} | "
            f"{diff['mean']:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}] | "
            f"{dz_text} | {diff['t_p_two_sided_exact']:.6g} | "
            f"{comparison['wilcoxon_signed_rank']['p_two_sided_exact']:.6g}"
        )
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
