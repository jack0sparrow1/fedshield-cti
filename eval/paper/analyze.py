"""Final statistical analysis for the FedShield-CTI paper.

Reads only frozen campaign artifacts:
  results/paper/local_only_5seed.json
  results/paper/fedavg_5seed.json
  results/paper/campaign_manifest.json
  results/paper/graph_provenance.json (if present)

Writes:
  results/paper/comparison.json
  paper/tables/table1_detection.tex

No experiments, models, datasets, ablations, or hyperparameters are touched.
All seed-level standard deviations use ddof=1 (sample SD).
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from itertools import product
from pathlib import Path

from scipy import stats

REPO = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO / "results" / "paper"
TABLE_PATH = REPO / "paper" / "tables" / "table1_detection.tex"

LO_PATH = PAPER_DIR / "local_only_5seed.json"
FA_PATH = PAPER_DIR / "fedavg_5seed.json"
MANIFEST_PATH = PAPER_DIR / "campaign_manifest.json"
GRAPH_PROVENANCE_PATH = PAPER_DIR / "graph_provenance.json"
OUT_PATH = PAPER_DIR / "comparison.json"

SEEDS = [42, 43, 44, 45, 46]
ORGS = ["A", "B", "C"]
SPLITS = ["train", "val", "test"]
METRICS = ["f1", "precision", "recall", "auc_roc", "pr_auc"]


# ---------------------------------------------------------------------------
# Small statistics helpers
# ---------------------------------------------------------------------------

def mean(xs):
    return float(statistics.mean(xs))


def sample_sd(xs):
    """Sample standard deviation (ddof=1)."""
    return float(statistics.stdev(xs))


def sem(xs):
    return sample_sd(xs) / math.sqrt(len(xs))


def t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value."""
    return float(stats.t.ppf(0.975, df))


def mean_ci(xs):
    m = mean(xs)
    s = sample_sd(xs)
    se = sem(xs)
    crit = t_crit_95(len(xs) - 1)
    return {
        "mean": m,
        "sd": s,
        "sem": se,
        "t_crit": crit,
        "ci_95": [m - crit * se, m + crit * se],
        "n": len(xs),
        "values": [float(x) for x in xs],
        "ddof": 1,
    }


def paired_stats(diffs):
    """Paired t-test plus CI for a single vector of paired differences."""
    m = mean(diffs)
    s = sample_sd(diffs)
    se = sem(diffs)
    df = len(diffs) - 1
    crit = t_crit_95(df)
    t_stat = m / se if se > 0 else 0.0
    # Exact two-sided p from the Student-t survival function.
    p_two = float(2.0 * stats.t.sf(abs(t_stat), df))
    p_one = float(stats.t.sf(abs(t_stat), df))
    return {
        "mean": m,
        "sd": s,
        "sem": se,
        "ci_95": [m - crit * se, m + crit * se],
        "t_statistic": float(t_stat),
        "degrees_of_freedom": df,
        "t_p_two_sided_exact": p_two,
        "t_p_one_sided_exact": p_one,
        "n": len(diffs),
        "n_positive": sum(1 for d in diffs if d > 0),
        "n_negative": sum(1 for d in diffs if d < 0),
        "n_zero": sum(1 for d in diffs if d == 0),
        "all_positive": all(d > 0 for d in diffs),
        "values": [float(d) for d in diffs],
        "ddof": 1,
    }


def _average_ranks(values):
    """Ranks 1..n with average ranks for ties."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def wilcoxon_exact(diffs):
    """Exact two-sided Wilcoxon signed-rank test by full sign enumeration.

    Zeros are discarded following the standard Wilcoxon convention. Ties use
    average ranks. The p-value is the fraction of the 2^n sign assignments
    whose W = min(W+, W-) is at most the observed W.
    """
    nonzero = [d for d in diffs if d != 0]
    n = len(nonzero)
    if n == 0:
        return {"statistic": 0.0, "p_two_sided_exact": 1.0, "n": 0, "method": "exact_enumeration"}
    ranks = _average_ranks([abs(d) for d in nonzero])
    w_plus = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, nonzero) if d < 0)
    observed = min(w_plus, w_minus)
    count = 0
    total = 2 ** n
    for signs in product((1, -1), repeat=n):
        wp = sum(r for r, s in zip(ranks, signs) if s > 0)
        wm = sum(r for r, s in zip(ranks, signs) if s < 0)
        if min(wp, wm) <= observed + 1e-12:
            count += 1
    p_exact = count / total
    # Cross-check against scipy's exact implementation when available.
    scipy_p = None
    try:
        scipy_p = float(
            stats.wilcoxon(nonzero, alternative="two-sided", method="exact").pvalue
        )
    except Exception:  # pragma: no cover - scipy unavailable or degenerate input
        pass
    return {
        "statistic": float(observed),
        "w_plus": float(w_plus),
        "w_minus": float(w_minus),
        "p_two_sided_exact": p_exact,
        "p_two_sided_scipy_exact": scipy_p,
        "n": n,
        "method": "exact_enumeration_of_all_sign_assignments",
        "min_attainable_two_sided_p": 2.0 / total,
        "note": (
            "n=5: the exact two-sided test has only 32 sign assignments and "
            "its minimum attainable two-sided p-value is 2/32 = 0.0625. "
            "A non-significant exact result at n=5 therefore reflects the "
            "resolution of the test, not necessarily the absence of an effect."
        ),
    }


def direction(delta):
    if delta > 0:
        return "FedAvg higher"
    if delta < 0:
        return "FedAvg lower"
    return "No change"


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def pm(mean_value, sd_value, nd=4):
    return f"${mean_value:.{nd}f} \\pm {sd_value:.{nd}f}$"


def pm_signed(mean_value, sd_value, nd=4):
    return f"${mean_value:+.{nd}f} \\pm {sd_value:.{nd}f}$"


def signed(x, nd=4):
    return f"${x:+.{nd}f}$"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def load_inputs():
    lo = json.loads(LO_PATH.read_text(encoding="utf-8"))
    fa = json.loads(FA_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    graph_provenance = None
    if GRAPH_PROVENANCE_PATH.exists():
        graph_provenance = json.loads(GRAPH_PROVENANCE_PATH.read_text(encoding="utf-8"))
    return lo, fa, manifest, graph_provenance


def verify(lo, fa, manifest, graph_provenance):
    checks = {
        "protocol_version_match": (
            lo["protocol"]["protocol_version"]
            == fa["protocol"]["protocol_version"]
            == manifest["protocol_version"]
        ),
        "seeds_match": lo["seeds"] == fa["seeds"] == SEEDS,
        "seeds_completed_match": (
            lo["seeds_completed"] == fa["seeds_completed"] == SEEDS
        ),
        "init_hashes_match_all_seeds": all(
            lo["initialization_hashes"][str(seed)]
            == fa["initialization_hashes"][str(seed)]
            for seed in SEEDS
        ),
        "device_type_match": (
            lo["device"]["type"] == fa["device"]["type"]
            == manifest["device"]["type"]
            == "cuda"
        ),
        "device_resolved_match": (
            lo["device"]["resolved"] == fa["device"]["resolved"] == "cuda"
        ),
        "conda_env_match": (
            lo["environment"]["conda_env"]
            == fa["environment"]["conda_env"]
            == manifest["environment"]["conda_env"]
        ),
        "torch_version_match": (
            lo["environment"]["torch"] == fa["environment"]["torch"]
        ),
        "torch_geometric_version_match": (
            lo["environment"]["torch_geometric"]
            == fa["environment"]["torch_geometric"]
        ),
        "gpu_name_match": (
            lo["environment"]["gpu"]["name"] == fa["environment"]["gpu"]["name"]
        ),
        "dataset_match": (
            lo["dataset"] == fa["dataset"] == manifest["dataset"]
        ),
        "partition_match": (
            lo["partition_mode"] == fa["partition_mode"] == manifest["partition"]
        ),
        "parameter_count_match": (
            lo["parameter_count"] == fa["parameter_count"]
        ),
        "protocol_hyperparams_match": (
            lo["protocol"]["hyperparams"] == fa["protocol"]["hyperparams"]
        ),
        "all_seeds_complete_both_arms": all(
            lo["per_seed"][str(seed)].get("complete") is True
            and fa["per_seed"][str(seed)].get("complete") is True
            for seed in SEEDS
        ),
    }
    if graph_provenance is not None:
        checks["graph_hashes_present"] = len(graph_provenance["graphs"]) == 9
        checks["graph_hashes_match"] = bool(
            graph_provenance["all_graph_hashes_match"]
        )
    checks["all_checks_passed"] = all(checks.values())

    hashes = {
        str(seed): {
            "local_only": lo["initialization_hashes"][str(seed)],
            "fedavg": fa["initialization_hashes"][str(seed)],
            "match": (
                lo["initialization_hashes"][str(seed)]
                == fa["initialization_hashes"][str(seed)]
            ),
        }
        for seed in SEEDS
    }
    return checks, hashes


def per_seed_payload(lo, fa):
    payload = {}
    diffs = {metric: [] for metric in ["organization_mean_f1", "pooled_f1", "class_macro_f1"]}
    per_org_diffs = {org: [] for org in ORGS}

    for seed in SEEDS:
        lr = lo["per_seed"][str(seed)]
        fr = fa["per_seed"][str(seed)]
        row = {
            "seed": seed,
            "local_only": {
                "organization_mean_f1": lr["organization_mean_f1"],
                "pooled_f1": lr["pooled_f1"],
                "class_macro_f1": lr["class_macro_f1"],
                "per_org_f1": {org: lr["orgs"][org]["f1"] for org in ORGS},
                "seconds": lr["seconds"],
            },
            "fedavg": {
                "organization_mean_f1": fr["organization_mean_f1"],
                "pooled_f1": fr["pooled_f1"],
                "class_macro_f1": fr["class_macro_f1"],
                "per_org_f1": {org: fr["orgs"][org]["f1"] for org in ORGS},
                "seconds": fr["seconds"],
            },
            "differences_fedavg_minus_local": {
                "organization_mean_f1": (
                    fr["organization_mean_f1"] - lr["organization_mean_f1"]
                ),
                "pooled_f1": fr["pooled_f1"] - lr["pooled_f1"],
                "class_macro_f1": fr["class_macro_f1"] - lr["class_macro_f1"],
                "per_org_f1": {
                    org: fr["orgs"][org]["f1"] - lr["orgs"][org]["f1"]
                    for org in ORGS
                },
            },
            "initialization_hash_match": (
                lr["initialization"]["state_hash"]
                == fr["initialization"]["state_hash"]
            ),
            "initialization_hash": lr["initialization"]["state_hash"],
            "peak_allocated_bytes": max(
                lr["peak_memory"]["peak_allocated_bytes"],
                fr["peak_memory"]["peak_allocated_bytes"],
            ),
            "peak_reserved_bytes": max(
                lr["peak_memory"]["peak_reserved_bytes"],
                fr["peak_memory"]["peak_reserved_bytes"],
            ),
        }
        payload[str(seed)] = row
        for metric in diffs:
            diffs[metric].append(row["differences_fedavg_minus_local"][metric])
        for org in ORGS:
            per_org_diffs[org].append(
                row["differences_fedavg_minus_local"]["per_org_f1"][org]
            )
    return payload, diffs, per_org_diffs


def metric_block(lo_values, fa_values):
    diffs = [f - l for l, f in zip(lo_values, fa_values)]
    return {
        "local_only": mean_ci(lo_values),
        "fedavg": mean_ci(fa_values),
        "paired_difference": paired_stats(diffs),
    }


def per_organization_payload(lo, fa):
    payload = {}
    for org in ORGS:
        support = {
            "n": lo["per_seed"]["42"]["orgs"][org]["n"],
            "benign_n": lo["per_seed"]["42"]["orgs"][org]["benign_n"],
            "attack_n": lo["per_seed"]["42"]["orgs"][org]["attack_n"],
        }
        payload[org] = {"support": support}
        for metric in METRICS:
            lo_values = [
                lo["per_seed"][str(seed)]["orgs"][org][metric] for seed in SEEDS
            ]
            fa_values = [
                fa["per_seed"][str(seed)]["orgs"][org][metric] for seed in SEEDS
            ]
            payload[org][metric] = metric_block(lo_values, fa_values)
    return payload


def metric_decomposition(lo, per_org):
    attack = {org: per_org[org]["support"]["attack_n"] for org in ORGS}
    total_attack = sum(attack.values())
    total_flows = sum(per_org[org]["support"]["n"] for org in ORGS)
    bc_share = (attack["B"] + attack["C"]) / total_attack
    return {
        "test_flows_by_org": {
            org: per_org[org]["support"]["n"] for org in ORGS
        },
        "test_attack_flows_by_org": attack,
        "test_benign_flows_by_org": {
            org: per_org[org]["support"]["benign_n"] for org in ORGS
        },
        "total_test_flows": total_flows,
        "total_test_attack_flows": total_attack,
        "attack_prevalence": total_attack / total_flows,
        "org_attack_share": {
            org: attack[org] / total_attack for org in ORGS
        },
        "orgs_b_plus_c_attack_share": bc_share,
        "note": (
            "Organization-mean F1 weights the three organizations equally. "
            "Pooled F1 is computed over the union of the organization test "
            "sets and therefore weights each organization by its number of "
            "test flows. Organizations B and C contain "
            f"{100.0 * bc_share:.2f}% of the attack-positive test flows, so "
            "pooled F1 is dominated by B and C."
        ),
    }


def org_a_investigation(per_org, per_seed):
    org_a = per_org["A"]["f1"]
    local_values = org_a["local_only"]["values"]
    fedavg_values = org_a["fedavg"]["values"]
    diffs = org_a["paired_difference"]["values"]
    return {
        "per_seed": {
            str(seed): {
                "seed": seed,
                "local_only_f1": per_seed[str(seed)]["local_only"]["per_org_f1"]["A"],
                "fedavg_f1": per_seed[str(seed)]["fedavg"]["per_org_f1"]["A"],
                "difference": per_seed[str(seed)]["differences_fedavg_minus_local"][
                    "per_org_f1"
                ]["A"],
            }
            for seed in SEEDS
        },
        "summary": {
            "local_only": {
                "mean": org_a["local_only"]["mean"],
                "sd": org_a["local_only"]["sd"],
                "min": min(local_values),
                "max": max(local_values),
                "range": max(local_values) - min(local_values),
                "cv": org_a["local_only"]["sd"] / org_a["local_only"]["mean"],
            },
            "fedavg": {
                "mean": org_a["fedavg"]["mean"],
                "sd": org_a["fedavg"]["sd"],
                "min": min(fedavg_values),
                "max": max(fedavg_values),
                "range": max(fedavg_values) - min(fedavg_values),
                "cv": org_a["fedavg"]["sd"] / org_a["fedavg"]["mean"],
            },
            "sd_ratio_fedavg_over_local": (
                org_a["fedavg"]["sd"] / org_a["local_only"]["sd"]
            ),
            "all_five_seeds_improve": all(d > 0 for d in diffs),
            "differences": diffs,
            "difference_min": min(diffs),
            "difference_max": max(diffs),
        },
        "support": per_org["A"]["support"],
        "descriptive_metrics": {
            "local_only_precision": per_org["A"]["precision"]["local_only"],
            "local_only_recall": per_org["A"]["recall"]["local_only"],
            "local_only_auc_roc": per_org["A"]["auc_roc"]["local_only"],
            "fedavg_precision": per_org["A"]["precision"]["fedavg"],
            "fedavg_recall": per_org["A"]["recall"]["fedavg"],
            "fedavg_auc_roc": per_org["A"]["auc_roc"]["fedavg"],
        },
        "interpretation": (
            "Organization A shows the largest seed-to-seed variability under "
            f"FedAvg (sample SD {org_a['fedavg']['sd']:.4f}, range "
            f"{min(fedavg_values):.4f}-{max(fedavg_values):.4f}) and improves "
            "in all five paired seeds. The experiment does not identify the "
            "cause. Possible explanations -- for example, sensitivity of the "
            "shared global state to initialization or optimization trajectory, "
            "or interaction with Organization A's weaker local-only ranking "
            f"performance (mean AUC-ROC {per_org['A']['auc_roc']['local_only']['mean']:.3f}) "
            "-- remain hypotheses only and were not tested here."
        ),
        "hypotheses_only": [
            "Sensitivity of the shared global model to seed-specific initialization and optimization trajectory.",
            "Interaction between federation and Organization A's weak local-only ranking performance (mean AUC-ROC below 0.5).",
            "Interaction between the class-weighted objective and the organization-specific label distribution.",
        ],
    }


def runtime_payload(lo, fa):
    return {
        "local_only_total_seconds": lo["total_seconds"],
        "fedavg_total_seconds": fa["total_seconds"],
        "combined_total_seconds": lo["total_seconds"] + fa["total_seconds"],
        "per_seed": {
            str(seed): {
                "local_only": lo["per_seed"][str(seed)]["seconds"],
                "fedavg": fa["per_seed"][str(seed)]["seconds"],
            }
            for seed in SEEDS
        },
    }


def memory_payload(lo, fa):
    peak_alloc = 0
    peak_reserved = 0
    total = 0
    for doc in (lo, fa):
        for seed in SEEDS:
            mem = doc["per_seed"][str(seed)]["peak_memory"]
            peak_alloc = max(peak_alloc, int(mem["peak_allocated_bytes"]))
            peak_reserved = max(peak_reserved, int(mem["peak_reserved_bytes"]))
            total = max(total, int(mem["total_memory_bytes"]))
    mib = 1024 * 1024
    return {
        "device_total_bytes": total,
        "device_total_mib": total / mib,
        "peak_allocated_bytes": peak_alloc,
        "peak_allocated_mib": peak_alloc / mib,
        "peak_reserved_bytes": peak_reserved,
        "peak_reserved_mib": peak_reserved / mib,
        "allocated_headroom_mib": (total - peak_alloc) / mib,
        "reserved_headroom_mib": (total - peak_reserved) / mib,
        "note": "Maximum across all ten runs (both arms, five seeds each).",
    }


def graph_block(lo, graph_provenance):
    if graph_provenance is None:
        return {"available": False}
    return {
        "available": True,
        "graph_dir": graph_provenance["graph_dir"],
        "graph_stats_path": graph_provenance["graph_stats_path"],
        "graph_stats_sha256": graph_provenance["graph_stats_sha256"],
        "all_graph_hashes_match": graph_provenance["all_graph_hashes_match"],
        "graphs": {
            key: {
                "org": value["org"],
                "split": value["split"],
                "rows": value["rows"],
                "file_sha256": value["file_sha256"],
                "graph_sha256": value["recomputed_graph_sha256"],
                "match": value["match"],
            }
            for key, value in graph_provenance["graphs"].items()
        },
        "note": (
            "The campaign result JSONs do not embed per-run graph hashes. "
            "The nine frozen graph files were re-fingerprinted read-only and "
            "matched the build-time graph_stats.json; the manifest records "
            "that both arms used this graph_dir."
        ),
    }


def table_tex(comparison):
    primary = comparison["primary_metric"]
    secondary = comparison["secondary_metrics"]
    per_org = comparison["per_organization"]

    rows = [
        (
            "Organization-mean F1 (primary)",
            primary["local_only"],
            primary["fedavg"],
            primary["paired_difference"],
        ),
        (
            "Pooled F1",
            secondary["pooled_f1"]["local_only"],
            secondary["pooled_f1"]["fedavg"],
            secondary["pooled_f1"]["paired_difference"],
        ),
        (
            "Class-macro F1",
            secondary["class_macro_f1"]["local_only"],
            secondary["class_macro_f1"]["fedavg"],
            secondary["class_macro_f1"]["paired_difference"],
        ),
    ]
    org_rows = [
        (
            f"Org {org} F1",
            per_org[org]["f1"]["local_only"],
            per_org[org]["f1"]["fedavg"],
            per_org[org]["f1"]["paired_difference"],
        )
        for org in ORGS
    ]

    def row_tex(label, local, fedavg, diff):
        return (
            f"{label} & {pm(local['mean'], local['sd'])} & "
            f"{pm(fedavg['mean'], fedavg['sd'])} & "
            f"{pm_signed(diff['mean'], diff['sd'])} & {direction(diff['mean'])} \\\\"
        )

    p = primary["paired_difference"]
    w = primary["wilcoxon_signed_rank"]
    lines = [
        r"\begin{table*}[t]",
        (
            r"\caption{Main comparison: local-only vs.\ FedAvg over five matched "
            r"seeds (42--46). Values are mean $\pm$ sample SD (ddof${=}1$); "
            r"paired differences are FedAvg minus local-only. "
            rf"Organization-mean F1: paired difference ${p['mean']:+.4f}$ "
            rf"(95\% t-CI $[{p['ci_95'][0]:.4f}, {p['ci_95'][1]:.4f}]$, "
            rf"$t={p['t_statistic']:.2f}$, df$={p['degrees_of_freedom']}$, "
            rf"two-sided $p={p['t_p_two_sided_exact']:.4f}$; exact Wilcoxon "
            rf"$W={w['statistic']:.0f}$, two-sided $p={w['p_two_sided_exact']:.4f}$, "
            rf"$n={w['n']}$). All five seeds favor FedAvg on organization-mean F1; "
            r"pooled and class-macro F1 decrease on average (four of the five "
            r"seeds). Five seeds provide exploratory evidence only.}"
        ),
        r"\label{tab:detection}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Metric & Local-only & FedAvg & Paired diff & Direction \\",
        r"\midrule",
    ]
    lines.extend(row_tex(*row) for row in rows)
    lines.append(r"\midrule")
    lines.extend(row_tex(*row) for row in org_rows)
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\vspace{2pt}",
            (
                r"{\footnotesize All runs: CUDA, NVIDIA GeForce RTX 3050 A Laptop "
                r"GPU (4{,}094 MiB), PyTorch 2.14.0+cu130, PyG 2.8.0. Protocol "
                r"\texttt{paper-finalization-v1}: NF-ToN-IoT-v3, 826{,}309-row "
                r"sample, synthetic attack-family partition, class-conditional "
                r"sequential temporal split (0.7/0.1/0.2), nine split-isolated "
                r"organization graphs, 90 local updates per organization "
                r"(local-only: 90 epochs, one persistent Adam; FedAvg: 30 rounds "
                r"$\times$ 3 epochs, fresh Adam per client-round), matched "
                r"seed-specific initialization. Pooled F1 and class-macro F1 are "
                r"computed over the union of the three organization test sets; "
                r"class-macro F1 is the two-class macro average over benign and "
                r"attack.}"
            ),
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    lo, fa, manifest, graph_provenance = load_inputs()
    checks, init_hashes = verify(lo, fa, manifest, graph_provenance)
    per_seed, diffs, per_org_diffs = per_seed_payload(lo, fa)

    lo_omf = [lo["per_seed"][str(s)]["organization_mean_f1"] for s in SEEDS]
    fa_omf = [fa["per_seed"][str(s)]["organization_mean_f1"] for s in SEEDS]
    lo_pf = [lo["per_seed"][str(s)]["pooled_f1"] for s in SEEDS]
    fa_pf = [fa["per_seed"][str(s)]["pooled_f1"] for s in SEEDS]
    lo_cmf = [lo["per_seed"][str(s)]["class_macro_f1"] for s in SEEDS]
    fa_cmf = [fa["per_seed"][str(s)]["class_macro_f1"] for s in SEEDS]

    primary_block = metric_block(lo_omf, fa_omf)
    primary_block["name"] = "organization_mean_f1"
    primary_block["wilcoxon_signed_rank"] = wilcoxon_exact(
        primary_block["paired_difference"]["values"]
    )

    comparison = {
        "analysis_version": "paper-consistency-pass-v1",
        "generated_from": {
            "local_only": str(LO_PATH),
            "fedavg": str(FA_PATH),
            "manifest": str(MANIFEST_PATH),
            "graph_provenance": (
                str(GRAPH_PROVENANCE_PATH) if graph_provenance is not None else None
            ),
            "local_only_sha256": file_sha256(LO_PATH),
            "fedavg_sha256": file_sha256(FA_PATH),
            "manifest_sha256": file_sha256(MANIFEST_PATH),
        },
        "verification": checks,
        "initialization_hashes": init_hashes,
        "environment": {
            "conda_env": lo["environment"]["conda_env"],
            "python": lo["environment"]["python"],
            "torch": lo["environment"]["torch"],
            "torch_cuda_build": lo["environment"]["torch_cuda_build"],
            "torch_geometric": lo["environment"]["torch_geometric"],
            "device": lo["device"]["type"],
            "gpu": lo["environment"]["gpu"]["name"],
            "driver": lo["environment"]["driver_version"],
            "total_memory_bytes": lo["environment"]["device_total_memory_bytes"],
        },
        "graph_provenance": graph_block(lo, graph_provenance),
        "protocol": lo["protocol"],
        "dataset": lo["dataset"],
        "partition_mode": lo["partition_mode"],
        "per_seed": per_seed,
        "primary_metric": primary_block,
        "secondary_metrics": {
            "pooled_f1": metric_block(lo_pf, fa_pf),
            "class_macro_f1": metric_block(lo_cmf, fa_cmf),
        },
        "per_organization": per_organization_payload(lo, fa),
        "metric_decomposition": None,  # filled below once per_organization exists
        "org_a_variance_investigation": None,
        "runtimes": runtime_payload(lo, fa),
        "memory": memory_payload(lo, fa),
        "interpretation": {
            "organization_mean_f1_improves_under_fedavg": (
                primary_block["paired_difference"]["mean"] > 0
            ),
            "organization_mean_f1_all_seeds_positive": primary_block[
                "paired_difference"
            ]["all_positive"],
            "pooled_f1_decreases_under_fedavg": mean(fa_pf) < mean(lo_pf),
            "class_macro_f1_decreases_under_fedavg": mean(fa_cmf) < mean(lo_cmf),
            "improvement_concentrated_in_org_a": (
                mean(per_org_diffs["A"])
                > mean(per_org_diffs["B"])
                and mean(per_org_diffs["A"]) > mean(per_org_diffs["C"])
            ),
            "five_seeds_exploratory_only": True,
            "universal_superiority_claimed": False,
            "fairness_claimed": False,
            "generalization_beyond_tested_partition_claimed": False,
        },
        "ddof": {
            "seed_level_sd": 1,
            "note": (
                "All SDs in this file and in the manuscript use the sample "
                "standard deviation (ddof=1). The 'aggregate.std' fields "
                "embedded in the frozen result JSONs are population SDs "
                "(ddof=0) and are not used for paper reporting."
            ),
        },
        "notes": [
            "No experiments were run; this file is derived only from frozen artifacts.",
            "Paired t-test and CI use full-precision per-seed values.",
            "Wilcoxon p-value is exact two-sided by enumeration of all 2^5 sign assignments.",
            "The exact Wilcoxon minimum two-sided p at n=5 is 0.0625.",
        ],
    }
    comparison["metric_decomposition"] = metric_decomposition(
        lo, comparison["per_organization"]
    )
    comparison["org_a_variance_investigation"] = org_a_investigation(
        comparison["per_organization"], comparison["per_seed"]
    )

    OUT_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    table = table_tex(comparison)
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_PATH.write_text(table, encoding="utf-8")

    p = comparison["primary_metric"]["paired_difference"]
    w = comparison["primary_metric"]["wilcoxon_signed_rank"]
    print(f"Wrote {OUT_PATH}")
    print(f"Wrote {TABLE_PATH}")
    print()
    print("=" * 78)
    print("FINAL STATISTICAL ANALYSIS (full precision, ddof=1)")
    print("=" * 78)
    print(f"all_checks_passed={checks['all_checks_passed']}")
    print(f"init_hashes_match={checks['init_hashes_match_all_seeds']}")
    print(
        f"graph_hashes_match={checks.get('graph_hashes_match', 'not_available')}"
    )
    print(
        f"device={comparison['environment']['device']} "
        f"gpu={comparison['environment']['gpu']} "
        f"conda={comparison['environment']['conda_env']}"
    )
    print()
    print("Primary metric: organization_mean_f1")
    for arm in ("local_only", "fedavg"):
        block = comparison["primary_metric"][arm]
        print(
            f"  {arm:11s} mean={block['mean']:.10f} "
            f"sd={block['sd']:.10f} "
            f"95%CI=[{block['ci_95'][0]:.10f}, {block['ci_95'][1]:.10f}]"
        )
    print(
        f"  paired diff mean={p['mean']:.10f} sd={p['sd']:.10f} "
        f"95%CI=[{p['ci_95'][0]:.10f}, {p['ci_95'][1]:.10f}]"
    )
    print(
        f"  t={p['t_statistic']:.10f} df={p['degrees_of_freedom']} "
        f"p_two_sided={p['t_p_two_sided_exact']:.10f}"
    )
    print(
        f"  Wilcoxon W={w['statistic']:.0f} p_exact_two_sided="
        f"{w['p_two_sided_exact']:.10f} n={w['n']}"
    )
    print()
    print("Secondary metrics")
    for name in ("pooled_f1", "class_macro_f1"):
        block = comparison["secondary_metrics"][name]
        print(
            f"  {name}: local={block['local_only']['mean']:.10f}"
            f"+/-{block['local_only']['sd']:.10f} "
            f"fedavg={block['fedavg']['mean']:.10f}"
            f"+/-{block['fedavg']['sd']:.10f} "
            f"diff={block['paired_difference']['mean']:+.10f}"
            f"+/-{block['paired_difference']['sd']:.10f}"
        )
    print()
    print("Per-organization F1")
    for org in ORGS:
        block = comparison["per_organization"][org]["f1"]
        print(
            f"  Org {org}: local={block['local_only']['mean']:.10f}"
            f"+/-{block['local_only']['sd']:.10f} "
            f"fedavg={block['fedavg']['mean']:.10f}"
            f"+/-{block['fedavg']['sd']:.10f} "
            f"diff={block['paired_difference']['mean']:+.10f}"
            f"+/-{block['paired_difference']['sd']:.10f}"
        )
    print()
    print("Organization A variance")
    oa = comparison["org_a_variance_investigation"]["summary"]
    print(
        f"  local sd={oa['local_only']['sd']:.10f} "
        f"range=[{oa['local_only']['min']:.10f}, {oa['local_only']['max']:.10f}]"
    )
    print(
        f"  fedavg sd={oa['fedavg']['sd']:.10f} "
        f"range=[{oa['fedavg']['min']:.10f}, {oa['fedavg']['max']:.10f}] "
        f"sd_ratio={oa['sd_ratio_fedavg_over_local']:.4f}"
    )
    print(f"  all_five_seeds_improve={oa['all_five_seeds_improve']}")
    print()
    print("Interpretation flags")
    for key, value in comparison["interpretation"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
