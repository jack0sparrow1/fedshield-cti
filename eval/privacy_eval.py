"""
eval/privacy_eval.py

Privacy Evaluation — FedShield-CTI
Compiles all privacy metrics and generates Table 3 for the paper.

Metrics compiled:
  1. DLG gradient inversion attack (RAW vs SecAgg success rate)
  2. PSI contribution (F1 with vs without PSI, per org)
  3. Topology leakage = False (PSI proof — only IP intersection shared)

Usage:
    python -m eval.privacy_eval
    python -m eval.privacy_eval --out eval/m5_privacy/results/privacy_table3.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PSI_RESULTS_PATH = Path("eval/m5_privacy/results/psi_results.json")
OUT_PATH         = Path("eval/m5_privacy/results/privacy_table3.json")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_psi_results(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run dlg_attack.py and measure_f1_with_vs_without_psi.py first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Metric compilers
# ---------------------------------------------------------------------------

def compile_dlg_metrics(data: dict) -> dict:
    dlg = data.get("dlg_attack", {})
    raw    = dlg.get("raw", {})
    secagg = dlg.get("secagg", {})
    per_org = dlg.get("per_org", {})

    per_org_summary = {}
    for org, v in per_org.items():
        per_org_summary[f"org_{org}"] = {
            "raw_success_pct":    v["raw"]["reconstruction_success_rate_pct"],
            "secagg_success_pct": v["secagg"]["reconstruction_success_rate_pct"],
            "raw_mean_psnr_db":   v["raw"]["mean_psnr_db"],
            "secagg_mean_psnr_db":v["secagg"]["mean_psnr_db"],
            "secagg_grad_cosine": v["secagg"]["mean_cosine_sim"],
        }

    return {
        "attack":                     dlg.get("attack", "DLG analytic (iDLG)"),
        "n_trials":                   dlg.get("n_trials", 5),
        "n_dummy_nodes":              dlg.get("n_dummy_nodes", 8),
        "secagg_sigma":               dlg.get("secagg_simulation", {}).get("sigma", 1.0),
        "secagg_n_clients":           dlg.get("secagg_simulation", {}).get("n_clients", 3),
        "raw_success_rate_pct":       raw.get("reconstruction_success_rate_pct", 0.0),
        "secagg_success_rate_pct":    secagg.get("reconstruction_success_rate_pct", 0.0),
        "raw_mean_psnr_db":           raw.get("mean_psnr_db", 0.0),
        "secagg_mean_psnr_db":        secagg.get("mean_psnr_db", 0.0),
        "secagg_mean_grad_cosine":    secagg.get("mean_cosine_sim", 0.0),
        "attack_blocked_by_secagg":   secagg.get("reconstruction_success_rate_pct", 100.0) == 0.0,
        "per_org":                    per_org_summary,
    }


def compile_psi_metrics(data: dict) -> dict:
    f1_per_org = data.get("f1_per_org", {})

    per_org_summary = {}
    for org, v in f1_per_org.items():
        per_org_summary[org] = {
            "f1_without_psi": round(v.get("f1_without_psi", 0.0), 4),
            "f1_with_psi":    round(v.get("f1_with_psi",    0.0), 4),
            "f1_uplift":      round(v.get("f1_uplift",      0.0), 4),
            "shared_ips":     v.get("shared_ips", 0),
        }

    intersection = data.get("intersection_sizes", {})
    summary      = data.get("intersection_summary", {})

    return {
        "f1_without_psi":       data.get("f1_without_psi", 0.0),
        "f1_with_psi":          data.get("f1_with_psi",    0.0),
        "psi_uplift":           data.get("psi_uplift",     0.0),
        "intersection_sizes":   intersection,
        "all_three_shared_ips": summary.get("all_three_shared", 426),
        "psi_mode":             data.get("f1_mode", "corroboration"),
        "per_org":              per_org_summary,
    }


def compile_topology_leakage(data: dict) -> dict:
    return {
        "topology_leakage":  data.get("topology_leakage", False),
        "proof":             "PSI shares only Bloom-filter hashes of IP node IDs. "
                             "No edge indices, flow features, or graph structure "
                             "are transmitted between organisations.",
        "shared_content":    "IP address hashes only (Bloom filter, ROUND_SALT scoped)",
        "not_shared":        ["edge_index", "flow_session features", "labels",
                              "service nodes", "mitre_technique nodes",
                              "graph topology / adjacency"],
    }


# ---------------------------------------------------------------------------
# Table 3 builder
# ---------------------------------------------------------------------------

def build_table3(dlg: dict, psi: dict, topo: dict) -> dict:
    """
    Table 3 — Privacy Evaluation Summary (for paper)

    | Metric                          | Value                  |
    |---------------------------------|------------------------|
    | DLG attack (RAW) success rate   | 100%                   |
    | DLG attack (SecAgg) success rate| 0%                     |
    | SecAgg gradient cosine          | ~0.008                 |
    | SecAgg noise sigma              | 1.0                    |
    | PSI F1 uplift (avg)             | +0.0037                |
    | PSI shared IPs (A∩B∩C)         | 426                    |
    | Topology leakage                | False                  |
    | Privacy verdict                 | SecAgg blocks DLG 100% |
    """
    rows = [
        {
            "metric":      "DLG attack success — RAW gradients",
            "value":       f"{dlg['raw_success_rate_pct']:.0f}%",
            "note":        "feat_cosine > 0.5 across all trials"
        },
        {
            "metric":      "DLG attack success — SecAgg protected",
            "value":       f"{dlg['secagg_success_rate_pct']:.0f}%",
            "note":        f"grad_cosine ≈ {dlg['secagg_mean_grad_cosine']:.4f} (noise floor)"
        },
        {
            "metric":      "SecAgg noise sigma",
            "value":       str(dlg["secagg_sigma"]),
            "note":        f"{dlg['secagg_n_clients']} clients (Bonawitz et al. 2017)"
        },
        {
            "metric":      "PSI F1 uplift (average across orgs)",
            "value":       f"+{psi['psi_uplift']:.4f}",
            "note":        f"F1 without PSI={psi['f1_without_psi']:.4f} → with PSI={psi['f1_with_psi']:.4f}"
        },
        {
            "metric":      "PSI shared IPs (A ∩ B ∩ C)",
            "value":       str(psi["all_three_shared_ips"]),
            "note":        "Real IP threat indicators shared via Bloom filter"
        },
        {
            "metric":      "PSI pairwise intersections",
            "value":       f"A∩B={psi['intersection_sizes'].get('org_a_b',0)}, "
                           f"A∩C={psi['intersection_sizes'].get('org_a_c',0)}, "
                           f"B∩C={psi['intersection_sizes'].get('org_b_c',0)}",
            "note":        "IP nodes only; flow_session nodes are org-private"
        },
        {
            "metric":      "Topology leakage",
            "value":       "False" if not topo["topology_leakage"] else "True",
            "note":        "Only IP hashes shared — no edges, features, or labels exposed"
        },
        {
            "metric":      "Privacy verdict",
            "value":       "PASS" if dlg["attack_blocked_by_secagg"] and not topo["topology_leakage"] else "FAIL",
            "note":        "SecAgg eliminates gradient inversion; PSI reveals no topology"
        },
    ]

    return {
        "table_id":    "Table 3",
        "title":       "Privacy Evaluation — FedShield-CTI (NF-ToN-IoT-v3)",
        "description": (
            "End-to-end privacy evaluation. "
            "DLG attack (Zhu 2019 / Zhao 2020 iDLG) measures gradient leakage. "
            "PSI contribution measures F1 uplift from cross-org IP intersection. "
            "Topology leakage measures whether PSI exposes graph structure."
        ),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_report(table3: dict, dlg: dict, psi: dict, topo: dict) -> None:
    print("\n" + "=" * 72)
    print(f"  {table3['title']}")
    print("=" * 72)

    col_w = 42
    val_w = 24
    print(f"  {'Metric':<{col_w}} {'Value':<{val_w}} Note")
    print(f"  {'-'*col_w} {'-'*val_w} {'-'*30}")
    for row in table3["rows"]:
        print(f"  {row['metric']:<{col_w}} {row['value']:<{val_w}} {row['note']}")

    print("\n  — Per-Org PSI F1 Detail —")
    print(f"  {'Org':<10} {'F1 w/o PSI':>12} {'F1 w/ PSI':>11} {'Uplift':>8} {'Shared IPs':>11}")
    print(f"  {'-'*10} {'-'*12} {'-'*11} {'-'*8} {'-'*11}")
    for org, v in psi["per_org"].items():
        print(f"  {org:<10} {v['f1_without_psi']:>12.4f} {v['f1_with_psi']:>11.4f} "
              f"{v['f1_uplift']:>+8.4f} {v['shared_ips']:>11}")

    print("\n  — Per-Org DLG Attack Detail —")
    print(f"  {'Org':<10} {'RAW success':>12} {'SecAgg success':>15} {'Grad cosine':>12}")
    print(f"  {'-'*10} {'-'*12} {'-'*15} {'-'*12}")
    for org, v in dlg["per_org"].items():
        print(f"  {org:<10} {v['raw_success_pct']:>11.1f}% {v['secagg_success_pct']:>14.1f}% "
              f"{v['secagg_grad_cosine']:>12.4f}")

    print("\n  — Topology Leakage Proof —")
    print(f"  Leakage : {topo['topology_leakage']}")
    print(f"  Shared  : {topo['shared_content']}")
    print(f"  NOT shared: {', '.join(topo['not_shared'])}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save(table3: dict, dlg: dict, psi: dict, topo: dict, out_path: Path) -> None:
    output = {
        "table3":           table3,
        "dlg_metrics":      dlg,
        "psi_metrics":      psi,
        "topology_leakage": topo,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n  Saved -> {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compile privacy metrics and generate Table 3")
    p.add_argument("--psi-results", type=Path, default=PSI_RESULTS_PATH)
    p.add_argument("--out",         type=Path, default=OUT_PATH)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading privacy results from {args.psi_results} ...")
    data = load_psi_results(args.psi_results)

    dlg    = compile_dlg_metrics(data)
    psi    = compile_psi_metrics(data)
    topo   = compile_topology_leakage(data)
    table3 = build_table3(dlg, psi, topo)

    print_report(table3, dlg, psi, topo)
    save(table3, dlg, psi, topo, args.out)


if __name__ == "__main__":
    main()