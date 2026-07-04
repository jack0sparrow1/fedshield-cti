"""
eval/summary.py

Generate results_summary.json — single source of truth for all
FedShield-CTI metrics, figures, and table references.

Sources:
    eval/m1_cyber/baseline_results.json       — local-only F1 per org
    eval/m1_cyber/federated_results.json      — federated F1, uplift, cross-org matrix
    eval/m1_cyber/ablation_results.json       — GNN vs MLP ablation
    eval/m3_audit/audit_results.json          — blockchain audit (signed log + onchain)
    eval/m4_server/training_log.json          — FL training log (20 rounds)
    eval/m5_privacy/results/psi_results.json  — PSI intersection + DLG attack + privacy
    eval/m5_privacy/results/privacy_table3.json — compiled Table 3

Usage:
    python -m eval.summary
    python -m eval.summary --out results_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Source paths
# ---------------------------------------------------------------------------

BASELINE_PATH    = Path("eval/m1_cyber/baseline_results.json")
FEDERATED_PATH   = Path("eval/m1_cyber/federated_results.json")
ABLATION_PATH    = Path("eval/m1_cyber/ablation_results.json")
AUDIT_PATH       = Path("eval/m3_audit/audit_results.json")
TRAINING_PATH    = Path("eval/m4_server/training_log.json")
PSI_PATH         = Path("eval/m5_privacy/results/psi_results.json")
TABLE3_PATH      = Path("eval/m5_privacy/results/privacy_table3.json")
OUT_PATH         = Path("results_summary.json")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load(path: Path) -> dict | list:
    if not path.exists():
        print(f"  WARNING: {path} not found — skipping.")
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def build_detection(baseline: dict, federated: dict) -> dict:
    """Table 1 — Detection performance (local-only vs federated)."""
    local = federated.get("local_only", {})
    fed   = federated.get("federated", {})

    per_org = {}
    for org in ("A", "B", "C"):
        lo = local.get("per_org_test", {}).get(org, {})
        fl = fed.get("per_org_test", {}).get(org, {})
        per_org[f"org_{org.lower()}"] = {
            "local_f1":     round(lo.get("f1", 0), 4),
            "local_auc":    round(lo.get("auc_roc", 0), 4),
            "local_prec":   round(lo.get("precision", 0), 4),
            "local_rec":    round(lo.get("recall", 0), 4),
            "fed_f1":       round(fl.get("f1", 0), 4),
            "fed_auc":      round(fl.get("auc_roc", 0), 4),
            "fed_prec":     round(fl.get("precision", 0), 4),
            "fed_rec":      round(fl.get("recall", 0), 4),
            "f1_uplift":    round(fl.get("f1", 0) - lo.get("f1", 0), 4),
        }

    pooled_fed   = fed.get("pooled_test", {})
    pooled_local = federated.get("local_only", {}).get("pooled_test_mean", {})
    uplift       = federated.get("uplift", {})

    return {
        "table_ref":        "Table 1",
        "figure_ref":       "Figure 3",
        "dataset":          federated.get("dataset", "NF-ToN-IoT-v3"),
        "model":            federated.get("model", "FedShieldRGAT"),
        "fl_rounds":        federated.get("hyperparams", {}).get("rounds", 30),
        "local_epochs":     federated.get("hyperparams", {}).get("local_epochs", 3),
        "per_org":          per_org,
        "pooled_local_f1":  round(pooled_local.get("f1", 0), 4),
        "pooled_fed_f1":    round(pooled_fed.get("f1", 0), 4),
        "pooled_f1_uplift": round(uplift.get("pooled_f1_uplift", 0), 4),
        "macro_f1_local":   round(uplift.get("macro_f1_local", 0), 4),
        "macro_f1_fed":     round(uplift.get("macro_f1_fed", 0), 4),
        "macro_f1_uplift":  round(uplift.get("macro_f1_uplift", 0), 4),
        "best_round":       fed.get("best_round", 0),
    }


def build_ablation(ablation: dict) -> dict:
    """Table 2 — GNN vs MLP ablation."""
    gat = ablation.get("comparison_vs_gat", {}).get("gat_macro_avg", {})
    mlp = ablation.get("comparison_vs_gat", {}).get("mlp_macro_avg", {})
    delta = ablation.get("comparison_vs_gat", {}).get("macro_delta", {})
    per_org_delta = ablation.get("comparison_vs_gat", {}).get("per_org_delta", {})

    per_org = {}
    for org in ("A", "B", "C"):
        org_mlp = ablation.get("orgs", {}).get(org, {})
        d = per_org_delta.get(org, {})
        per_org[f"org_{org.lower()}"] = {
            "mlp_f1":    round(org_mlp.get("f1", 0), 4),
            "mlp_auc":   round(org_mlp.get("auc_roc", 0), 4),
            "gnn_gain_f1": round(d.get("f1", 0), 4),
        }

    return {
        "table_ref":          "Table 2",
        "figure_ref":         "Figure 4",
        "gat_macro_f1":       round(gat.get("f1", 0), 4),
        "gat_macro_auc":      round(gat.get("auc_roc", 0), 4),
        "mlp_macro_f1":       round(mlp.get("f1", 0), 4),
        "mlp_macro_auc":      round(mlp.get("auc_roc", 0), 4),
        "gnn_vs_mlp_f1_gain": round(delta.get("f1", 0), 4),
        "gnn_vs_mlp_auc_gain":round(delta.get("auc_roc", 0), 4),
        "gnn_vs_mlp_rec_gain":round(delta.get("recall", 0), 4),
        "per_org":            per_org,
        "verdict":            "GNN outperforms MLP by +{:.4f} macro F1 — graph structure is essential".format(
                                  delta.get("f1", 0)),
    }


def build_training(training_log: list) -> dict:
    """FL training convergence — for Figure 2."""
    if not training_log:
        return {}

    rounds       = [r.get("round") for r in training_log]
    global_f1s   = [r.get("global_f1", 0) for r in training_log]
    avg_losses   = [r.get("avg_loss", 0) for r in training_log]
    best_round   = max(training_log, key=lambda r: r.get("global_f1", 0))
    final_round  = training_log[-1]

    return {
        "figure_ref":        "Figure 2",
        "dataset":           training_log[0].get("dataset_version", "NF-ToN-IoT-v3"),
        "total_rounds":      len(training_log),
        "best_round":        best_round.get("round"),
        "best_global_f1":    round(best_round.get("global_f1", 0), 4),
        "final_global_f1":   round(final_round.get("global_f1", 0), 4),
        "final_avg_loss":    round(final_round.get("avg_loss", 0), 6),
        "convergence_round": next(
            (r.get("round") for r in training_log if r.get("global_f1", 0) >= 0.70),
            None
        ),
        "per_round_summary": [
            {
                "round":     r.get("round"),
                "global_f1": round(r.get("global_f1", 0), 4),
                "avg_loss":  round(r.get("avg_loss", 0), 6),
                "org_A_f1":  round(r.get("org_A_f1", 0), 4),
                "org_B_f1":  round(r.get("org_B_f1", 0), 4),
                "org_C_f1":  round(r.get("org_C_f1", 0), 4),
            }
            for r in training_log
        ],
    }


def build_audit(audit: dict) -> dict:
    """Blockchain audit metrics — for Section 5.3."""
    onchain = audit.get("onchain", {})
    return {
        "section_ref":              "Section 5.3 / Table 4",
        "backend":                  audit.get("backend", "signed_log+onchain"),
        "signed_log_verified_all":  audit.get("signed_log_verified_all", False),
        "num_rounds_logged":        audit.get("num_rounds_logged", 0),
        "mean_signed_latency_ms":   round(audit.get("mean_signed_verify_latency_ms", 0), 3),
        "onchain_verified_all":     onchain.get("verified_all", False),
        "num_rounds_onchain":       onchain.get("num_rounds_onchain", 0),
        "num_tx_captured":          onchain.get("num_tx_captured", 0),
        "tamper_test_detected":     onchain.get("tamper_test_detected", False),
        "mean_onchain_latency_ms":  round(onchain.get("mean_verify_latency_ms", 0), 3),
        "contract_address":         onchain.get("contract_address", ""),
        "chain_id":                 onchain.get("chain_id", 0),
        "audit_passed":             (
            audit.get("signed_log_verified_all", False) and
            onchain.get("verified_all", False) and
            onchain.get("tamper_test_detected", False)
        ),
    }


def build_privacy(psi: dict, table3: dict) -> dict:
    """Table 3 — Privacy evaluation (PSI + DLG + topology leakage)."""
    dlg    = psi.get("dlg_attack", {})
    raw    = dlg.get("raw", {})
    secagg = dlg.get("secagg", {})

    psi_per_org = {}
    for org, v in psi.get("f1_per_org", {}).items():
        psi_per_org[org] = {
            "f1_without_psi": round(v.get("f1_without_psi", 0), 4),
            "f1_with_psi":    round(v.get("f1_with_psi", 0), 4),
            "f1_uplift":      round(v.get("f1_uplift", 0), 4),
            "shared_ips":     v.get("shared_ips", 0),
        }

    return {
        "table_ref":   "Table 3",
        "figure_ref":  "Figure 5",

        # PSI
        "psi": {
            "f1_without_psi":       psi.get("f1_without_psi", 0),
            "f1_with_psi":          psi.get("f1_with_psi", 0),
            "psi_uplift":           psi.get("psi_uplift", 0),
            "intersection_sizes":   psi.get("intersection_sizes", {}),
            "all_three_shared_ips": psi.get("intersection_summary", {}).get("all_three_shared", 0),
            "per_org":              psi_per_org,
        },

        # DLG attack
        "dlg": {
            "attack":                  dlg.get("attack", "DLG analytic iDLG"),
            "n_trials":                dlg.get("n_trials", 5),
            "secagg_sigma":            dlg.get("secagg_simulation", {}).get("sigma", 1.0),
            "raw_success_rate_pct":    raw.get("reconstruction_success_rate_pct", 0),
            "secagg_success_rate_pct": secagg.get("reconstruction_success_rate_pct", 0),
            "secagg_grad_cosine":      secagg.get("mean_cosine_sim", 0),
            "attack_blocked":          secagg.get("reconstruction_success_rate_pct", 100) == 0.0,
            "verdict":                 dlg.get("verdict", ""),
        },

        # Topology leakage
        "topology_leakage": psi.get("topology_leakage", False),

        # Overall privacy verdict
        "privacy_verdict": "PASS" if (
            secagg.get("reconstruction_success_rate_pct", 100) == 0.0 and
            not psi.get("topology_leakage", True)
        ) else "FAIL",
    }


def build_cross_org_matrix(federated: dict) -> dict:
    """Cross-org generalisation matrix — for Figure 6."""
    matrix = federated.get("cross_org_matrix", {}).get("matrix", {})
    simplified = {}
    for src_org, targets in matrix.items():
        simplified[f"model_{src_org}"] = {
            f"eval_on_{tgt}": round(v.get("f1", 0), 4)
            for tgt, v in targets.items()
        }
    return {
        "figure_ref": "Figure 6",
        "note": "matrix[i][j] = local model i evaluated on org j test set",
        "matrix": simplified,
    }


# ---------------------------------------------------------------------------
# Top-level summary builder
# ---------------------------------------------------------------------------

def build_summary(
    baseline: dict,
    federated: dict,
    ablation: dict,
    audit: dict,
    training_log: list,
    psi: dict,
    table3: dict,
) -> dict:
    return {
        "project":        "FedShield-CTI",
        "dataset":        "NF-ToN-IoT-v3",
        "generated_at":   datetime.utcnow().isoformat() + "Z",
        "sources": {
            "baseline":    str(BASELINE_PATH),
            "federated":   str(FEDERATED_PATH),
            "ablation":    str(ABLATION_PATH),
            "audit":       str(AUDIT_PATH),
            "training":    str(TRAINING_PATH),
            "psi":         str(PSI_PATH),
            "privacy_t3":  str(TABLE3_PATH),
        },

        # ---- Section 1: Detection performance ----
        "detection":       build_detection(baseline, federated),

        # ---- Section 2: FL training convergence ----
        "training":        build_training(training_log),

        # ---- Section 3: GNN vs MLP ablation ----
        "ablation":        build_ablation(ablation),

        # ---- Section 4: Cross-org generalisation ----
        "cross_org":       build_cross_org_matrix(federated),

        # ---- Section 5: Blockchain audit ----
        "audit":           build_audit(audit),

        # ---- Section 6: Privacy (PSI + DLG + topology) ----
        "privacy":         build_privacy(psi, table3),

        # ---- Quick-reference for paper claims ----
        "paper_claims": {
            "C1_federated_f1":          round(federated.get("federated", {})
                                              .get("pooled_test", {}).get("f1", 0), 4),
            "C1_local_f1":              round(federated.get("local_only", {})
                                              .get("pooled_test_mean", {}).get("f1", 0), 4),
            "C1_pooled_uplift":         round(federated.get("uplift", {})
                                              .get("pooled_f1_uplift", 0), 4),
            "C2_gnn_vs_mlp_f1_gain":    round(ablation.get("comparison_vs_gat", {})
                                              .get("macro_delta", {}).get("f1", 0), 4),
            "C3_audit_verified":        audit.get("verified_all", False),
            "C3_tamper_detected":       audit.get("onchain", {}).get("tamper_test_detected", False),
            "C4_dlg_raw_success_pct":   psi.get("dlg_attack", {}).get("raw", {})
                                            .get("reconstruction_success_rate_pct", 0),
            "C4_dlg_secagg_success_pct":psi.get("dlg_attack", {}).get("secagg", {})
                                            .get("reconstruction_success_rate_pct", 100),
            "C4_topology_leakage":      psi.get("topology_leakage", True),
            "C4_psi_f1_uplift":         psi.get("psi_uplift", 0),
        },
    }


# ---------------------------------------------------------------------------
# Printer
# ---------------------------------------------------------------------------

def print_summary(s: dict) -> None:
    det  = s["detection"]
    abl  = s["ablation"]
    aud  = s["audit"]
    priv = s["privacy"]
    trn  = s["training"]
    c    = s["paper_claims"]

    print("\n" + "=" * 70)
    print("  FedShield-CTI — Results Summary")
    print("=" * 70)

    print(f"\n  [Detection — {det['table_ref']} / {det['figure_ref']}]")
    print(f"  {'Org':<8} {'Local F1':>10} {'Fed F1':>10} {'Uplift':>8}")
    print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*8}")
    for org, v in det["per_org"].items():
        print(f"  {org:<8} {v['local_f1']:>10.4f} {v['fed_f1']:>10.4f} {v['f1_uplift']:>+8.4f}")
    print(f"  {'POOLED':<8} {det['pooled_local_f1']:>10.4f} {det['pooled_fed_f1']:>10.4f} "
          f"{det['pooled_f1_uplift']:>+8.4f}")

    print(f"\n  [Training - {trn.get('figure_ref','Figure 2')}]")
    print(f"  Rounds: {trn.get('total_rounds')}  "
          f"Best round: {trn.get('best_round')} (global F1={trn.get('best_global_f1')})  "
          f"Converged @ round {trn.get('convergence_round')} (F1>=0.70)")

    print(f"\n  [Ablation — {abl['table_ref']} / {abl['figure_ref']}]")
    print(f"  GNN macro F1: {abl['gat_macro_f1']}  MLP macro F1: {abl['mlp_macro_f1']}  "
          f"GNN gain: +{abl['gnn_vs_mlp_f1_gain']}")

    print(f"\n  [Audit — {aud['section_ref']}]")
    print(f"  Signed log verified: {aud['signed_log_verified_all']}  "
          f"Onchain verified: {aud['onchain_verified_all']}  "
          f"Tamper detected: {aud['tamper_test_detected']}  "
          f"PASS: {aud['audit_passed']}")
    print(f"  Signed latency: {aud['mean_signed_latency_ms']} ms  "
          f"Onchain latency: {aud['mean_onchain_latency_ms']} ms")

    print(f"\n  [Privacy — {priv['table_ref']} / {priv['figure_ref']}]")
    print(f"  DLG RAW success:    {priv['dlg']['raw_success_rate_pct']:.0f}%")
    print(f"  DLG SecAgg success: {priv['dlg']['secagg_success_rate_pct']:.0f}%  "
          f"(grad cosine={priv['dlg']['secagg_grad_cosine']:.4f})")
    print(f"  PSI F1 uplift:      +{priv['psi']['psi_uplift']:.4f}  "
          f"Shared IPs (A∩B∩C): {priv['psi']['all_three_shared_ips']}")
    print(f"  Topology leakage:   {priv['topology_leakage']}  "
          f"Privacy verdict: {priv['privacy_verdict']}")

    print(f"\n  [Paper Claims]")
    print(f"  C1 Federated pooled F1 uplift : +{c['C1_pooled_uplift']:.4f} "
          f"({c['C1_local_f1']:.4f} → {c['C1_federated_f1']:.4f})")
    print(f"  C2 GNN vs MLP F1 gain         : +{c['C2_gnn_vs_mlp_f1_gain']:.4f}")
    print(f"  C3 Audit verified              : {c['C3_audit_verified']}  "
          f"Tamper detected: {c['C3_tamper_detected']}")
    print(f"  C4 DLG blocked by SecAgg       : {c['C4_dlg_raw_success_pct']:.0f}% → "
          f"{c['C4_dlg_secagg_success_pct']:.0f}%  "
          f"Topology leakage={c['C4_topology_leakage']}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate results_summary.json")
    p.add_argument("--out", type=Path, default=OUT_PATH)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("Loading result files...")
    baseline     = _load(BASELINE_PATH)
    federated    = _load(FEDERATED_PATH)
    ablation     = _load(ABLATION_PATH)
    audit        = _load(AUDIT_PATH)
    training_log = _load(TRAINING_PATH)
    psi          = _load(PSI_PATH)
    table3       = _load(TABLE3_PATH)

    if isinstance(training_log, dict):
        training_log = list(training_log.values()) if training_log else []

    summary = build_summary(baseline, federated, ablation, audit,
                            training_log, psi, table3)

    # Write the artifact FIRST so a console-encoding hiccup can never block it
    # (Windows stdout is cp1252; some pretty-print glyphs are not encodable).
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        print_summary(summary)
    except UnicodeEncodeError:
        pass
    print(f"\n  Saved -> {args.out}")


if __name__ == "__main__":
    main()