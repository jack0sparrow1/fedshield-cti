"""
eval/m2_aiml/generate_figures_d11.py
FedShield-CTI — Day 11: Figure generation for M2 (AI/ML)
Owner: M2

Generates:
  Fig 1 — F1 per round curve (federated uplift across 20 rounds, per org + global)
  Fig 2 — Backbone ablation bar chart (GCN vs R-GAT vs GraphSAGE, v3)
  Fig 3 — Privacy-utility: PSI on vs off (3 arms × 3 orgs)
  Fig 4 — xAI structured alert: feature importances for 3 flagged scanning flows

Sources:
  Fig 1: results/pipeline_logs/training_log_psi.json
  Fig 2: results/backbone_ablation.json
  Fig 3: eval/m5_privacy/results/psi_mechanism_study.json
  Fig 4: eval/m2_aiml/xai_explanations.json

Output: eval/m2_aiml/fig1_f1_per_round.png
        eval/m2_aiml/fig2_backbone_ablation.png
        eval/m2_aiml/fig3_privacy_utility.png
        eval/m2_aiml/fig4_xai_alerts.png
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.join(SCRIPT_DIR, "..", "..")

TRAINING_LOG    = os.path.join(ROOT, "results", "pipeline_logs", "training_log_psi.json")
BACKBONE_FILE   = os.path.join(ROOT, "results", "backbone_ablation.json")
PSI_STUDY_FILE  = os.path.join(ROOT, "eval", "m5_privacy", "results", "psi_mechanism_study.json")
XAI_FILE        = os.path.join(SCRIPT_DIR, "xai_explanations.json")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Fig 1: F1 per round ───────────────────────────────────────────────────────

def fig1_f1_per_round():
    rounds_data = load_json(TRAINING_LOG)

    rounds   = [r["round"]     for r in rounds_data]
    global_f1 = [r["global_f1"] for r in rounds_data]
    org_a    = [r["org_A_f1"]  for r in rounds_data]
    org_b    = [r["org_B_f1"]  for r in rounds_data]
    org_c    = [r["org_C_f1"]  for r in rounds_data]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(rounds, global_f1, "ko-", linewidth=2.0,   ms=7, label=f"Global  (final {global_f1[-1]:.3f})", zorder=5)
    ax.plot(rounds, org_a,    "s--", color="#F44336", linewidth=1.4, ms=5, label=f"Org A   (final {org_a[-1]:.3f})")
    ax.plot(rounds, org_b,    "^--", color="#2196F3", linewidth=1.4, ms=5, label=f"Org B   (final {org_b[-1]:.3f})")
    ax.plot(rounds, org_c,    "D--", color="#4CAF50", linewidth=1.4, ms=5, label=f"Org C   (final {org_c[-1]:.3f})")

    # annotate start and end global F1
    ax.annotate(f"{global_f1[0]:.3f}", xy=(rounds[0], global_f1[0]),
                xytext=(rounds[0]+0.3, global_f1[0]-0.035), fontsize=8, color="black")
    ax.annotate(f"{global_f1[-1]:.3f}", xy=(rounds[-1], global_f1[-1]),
                xytext=(rounds[-1]-2.5, global_f1[-1]+0.02), fontsize=8.5, color="black", fontweight="bold")

    ax.set_xlabel("Federated Round", fontsize=10)
    ax.set_ylabel("Macro F1", fontsize=10)
    ax.set_title(
        "Fig 1 — Federated Training: F1 Per Round (FedProx µ=0.1, 20 rounds)\n"
        "NF-ToN-IoT-v3, attack_family partition, PSI-enabled Flower client",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(rounds)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)

    # uplift annotation
    uplift = global_f1[-1] - global_f1[0]
    ax.annotate(
        f"Uplift: +{uplift:.3f}",
        xy=(10, (global_f1[0] + global_f1[-1]) / 2),
        fontsize=9, color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="#aaa", alpha=0.9),
    )

    fig.tight_layout()
    out = os.path.join(SCRIPT_DIR, "fig1_f1_per_round.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[M2] Saved: {out}")
    return out


# ── Fig 2: Backbone ablation bar chart ────────────────────────────────────────

def fig2_backbone_ablation():
    data = load_json(BACKBONE_FILE)
    summ = data["summary_best_of_N"]

    backbones  = ["GCN",          "R-GAT (GAT)",    "GraphSAGE"]
    keys       = ["gcn",          "gat",             "sage"]
    means      = [summ[k]["macro_test_f1_mean"] for k in keys]
    stds       = [summ[k]["macro_test_f1_std"]  for k in keys]
    colors     = ["#2196F3",      "#F44336",         "#4CAF50"]

    x = np.arange(len(backbones))
    width = 0.45

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(x, means, width, yerr=stds, capsize=6,
                  color=colors, alpha=0.85, edgecolor="black", linewidth=0.7,
                  error_kw={"elinewidth": 1.5, "ecolor": "black"})

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + std + 0.006,
                f"{mean:.4f}\n±{std:.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(backbones, fontsize=10)
    ax.set_ylabel("Mean Test F1 (5 seeds, 120 epochs)", fontsize=10)
    ax.set_ylim(0.6, 1.02)
    ax.set_title(
        "Fig 2 — Backbone Ablation: GCN vs R-GAT vs GraphSAGE\n"
        "NF-ToN-IoT-v3, local-only, 5 seeds (42–46), best-val early stop",
        fontsize=11, fontweight="bold",
    )
    ax.axhline(0.9, linestyle=":", color="#888", linewidth=0.8, alpha=0.6)
    ax.grid(axis="y", alpha=0.3)

    # note: R-GAT is production model for xAI
    ax.annotate(
        "★ Production model\n  (xAI mechanism)",
        xy=(1, means[1]),
        xytext=(1.35, means[1] - 0.07),
        fontsize=8, color="#F44336",
        arrowprops=dict(arrowstyle="->", color="#F44336", lw=1.2),
    )

    fig.tight_layout()
    out = os.path.join(SCRIPT_DIR, "fig2_backbone_ablation.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[M2] Saved: {out}")
    return out


# ── Fig 3: Privacy-utility PSI ────────────────────────────────────────────────

def fig3_privacy_utility():
    data = load_json(PSI_STUDY_FILE)

    orgs  = ["Org A", "Org B", "Org C"]
    # arm 1: no PSI (F1 without PSI ≈ corroboration OFF; use "with" - delta as baseline)
    # We have three arms: no-PSI baseline, 1-bit corroboration, subgraph extension
    # No-PSI F1 is derived as: WITH - delta for each arm

    # 1-bit corroboration deltas (per org)
    corr_delta = [
        data["corroboration_1bit"]["per_org"]["A"],
        data["corroboration_1bit"]["per_org"]["B"],
        data["corroboration_1bit"]["per_org"]["C"],
    ]

    # subgraph extension (upper bound) deltas (per org)
    sub_delta = [
        data["payload_subgraph_extension_upperbound"]["per_org"]["A"],
        data["payload_subgraph_extension_upperbound"]["per_org"]["B"],
        data["payload_subgraph_extension_upperbound"]["per_org"]["C"],
    ]

    x     = np.arange(len(orgs))
    width = 0.28

    colors = {"no_psi": "#90A4AE", "corr": "#FF9800", "sub": "#4CAF50"}

    fig, ax = plt.subplots(figsize=(8, 5))

    b1 = ax.bar(x - width, [0, 0, 0],   width, label="No PSI (baseline)",       color=colors["no_psi"],  alpha=0.9, edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x,         corr_delta,  width, label="1-bit corroboration (live)", color=colors["corr"], alpha=0.9, edgecolor="black", linewidth=0.6)
    b3 = ax.bar(x + width, sub_delta,   width, label="Subgraph extension (upper bound)", color=colors["sub"], alpha=0.9, edgecolor="black", linewidth=0.6)

    for bar, val in zip(b2, corr_delta):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + (0.002 if val >= 0 else -0.004),
                f"{val:+.3f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5)
    for bar, val in zip(b3, sub_delta):
        ax.text(bar.get_x() + bar.get_width()/2,
                val + (0.002 if val >= 0 else -0.004),
                f"{val:+.3f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(orgs, fontsize=10)
    ax.set_ylabel("ΔF1 vs No-PSI Baseline", fontsize=10)
    ax.set_ylim(-0.04, 0.07)
    ax.set_title(
        "Fig 3 — Privacy-Utility: PSI Contribution to F1\n"
        "NF-ToN-IoT-v3 | 1-bit corroboration ≈ 0 (noise); subgraph extension = real gain on Org A",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    net_note = (
        f"Net ΔF1: corroboration {data['corroboration_1bit']['net_uplift']:+.3f}  |  "
        f"subgraph {data['payload_subgraph_extension_upperbound']['net_uplift']:+.3f}"
    )
    ax.text(0.5, 0.02, net_note, transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8.5, color="#555",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.9))

    fig.tight_layout()
    out = os.path.join(SCRIPT_DIR, "fig3_privacy_utility.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[M2] Saved: {out}")
    return out


# ── Fig 4: xAI structured alert visualization ─────────────────────────────────

def fig4_xai_alerts():
    data  = load_json(XAI_FILE)
    nodes = data["node_explanations"][:3]  # show first 3 of 5

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(
        "Fig 4 — xAI Structured Alerts: GNNExplainer on High-Confidence Malicious Flows\n"
        "Org A (scanning specialist), R-GAT backbone, confidence threshold > 0.85",
        fontsize=11, fontweight="bold", y=1.01,
    )

    for ax, node in zip(axes, nodes):
        feats  = node["top3_features"]
        names  = [f["name"].replace("_", "\n") for f in feats]
        imps   = [f["importance"] for f in feats]
        colors = ["#F44336", "#FF9800", "#2196F3"]

        bars = ax.barh(range(3), imps, color=colors, edgecolor="black", linewidth=0.5, alpha=0.9)
        ax.set_yticks(range(3))
        ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Importance Score", fontsize=8)
        ax.invert_yaxis()

        # top edge mask summary
        top_edge = node["top3_edges"][0]["edge_type"]
        edge_short = top_edge.replace("ip--communicates_with-->ip", "ip→ip (fan-out)")

        ax.set_title(
            f"Alert {nodes.index(node)+1}: {node['attack_label'].upper()}\n"
            f"IP: {node['source_ip']}  |  Conf: {node['confidence']:.3f}\n"
            f"Top edge: {edge_short}",
            fontsize=8.5, fontweight="bold",
        )
        ax.grid(axis="x", alpha=0.3)

        # value labels
        for bar, imp in zip(bars, imps):
            ax.text(imp + 0.01, bar.get_y() + bar.get_height()/2,
                    f"{imp:.3f}", va="center", fontsize=8)

    # shared finding note
    fig.text(
        0.5, -0.04,
        "Finding: scanning is explained by IP host-fanout edges + packet-volume features (NUM_PKTS_*, TCP_FLAGS) — "
        "NOT port entropy.\nRelational graph structure (ip→ip communicates_with) carries the primary signal.",
        ha="center", fontsize=8.5, style="italic", color="#333",
    )

    fig.tight_layout(rect=[0, 0.0, 1, 1])
    out = os.path.join(SCRIPT_DIR, "fig4_xai_alerts.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[M2] Saved: {out}")
    return out


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fig1_f1_per_round()
    fig2_backbone_ablation()
    fig3_privacy_utility()
    fig4_xai_alerts()
    print("[M2] Day 11 figures complete.")
