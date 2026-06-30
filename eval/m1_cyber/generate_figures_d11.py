"""
eval/m1_cyber/generate_figures_d11.py
FedShield-CTI — Day 11: Figure generation for M1 (Cybersecurity)
Owner: M1

Generates:
  Fig 5 — per-attack-type F1 heatmap (3 orgs × 10 classes, local vs federated)
  Fig 6 — Byzantine detection timeline (C4 integrity + cosine distance monitor)

Output: eval/m1_cyber/fig5_attack_heatmap.png
        eval/m1_cyber/fig6_byzantine_timeline.png
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ATTACK_FILE = os.path.join(SCRIPT_DIR, "attack_breakdown_results.json")
REDTEAM_FILE = os.path.join(SCRIPT_DIR, "redteam_results.json")


# ── helpers ────────────────────────────────────────────────────────────────────

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Fig 5: per-attack-type F1 heatmap ─────────────────────────────────────────

def fig5_attack_heatmap():
    data = load_json(ATTACK_FILE)

    classes = [
        "backdoor", "benign", "ddos", "dos", "injection",
        "mitm", "password", "ransomware", "scanning", "xss",
    ]
    class_labels = [c.capitalize() for c in classes]

    col_keys   = ["Org A\n(local)", "Org B\n(local)", "Org C\n(local)", "Federated\n(CE)"]
    col_data   = [
        data["local_only"]["per_org"]["A"]["per_class"],
        data["local_only"]["per_org"]["B"]["per_class"],
        data["local_only"]["per_org"]["C"]["per_class"],
        data["federated"]["ce"]["per_class"],
    ]

    matrix = np.array(
        [[col[cls]["f1"] for col in col_data] for cls in classes]
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.4,
        linecolor="white",
        xticklabels=col_keys,
        yticklabels=class_labels,
        cbar_kws={"label": "F1 Score", "shrink": 0.8},
    )
    ax.set_title(
        "Fig 5 — Per-Attack-Type F1 (Local vs Federated)\nNF-ToN-IoT-v3, attack_family partition",
        fontsize=12, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Training Mode", fontsize=10)
    ax.set_ylabel("Attack Class", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9, rotation=0)

    # annotate macro F1 in column headers
    macro_vals = [
        data["local_only"]["per_org"]["A"]["macro_f1"],
        data["local_only"]["per_org"]["B"]["macro_f1"],
        data["local_only"]["per_org"]["C"]["macro_f1"],
        data["federated"]["ce"]["macro_f1"],
    ]
    for j, mv in enumerate(macro_vals):
        ax.text(
            j + 0.5, len(classes) + 0.55,
            f"macro={mv:.3f}",
            ha="center", va="bottom", fontsize=7.5, color="#333333",
        )

    fig.tight_layout()
    out = os.path.join(SCRIPT_DIR, "fig5_attack_heatmap.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[M1] Saved: {out}")
    return out


# ── Fig 6: Byzantine detection timeline ───────────────────────────────────────

def fig6_byzantine_timeline():
    data = load_json(REDTEAM_FILE)

    rounds      = list(range(1, 21))
    per_round   = data["c4_audit"]["per_round"]        # 20 entries
    monitor_pr  = data["distance_monitor"]["per_round"] # 20 entries

    c4_verified = [r["verified"] for r in per_round]
    scores_A    = [r["cosine"]["scores"]["A"] for r in monitor_pr]
    scores_B    = [r["cosine"]["scores"]["B"] for r in monitor_pr]
    scores_C    = [r["cosine"]["scores"]["C"] for r in monitor_pr]
    attributed  = [r["cosine"]["attribution"] for r in monitor_pr]  # True when B is top

    # attack impact
    clean_f1    = data["attack_impact"]["clean_test"]["pooled_f1"]
    attacked_f1 = data["attack_impact"]["attacked_test"]["pooled_f1"]

    # control run val F1 per round (approximation: use control's per_round val F1)
    control_pr  = data["control_run"]["per_round"]
    val_f1_ctrl = [r["pooled_val_f1"] for r in control_pr]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(
        "Fig 6 — Byzantine Red-Team: C4 Integrity + Distance Monitor (Cosine)\n"
        "Attacker = Org B (label-flip), 20 FedAvg rounds, NF-ToN-IoT-v3",
        fontsize=11, fontweight="bold",
    )

    # ── top panel: cosine distance scores per client ──────────────────────────
    ax = axes[0]
    ax.plot(rounds, scores_A, "o-", color="#2196F3", label="Org A (clean)", linewidth=1.4, ms=5)
    ax.plot(rounds, scores_B, "s-", color="#F44336", label="Org B (attacker)", linewidth=1.8, ms=6, zorder=5)
    ax.plot(rounds, scores_C, "^-", color="#4CAF50", label="Org C (clean)", linewidth=1.4, ms=5)

    # shade rounds where B is correctly attributed
    for i, (r, attr) in enumerate(zip(rounds, attributed)):
        if attr:
            ax.axvspan(r - 0.45, r + 0.45, alpha=0.12, color="#F44336")

    ax.set_ylabel("Cosine Distance Score", fontsize=9)
    ax.set_ylim(0, 1.3)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(
        f"Cosine distance monitor — attribution accuracy 40 % (chance 33 %); "
        f"alarm TPR 0 % @ FPR 0 %",
        fontsize=8.5, style="italic",
    )
    ax.grid(axis="y", alpha=0.3)

    # add C4 integrity markers
    for r, v in zip(rounds, c4_verified):
        marker = "✓" if v else "✗"
        color  = "#388E3C" if v else "#D32F2F"
        ax.text(r, 1.22, marker, ha="center", va="center", fontsize=7, color=color)
    ax.text(0.5, 1.27, "C4 ✓", ha="center", va="center", fontsize=7,
            transform=ax.get_xaxis_transform(), color="#388E3C")

    # ── bottom panel: val F1 trajectory + attack impact bar ───────────────────
    ax2 = axes[1]
    ax2.plot(rounds, val_f1_ctrl, "o-", color="#9C27B0", label="Val F1 (control run)", linewidth=1.4, ms=5)
    ax2.axhline(clean_f1,    linestyle="--", color="#2196F3", linewidth=1.2, label=f"Clean test F1 = {clean_f1:.3f}")
    ax2.axhline(attacked_f1, linestyle="--", color="#F44336", linewidth=1.2, label=f"Attacked test F1 = {attacked_f1:.3f}")
    ax2.fill_between([1, 20], attacked_f1, clean_f1, alpha=0.08, color="#F44336",
                     label=f"F1 drop = {clean_f1-attacked_f1:.3f}")
    ax2.set_xlabel("Federated Round", fontsize=9)
    ax2.set_ylabel("F1 Score", fontsize=9)
    ax2.set_ylim(0.3, 1.05)
    ax2.set_xlim(0.5, 20.5)
    ax2.set_xticks(rounds)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_title(
        "Attack impact on pooled test F1 — C4 verifies integrity (20/20) but cannot detect the attacker",
        fontsize=8.5, style="italic",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(SCRIPT_DIR, "fig6_byzantine_timeline.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[M1] Saved: {out}")
    return out


# ── main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    fig5_attack_heatmap()
    fig6_byzantine_timeline()
    print("[M1] Day 11 figures complete.")
