"""Generate Report 1 figures from the frozen campaign JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3864"
TEAL = "#2A7F7F"
GREY = "#6E6E6E"
LIGHT = "#9DB2C8"
PALE = "#D9E2EC"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.edgecolor": "#4D4D4D",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.grid": True,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.8,
    }
)


def load(name: str):
    with open(ROOT / name, "r", encoding="utf-8") as handle:
        return json.load(handle)


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def save(fig, name: str):
    fig.savefig(OUT / name)
    plt.close(fig)


comparison = load("results/paper/comparison.json")
mlp = load("results/competitive/mlp_vs_heterogatv2.json")

# ---------------------------------------------------------------------------
# Figure: primary and secondary metric comparison
# ---------------------------------------------------------------------------
primary = comparison["primary_metric"]
secondary = comparison["secondary_metrics"]

labels = ["Org-mean F1", "Pooled F1", "Class-macro F1"]
local = [
    primary["local_only"]["mean"],
    secondary["pooled_f1"]["local_only"]["mean"],
    secondary["class_macro_f1"]["local_only"]["mean"],
]
local_sd = [
    primary["local_only"]["sd"],
    secondary["pooled_f1"]["local_only"]["sd"],
    secondary["class_macro_f1"]["local_only"]["sd"],
]
fed = [
    primary["fedavg"]["mean"],
    secondary["pooled_f1"]["fedavg"]["mean"],
    secondary["class_macro_f1"]["fedavg"]["mean"],
]
fed_sd = [
    primary["fedavg"]["sd"],
    secondary["pooled_f1"]["fedavg"]["sd"],
    secondary["class_macro_f1"]["fedavg"]["sd"],
]

fig, ax = plt.subplots(figsize=(5.6, 2.9))
x = np.arange(len(labels))
w = 0.34
b1 = ax.bar(
    x - w / 2,
    local,
    w,
    yerr=local_sd,
    capsize=3,
    color=LIGHT,
    edgecolor="#52657A",
    linewidth=0.7,
    label="Local-only",
    error_kw={"elinewidth": 0.8, "ecolor": "#3A3A3A"},
)
b2 = ax.bar(
    x + w / 2,
    fed,
    w,
    yerr=fed_sd,
    capsize=3,
    color=NAVY,
    edgecolor=NAVY,
    linewidth=0.7,
    label="FedAvg",
    error_kw={"elinewidth": 0.8, "ecolor": "#3A3A3A"},
)
for bars, values, color in ((b1, local, "#1A1A1A"), (b2, fed, "white")):
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 0.010,
            f"{value:.3f}",
            ha="center",
            va="top",
            fontsize=7.4,
            color=color,
        )
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0.60, 0.99)
ax.set_ylabel("F1 score")
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    frameon=False,
    ncol=2,
    handlelength=1.4,
    columnspacing=1.6,
)
style_axis(ax)
save(fig, "fig_primary_metrics.pdf")

# ---------------------------------------------------------------------------
# Figure: paired differences by seed
# ---------------------------------------------------------------------------
diff = primary["paired_difference"]
seeds = [42, 43, 44, 45, 46]
values = diff["values"]

fig, ax = plt.subplots(figsize=(5.4, 2.8))
ax.axhline(0, color="#555555", linewidth=0.8)
ax.vlines(seeds, 0, values, color=TEAL, linewidth=1.6)
ax.scatter(seeds, values, s=34, color=TEAL, zorder=3, edgecolor="white", linewidth=0.6)
ax.axhline(
    diff["mean"],
    color=NAVY,
    linewidth=0.9,
    linestyle=(0, (4, 3)),
    label=f"Mean paired difference = {diff['mean']:.4f}",
)
for seed, value in zip(seeds, values):
    ax.annotate(
        f"{value:+.4f}",
        xy=(seed, value),
        xytext=(0, 9 if value > diff["mean"] else -14),
        textcoords="offset points",
        ha="center",
        fontsize=7.6,
        color="#222222",
    )
ax.set_xticks(seeds)
ax.set_xlabel("Random seed")
ax.set_ylabel("FedAvg minus local-only\n(organization-mean F1)")
ax.set_ylim(-0.01, 0.225)
ax.legend(loc="upper left", frameon=False)
style_axis(ax)
save(fig, "fig_per_seed_diff.pdf")

# ---------------------------------------------------------------------------
# Figure: per-organization F1
# ---------------------------------------------------------------------------
orgs = ["A", "B", "C"]
org_local = [comparison["per_organization"][o]["f1"]["local_only"]["mean"] for o in orgs]
org_local_sd = [comparison["per_organization"][o]["f1"]["local_only"]["sd"] for o in orgs]
org_fed = [comparison["per_organization"][o]["f1"]["fedavg"]["mean"] for o in orgs]
org_fed_sd = [comparison["per_organization"][o]["f1"]["fedavg"]["sd"] for o in orgs]

fig, ax = plt.subplots(figsize=(5.2, 2.9))
x = np.arange(len(orgs))
b1 = ax.bar(
    x - w / 2,
    org_local,
    w,
    yerr=org_local_sd,
    capsize=3,
    color=LIGHT,
    edgecolor="#52657A",
    linewidth=0.7,
    label="Local-only",
    error_kw={"elinewidth": 0.8, "ecolor": "#3A3A3A"},
)
b2 = ax.bar(
    x + w / 2,
    org_fed,
    w,
    yerr=org_fed_sd,
    capsize=3,
    color=NAVY,
    edgecolor=NAVY,
    linewidth=0.7,
    label="FedAvg",
    error_kw={"elinewidth": 0.8, "ecolor": "#3A3A3A"},
)
for bars, values, color in ((b1, org_local, "#1A1A1A"), (b2, org_fed, "white")):
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 0.018,
            f"{value:.3f}",
            ha="center",
            va="top",
            fontsize=7.4,
            color=color,
        )
ax.set_xticks(x)
ax.set_xticklabels([f"Org {o}" for o in orgs])
ax.set_ylim(0.0, 1.17)
ax.set_ylabel("Attack-positive F1")
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    frameon=False,
    ncol=2,
    handlelength=1.4,
    columnspacing=1.6,
)
style_axis(ax)
save(fig, "fig_per_org_f1.pdf")

# ---------------------------------------------------------------------------
# Figure: MLP control
# ---------------------------------------------------------------------------
mlp_comp = mlp["comparisons"]
groups = ["organization_mean_f1", "pooled_f1", "class_macro_f1"]
group_labels = ["Org-mean F1", "Pooled F1", "Class-macro F1"]
mlp_means = [mlp_comp[g]["mlp"]["mean"] for g in groups]
mlp_sds = [mlp_comp[g]["mlp"]["sd"] for g in groups]
gat_means = [mlp_comp[g]["hetero_gatv2"]["mean"] for g in groups]
gat_sds = [mlp_comp[g]["hetero_gatv2"]["sd"] for g in groups]

fig, ax = plt.subplots(figsize=(5.4, 2.9))
x = np.arange(len(groups))
b1 = ax.bar(
    x - w / 2,
    mlp_means,
    w,
    yerr=mlp_sds,
    capsize=3,
    color=PALE,
    edgecolor="#6D7F91",
    linewidth=0.7,
    label="MLP control (15,522 parameters)",
    error_kw={"elinewidth": 0.8, "ecolor": "#3A3A3A"},
)
b2 = ax.bar(
    x + w / 2,
    gat_means,
    w,
    yerr=gat_sds,
    capsize=3,
    color=TEAL,
    edgecolor=TEAL,
    linewidth=0.7,
    label="Hetero-GATv2 (256,130 parameters)",
    error_kw={"elinewidth": 0.8, "ecolor": "#3A3A3A"},
)
for bars, values, color in ((b1, mlp_means, "#1A1A1A"), (b2, gat_means, "white")):
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 0.003,
            f"{value:.4f}",
            ha="center",
            va="top",
            fontsize=6.9,
            color=color,
        )
ax.set_xticks(x)
ax.set_xticklabels(group_labels)
ax.set_ylim(0.74, 0.925)
ax.set_ylabel("F1 score")
ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    frameon=False,
    ncol=2,
    handlelength=1.4,
    columnspacing=1.4,
)
style_axis(ax)
save(fig, "fig_mlp_control.pdf")

# ---------------------------------------------------------------------------
# Figure: attack-positive test-flow share
# ---------------------------------------------------------------------------
share = comparison["metric_decomposition"]["org_attack_share"]
counts = comparison["metric_decomposition"]["test_attack_flows_by_org"]

fig, ax = plt.subplots(figsize=(5.6, 1.45))
left = 0.0
colors = [LIGHT, "#5E86A8", NAVY]
for org, color in zip(orgs, colors):
    width = share[org] * 100
    ax.barh([0], [width], left=left, height=0.42, color=color, edgecolor="white", linewidth=0.8)
    ax.text(
        left + width / 2,
        0,
        f"{org}\n{counts[org]:,}\n({width:.1f}%)",
        ha="center",
        va="center",
        fontsize=7.4,
        color="white" if org == "C" else "#1A1A1A",
        linespacing=1.15,
    )
    left += width
ax.set_xlim(0, 100)
ax.set_ylim(-0.45, 0.45)
ax.set_yticks([])
ax.set_xlabel("Share of the 64,515 attack-positive test flows (%)")
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.annotate(
    "Organizations B and C: 85.5%",
    xy=(100, 0.30),
    xytext=(100, 0.43),
    ha="right",
    va="bottom",
    fontsize=7.4,
    color=GREY,
)
save(fig, "fig_attack_share.pdf")

print("Report 1 figures written to", OUT)
