"""Generate Report 2 figures from frozen PSI, audit, and DLG artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3864"
TEAL = "#2A7F7F"
GREY = "#6E6E6E"
LIGHT = "#9DB2C8"
PALE = "#D9E2EC"
RED = "#A63A3A"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "axes.edgecolor": "#4D4D4D",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.grid": True,
        "grid.color": "#D9D9D9",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.8,
    }
)


def load(path: str):
    with open(ROOT / path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def save(fig, name: str):
    fig.savefig(OUT / name)
    plt.close(fig)


psi = load("summer-internship-submission/project/results/psi_results.json")

# ---------------------------------------------------------------------------
# Figure: Bloom-filter false-positive rate
# ---------------------------------------------------------------------------
m = 1 << 17
k = 5
n_values = np.arange(1, 2201)
fpr = (1.0 - np.exp(-k * n_values / m)) ** k
markers = {
    "Org C (n=903)": 903,
    "Org B (n=986)": 986,
    "Org A (n=1,262)": 1262,
}

fig, ax = plt.subplots(figsize=(5.4, 2.9))
line, = ax.semilogy(n_values, fpr, color=NAVY, linewidth=1.4, label="Theoretical FPR")
handles = []
for label, n in markers.items():
    value = (1.0 - math.exp(-k * n / m)) ** k
    handle = ax.scatter(
        [n], [value], s=30, color=TEAL, zorder=3, edgecolor="white", linewidth=0.6
    )
    handles.append((handle, f"{label}: {value:.2e}"))
ax.legend(
    [line] + [item[0] for item in handles],
    ["Theoretical FPR"] + [item[1] for item in handles],
    loc="upper left",
    frameon=False,
    fontsize=7.4,
    handletextpad=0.5,
    labelspacing=0.35,
)
ax.set_xlabel("Number of inserted items, $n$")
ax.set_ylabel("Theoretical false-positive rate")
ax.set_xlim(0, 2200)
ax.set_ylim(1e-9, 1e-3)
style_axis(ax)
save(fig, "fig_bloom_fpr.pdf")

# ---------------------------------------------------------------------------
# Figure: pairwise intersection matrix
# ---------------------------------------------------------------------------
totals = {"A": 1262, "B": 986, "C": 903}
shared = psi["intersection_sizes"]
matrix = np.array(
    [
        [totals["A"], shared["org_a_b"], shared["org_a_c"]],
        [shared["org_a_b"], totals["B"], shared["org_b_c"]],
        [shared["org_a_c"], shared["org_b_c"], totals["C"]],
    ],
    dtype=float,
)

cmap = LinearSegmentedColormap.from_list("navy_teal", ["#F4F7FA", "#9DB2C8", NAVY])
fig, ax = plt.subplots(figsize=(4.4, 3.6))
im = ax.imshow(matrix, cmap=cmap, vmin=350, vmax=1300)
ax.set_xticks(range(3))
ax.set_yticks(range(3))
ax.set_xticklabels(["Org A", "Org B", "Org C"])
ax.set_yticklabels(["Org A", "Org B", "Org C"])
for i in range(3):
    for j in range(3):
        value = int(matrix[i, j])
        ax.text(
            j,
            i,
            f"{value:,}",
            ha="center",
            va="center",
            fontsize=8.2,
            color="white" if value > 750 else "#1A1A1A",
        )
ax.set_title("Diagonal: set size; off-diagonal: intersection", fontsize=8.2, pad=6)
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
cbar.ax.tick_params(labelsize=7.5)
cbar.set_label("IP indicators", fontsize=7.5)
save(fig, "fig_psi_matrix.pdf")

# ---------------------------------------------------------------------------
# Figure: direct F1 effect of PSI corroboration
# ---------------------------------------------------------------------------
per_org = psi["f1_per_org"]
labels = [
    f"Overall\n({psi['f1_without_psi']:.4f} to {psi['f1_with_psi']:.4f})",
    f"Org A\n({per_org['org_a']['f1_without_psi']:.4f} to {per_org['org_a']['f1_with_psi']:.4f})",
    f"Org B\n({per_org['org_b']['f1_without_psi']:.4f} to {per_org['org_b']['f1_with_psi']:.4f})",
    f"Org C\n({per_org['org_c']['f1_without_psi']:.4f} to {per_org['org_c']['f1_with_psi']:.4f})",
]
deltas = [
    psi["psi_uplift"],
    per_org["org_a"]["f1_uplift"],
    per_org["org_b"]["f1_uplift"],
    per_org["org_c"]["f1_uplift"],
]
colors = [TEAL if value > 0 else (RED if value < 0 else GREY) for value in deltas]

fig, ax = plt.subplots(figsize=(5.6, 2.8))
x = np.arange(len(deltas))
bars = ax.bar(x, deltas, width=0.52, color=colors, edgecolor="white", linewidth=0.6)
ax.axhline(0, color="#444444", linewidth=0.8)
for bar, value in zip(bars, deltas):
    offset = 0.00025 if value >= 0 else -0.00025
    shown = 0.0 if abs(value) < 5e-5 else value
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        (shown if shown != 0.0 else 0.0) + offset,
        f"{shown:+.4f}",
        ha="center",
        va="bottom" if value >= 0 else "top",
        fontsize=7.4,
        color="#1A1A1A",
    )
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.6)
ax.set_ylim(-0.0045, 0.0058)
ax.set_ylabel("Change in attack-positive F1")
style_axis(ax)
save(fig, "fig_psi_delta.pdf")

# ---------------------------------------------------------------------------
# Figure: DLG raw versus Gaussian-noise simulation
# ---------------------------------------------------------------------------
raw = psi["dlg_attack"]["raw"]
noise = psi["dlg_attack"]["secagg"]

fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.8))
fig.subplots_adjust(left=0.10, right=0.98, bottom=0.22, top=0.86, wspace=0.38)
panels = [
    (
        "Reconstruction success",
        [raw["reconstruction_success_rate_pct"], noise["reconstruction_success_rate_pct"]],
        "% of trials",
        (0, 112),
        False,
    ),
    (
        "Gradient cosine similarity",
        [1.0, noise["mean_cosine_sim"]],
        "Cosine similarity",
        (-0.12, 1.12),
        True,
    ),
]
for ax, (title, values, ylabel, ylim, zero_line) in zip(axes, panels):
    bars = ax.bar(
        [0, 1],
        values,
        width=0.55,
        color=[LIGHT, TEAL],
        edgecolor="#3A3A3A",
        linewidth=0.6,
    )
    if zero_line:
        ax.axhline(0, color="#444444", linewidth=0.8)
    for bar, value in zip(bars, values):
        text = f"{value:.1f}%" if title.startswith("Reconstruction") else f"{value:+.3f}"
        va = "bottom" if value >= 0 else "top"
        offset = 2.5 if value >= 0 else -2.5
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            text,
            ha="center",
            va=va,
            fontsize=7.6,
            color="#1A1A1A",
            clip_on=True,
        )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Raw\ngradients", "Gaussian-noise\nsimulation"], fontsize=7.6)
    ax.set_title(title, pad=6)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    style_axis(ax)

save(fig, "fig_dlg_comparison.pdf")

print("Report 2 figures written to", OUT)
