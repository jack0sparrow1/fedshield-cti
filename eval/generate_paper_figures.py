"""
eval/generate_paper_figures.py -- figures for the ablation and competitor tables.

Produces print-oriented PNGs (papers are printed, so these commit to a single light
look rather than carrying a dark variant; there is no hover layer for the same reason).

Figures
-------
  fig_ablation_contribution.png  Diverging horizontal bars: each component's CONTRIBUTION
                                 (full - arm), so a bar to the right means "removing this
                                 hurt, i.e. the component earns its place". Polarity is the
                                 data's job here, hence a diverging encoding with a neutral
                                 zero line rather than a plain magnitude bar.
  fig_competitor_pooled_f1.png   Horizontal bars: pooled test F1 per method with the
                                 across-seed std as error bars. One measure across
                                 identities -> a single-series bar chart with ours
                                 highlighted; no categorical cycling.

Design parameters (validated with the dataviz skill's validator, light surface #fcfcfb):
  diverging poles blue #2a78d6 / red #e34948 -- adjacent CVD dE 21.6 (protan),
  normal-vision dE 32.3, both well above the 8 / 15 floors; all six checks PASS.

Usage:
  python eval/generate_paper_figures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# --- design tokens ---------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8880"
POS = "#2a78d6"     # diverging pole: component contributes
NEG = "#e34948"     # diverging pole: component costs F1
NEUTRAL = "#f0efec"  # diverging midpoint / recessive fill
OURS = "#2a78d6"
OTHERS = "#b9b7ae"

PRETTY = {
    "no_federation": "Federation",
    "no_class_weighting": "Class weighting",
    "no_heterogeneity": "Node/edge typing",
    "no_graph": "Message passing",
    "no_depth": "2nd layer",
    "no_fedprox": "FedProx $\\mu$",
    "no_edge_typing": "Per-relation weights",
    "no_attention": "Attention (R-GAT)",
}
METHOD_PRETTY = {
    "fedshield": "FedShield-CTI (ours)",
    "fedgatsage": "FedGATSage*",
    "fedgat_id": "FedGAT-ID*",
    "fedgnnldp": "FedGNNLDP* ($\\epsilon$=1)",
    "graphfedai": "GraphFedAI*",
    "fedavg_mlp": "FedAvg + MLP",
    "rf": "RandomForest (per org)",
    "gbdt": "Grad. boosting (per org)",
}


def _style(ax, fig):
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_MUTED)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=3, width=0.8)
    ax.xaxis.grid(True, color=NEUTRAL, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def fig_ablation(abl_path: Path, sig_path: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads(abl_path.read_text(encoding="utf-8"))["summary"]
    sig = json.loads(sig_path.read_text(encoding="utf-8"))["tests"]
    pmap = {}
    for t in sig:
        if t["comparison"].startswith("ablation: "):
            arm = t["comparison"][len("ablation: "):].replace(" vs full", "")
            pmap[(arm, t["metric"])] = t["p_paired_t"]

    arms = [a for a in summary if a != "full"]
    # contribution = full - arm  (positive => the component was helping)
    pooled = {a: -summary[a]["delta_pooled_f1_vs_full"] for a in arms}
    macro = {a: -summary[a]["delta_macro_f1_vs_full"] for a in arms}
    order = sorted(arms, key=lambda a: pooled[a])

    y = np.arange(len(order))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
    _style(ax, fig)

    for i, a in enumerate(order):
        for val, off, alpha, label in ((pooled[a], h / 2, 1.0, "Pooled F1"),
                                       (macro[a], -h / 2, 0.55, "Macro F1")):
            ax.barh(y[i] + off, val, height=h, zorder=3, linewidth=0,
                    color=(POS if val >= 0 else NEG), alpha=alpha)

    # zero reference: the "removing this changed nothing" line
    ax.axvline(0, color=INK_2, linewidth=1.0, zorder=4)

    for i, a in enumerate(order):
        for val, off, metric in ((pooled[a], h / 2, "pooled_f1"), (macro[a], -h / 2, "macro_f1")):
            p = pmap.get((a, metric))
            star = " *" if (p is not None and p < 0.05) else ""
            ha = "left" if val >= 0 else "right"
            pad = 0.004 if val >= 0 else -0.004
            ax.text(val + pad, y[i] + off, f"{val:+.3f}{star}", va="center", ha=ha,
                    fontsize=8, color=INK_2, zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels([PRETTY.get(a, a) for a in order], fontsize=9.5, color=INK)
    ax.set_xlabel("Contribution to F1  (reference $-$ ablated;  positive = component earns its place)",
                  fontsize=9.5, color=INK_2, labelpad=10)
    ax.set_title("Leave-one-out component ablation, FedShield-CTI on NF-ToN-IoT-v3",
                 fontsize=12, color=INK, pad=26, loc="left", fontweight="bold")
    ax.set_xlim(min(-0.13, min(macro.values()) - 0.05), max(0.23, max(pooled.values()) + 0.06))

    # Two encodings, kept separate so the legend does not conflate them:
    # opacity distinguishes the METRIC, hue distinguishes the SIGN.
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=INK_2, label="Pooled F1 (upper bar)"),
                       Patch(facecolor=INK_2, alpha=0.55, label="Macro F1 (lower bar)")],
              loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK_2)
    ax.text(0.0, 1.012,
            "blue = component contributes    red = removing it improved F1"
            "        * paired t-test p < 0.05 (n = 3 seeds; low power -- see ABLATION.md)",
            transform=ax.transAxes, fontsize=8.5, color=INK_MUTED)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def fig_competitors(comp_path: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import matplotlib.patches as mpatches

    d = json.loads(comp_path.read_text(encoding="utf-8"))
    summary = d["summary"]

    # Every bar is the MATCHED score: one model asked to cover all three orgs. For the
    # non-federated references that is mean-local pooling, not their own-org-routed score --
    # plotting the routed score beside a global model would credit them a specialist-selection
    # oracle. The routed score is still shown, as an open marker, so nothing is hidden.
    rows = []
    for m, r in summary.items():
        cross = r.get("pooled_f1_crossorg")
        matched = cross if cross and cross.get("mean") is not None else r["pooled_f1"]
        rows.append((m, matched["mean"], matched["std"],
                     r["pooled_f1"]["mean"] if cross else None))
    rows.sort(key=lambda t: t[1])
    n_seeds = max(r["n_seeds"] for r in summary.values())

    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(rows) + 2.6), dpi=200)
    _style(ax, fig)

    for i, (m, v, s, routed) in enumerate(rows):
        ax.barh(y[i], v, height=0.6, zorder=3, linewidth=0,
                color=OURS if m == "fedshield" else OTHERS,
                hatch="///" if routed is not None else None,
                edgecolor=SURFACE if routed is not None else "none")
    ax.errorbar([v for _, v, _, _ in rows], y, xerr=[s for _, _, s, _ in rows], fmt="none",
                ecolor=INK_2, elinewidth=1.0, capsize=3, zorder=4)

    for i, (m, v, s, routed) in enumerate(rows):
        # A surface-coloured box behind each value keeps the connector from running through it.
        ax.text(v + s + 0.008, y[i], f"{v:.3f}", va="center", ha="left",
                fontsize=8.5, color=INK_2, zorder=7,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
        if routed is not None:
            ax.plot([v + s, routed], [y[i], y[i]], color=INK_MUTED, linewidth=0.8,
                    linestyle=(0, (2, 2)), zorder=2)
            ax.plot([routed], [y[i]], marker="o", markersize=6, markerfacecolor=SURFACE,
                    markeredgecolor=INK_2, markeredgewidth=1.2, zorder=6)
            ax.text(routed + 0.012, y[i], f"{routed:.3f}", va="center", ha="left",
                    fontsize=8.5, color=INK_MUTED, zorder=7)

    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_PRETTY.get(m, m) for m, _, _, _ in rows],
                       fontsize=9.5, color=INK)
    ax.set_xlabel(f"Pooled test F1, one model over all three orgs "
                  f"(mean $\\pm$ std over {n_seeds} seeds)", fontsize=9.5,
                  color=INK_2, labelpad=8)
    ax.set_title("Competitor methods re-implemented under an identical harness (NF-ToN-IoT-v3)",
                 fontsize=12, color=INK, pad=52, loc="left", fontweight="bold")
    ax.set_xlim(0, max(max(v + s, routed or 0) for _, v, s, routed in rows) * 1.20)

    ax.legend(handles=[
        mpatches.Patch(facecolor=OURS, edgecolor="none", label="FedShield-CTI (ours)"),
        mpatches.Patch(facecolor=OTHERS, edgecolor="none", label="Federated baselines"),
        mpatches.Patch(facecolor=OTHERS, edgecolor=SURFACE, hatch="///",
                       label="Classical per-site (no federation)"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, frameon=False,
        fontsize=8.5, labelcolor=INK_2, handlelength=1.6, columnspacing=1.4,
        borderaxespad=0.0)

    ax.text(0.0, 1.055, "Open marker = the same per-site model scored only on its OWN org's test "
                        "set, an oracle no federated arm gets",
            transform=ax.transAxes, fontsize=8, color=INK_MUTED)
    ax.text(0.0, -0.13 - 0.02 * len(rows) / 4,
            "* re-implementation of the published design, not the authors' code -- see "
            "COMPARISON.md 3.2 for per-arm deviations",
            transform=ax.transAxes, fontsize=8, color=INK_MUTED)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate ablation / competitor figures")
    p.add_argument("--ablation", type=Path, default=REPO_ROOT / "results" / "ablation_study.json")
    p.add_argument("--significance", type=Path,
                   default=REPO_ROOT / "results" / "significance_tests.json")
    p.add_argument("--competitors", type=Path,
                   default=REPO_ROOT / "results" / "competitor_baselines.json")
    p.add_argument("--outdir", type=Path, default=REPO_ROOT / "results" / "figures")
    args = p.parse_args()

    if args.ablation.exists() and args.significance.exists():
        fig_ablation(args.ablation, args.significance,
                     args.outdir / "fig_ablation_contribution.png")
    else:
        print("  [skip] ablation figure: inputs missing")

    if args.competitors.exists():
        fig_competitors(args.competitors, args.outdir / "fig_competitor_pooled_f1.png")
    else:
        print("  [skip] competitor figure: results not written yet")


if __name__ == "__main__":
    main()
