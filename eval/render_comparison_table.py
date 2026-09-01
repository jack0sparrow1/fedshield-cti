"""
eval/render_comparison_table.py -- render the controlled-comparison tables (COMPARISON.md 3.2)
straight from results/competitor_baselines.json + results/significance_tests.json.

The tables are generated rather than hand-written so the numbers in the paper-facing document
cannot drift from the JSON that produced them. Re-run after any new competitor seed lands and
paste the output into competitive-analysis/COMPARISON.md 3.2 (or read the written file).

Two tables, because two pooling conventions exist and mixing them would be a false comparison:

  * Table A -- federated methods. Every arm yields ONE global model scored on the union of the
    three org test sets. Directly comparable, no caveats.
  * Table B -- classical per-site references. A per-org model has no single global score, so
    both conventions are shown: own-org routing (each model scores only its own traffic, which
    hands it a specialist-selection oracle) and mean-local (each model scored on the full union,
    averaged -- the convention that matches Table A and the ablation's no_federation arm).

Usage:
  python eval/render_comparison_table.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LABEL = {
    "fedshield": "**FedShield-CTI (ours)**",
    "fedgatsage": "FedGATSage&dagger;",
    "fedgat_id": "FedGAT-ID&dagger;",
    "fedgnnldp": "FedGNNLDP&dagger; (eps=1)",
    "graphfedai": "GraphFedAI&dagger;",
    "fedavg_mlp": "FedAvg + MLP",
    "rf": "RandomForest (per org)",
    "gbdt": "Gradient boosting (per org)",
}
SOURCE = {
    "fedshield": "this work",
    "fedgatsage": "Sci. Rep. 15:41264 (2025)",
    "fedgat_id": "QPAIN 2025",
    "fedgnnldp": "Comput. & Secur. 161:104757 (2026)",
    "graphfedai": "Sci. Rep. 15:28050 (2025)",
    "fedavg_mlp": "standard FL-IDS reference",
    "rf": "classical IDS reference",
    "gbdt": "classical IDS reference",
}
FEDERATED = ["fedshield", "fedgatsage", "fedgat_id", "graphfedai", "fedgnnldp", "fedavg_mlp"]
CLASSICAL = ["gbdt", "rf"]


def fmt(rec, key, dp=4):
    v = rec.get(key)
    if not v or v.get("mean") is None:
        return "n/a"
    return f"{v['mean']:.{dp}f} +/- {v['std']:.{dp}f}"


def pcell(t):
    if not t:
        return "n/a"
    return f"{t['p_paired_t']:.3f}" + ("\\*" if t["p_paired_t"] < 0.05 else "")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--competitors", type=Path,
                   default=REPO_ROOT / "results" / "competitor_baselines.json")
    p.add_argument("--significance", type=Path,
                   default=REPO_ROOT / "results" / "significance_tests.json")
    p.add_argument("--out", type=Path,
                   default=REPO_ROOT / "competitive-analysis" / "reimplementation_table.md")
    args = p.parse_args()

    d = json.loads(args.competitors.read_text(encoding="utf-8"))
    summary = d["summary"]
    hp = d["hyperparams"]

    pmap, pmatched = {}, {}
    if args.significance.exists():
        for t in json.loads(args.significance.read_text(encoding="utf-8"))["tests"]:
            c = t["comparison"]
            if not c.startswith("competitor: fedshield vs "):
                continue
            m = c[len("competitor: fedshield vs "):]
            if m.endswith("(matched pooling, mean-local)"):
                pmatched[m.split(" (")[0]] = t
            else:
                pmap[(m, t["metric"])] = t

    lines = []
    lines.append(f"Rounds {hp['rounds']} x {hp['local_epochs']} local epochs, "
                 f"seeds {d['seeds']}, identical graphs / masks / metric code for every arm. "
                 f"Delta and p are ours minus theirs (positive = FedShield-CTI ahead), paired "
                 f"over shared seeds. All values mean +/- std.\n")

    # ---- Table A: federated -------------------------------------------------
    fed = [m for m in FEDERATED if m in summary]
    lines.append("**A. Federated methods** -- one global model per arm, scored on the union of "
                 "all three org test sets. Directly comparable.\n")
    lines.append("| Method | Source design | Pooled F1 | Macro F1 | Pooled bal. acc | Recall | "
                 "FAR | Org A (hard) | D pooled | p |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for m in fed:
        r = summary[m]
        t = pmap.get((m, "pooled_f1"))
        delta, pv = ("--", "--") if m == "fedshield" else (
            f"{t['mean_difference']:+.4f}" if t else
            f"{-r.get('delta_pooled_f1_vs_fedshield', 0):+.4f}", pcell(t))
        o = r["per_org_f1"]["A"]
        lines.append(
            f"| {LABEL.get(m, m)} | {SOURCE.get(m, '')} | {fmt(r, 'pooled_f1')} | "
            f"{fmt(r, 'macro_f1')} | {fmt(r, 'pooled_balanced_accuracy')} | "
            f"{fmt(r, 'pooled_recall')} | {fmt(r, 'pooled_false_alarm_rate')} | "
            f"{o['mean']:.3f} +/- {o['std']:.3f} | {delta} | {pv} |")

    # ---- Table B: classical per-site ---------------------------------------
    cls = [m for m in CLASSICAL if m in summary]
    if cls:
        lines.append("\n**B. Classical per-site references** -- no federation, one model per org. "
                     "Two pooling conventions; only the matched column is comparable to Table A.\n")
        lines.append("| Method | Pooled F1, own-org routed | Pooled F1, matched (mean-local) | "
                     "Macro F1 | Org A (hard) | D pooled, matched | p |")
        lines.append("|---|---|---|---|---|---|---|")
        for m in cls:
            r = summary[m]
            t = pmatched.get(m)
            delta = f"{t['mean_difference']:+.4f}" if t else "n/a"
            o = r["per_org_f1"]["A"]
            lines.append(
                f"| {LABEL.get(m, m)} | {fmt(r, 'pooled_f1')} | {fmt(r, 'pooled_f1_crossorg')} | "
                f"{fmt(r, 'macro_f1')} | {o['mean']:.3f} +/- {o['std']:.3f} | {delta} | "
                f"{pcell(t)} |")
        lines.append(
            "\nOwn-org routing gives each classical model a specialist-selection oracle that no "
            "federated arm receives: every test flow is scored by the model trained on its own "
            "org's traffic. Under the matched convention -- the same mean-local pooling "
            "`eval/ablation_study.py` uses for its `no_federation` arm -- the two references lose "
            + " and ".join(f"{abs(pmatched[m]['mean_difference']):.3f}" for m in cls if m in pmatched)
            + " pooled F1 respectively. That collapse is the cross-org generalisation a "
              "per-site IDS cannot do and is the quantity federation buys.")

    present = fed + cls
    lines.append(f"\n&dagger; re-implementation of the published design under our harness, not the "
                 f"authors' code. Seeds per arm: "
                 + ", ".join(f"{m}={summary[m]['n_seeds']}" for m in present) + ".")
    missing = [m for m in FEDERATED + CLASSICAL if m not in summary]
    if missing:
        lines.append(f"\nNot run in this sweep: {', '.join(LABEL.get(m, m) for m in missing)}.")

    lines.append("\n**Per-arm deviations from the published design** (also in the JSON):\n")
    for m in present:
        devs = summary[m].get("deviations") or []
        if devs:
            lines.append(f"- **{LABEL.get(m, m)}**")
            for dv in devs:
                lines.append(f"  - {dv}")

    text = "\n".join(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[wrote {args.out}]")


if __name__ == "__main__":
    main()
