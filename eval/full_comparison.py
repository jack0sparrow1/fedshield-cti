"""
Main comparison table (Table 1) for FedShield-CTI (Day 10 M4 deliverable).

Assembles the federated-learning comparison ladder from the already-computed
result JSONs -- no training here, pure aggregation:

  Local-only  <  FedAvg  <  FedProx (FedShield-CTI)  <  Centralized

Two blocks, kept separate on purpose because they use different eval protocols:

  (A) Same-harness ladder (directly comparable): Local-only, in-process FedAvg,
      and Centralized are all measured by the SAME evaluate()/masks
      (baseline_eval + federated_eval + centralized_eval), so their pooled and
      per-org F1 are apples-to-apples. This block carries the headline gaps
      (federation uplift, and the price of privacy = Centralized - FedAvg).

  (B) Production FedProx / FedShield-CTI: the LIVE Flower + FedProx + SecAgg +
      on-chain run (global F1 from integration_smoke_report; per-org from the
      dataset-optimal mu-sweep). This is the deployed system's number; its
      global-F1 metric is computed by the live server and is NOT numerically
      comparable to block (A)'s pooled-union F1 -- reported alongside, labelled.

Sources (v3 shown; v2 uses the *_v2.json siblings):
  eval/m1_cyber/baseline_results.json      (Local-only)
  eval/m1_cyber/federated_results.json     (in-proc FedAvg + local pooled)
  eval/m1_cyber/centralized_results.json   (Centralized upper bound)
  results/integration_smoke_report.json    (production FedProx global F1)
  eval/m4_server/mu_Regularization_Sweep_Results[/_v2]  (production per-org)
  eval/m4_server/communication_overhead.json

Run:
  python eval/full_comparison.py                       # v3
  python eval/full_comparison.py --dataset NF-ToN-IoT-v2
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# dataset-optimal FedProx mu (post-shuffle-fix): v3 -> 0.1, v2 -> 1.0
OPTIMAL_MU = {"NF-ToN-IoT-v3": "0.1", "NF-ToN-IoT-v2": "1.0"}
ORGS = ("A", "B", "C")


def _load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _f1(block, org=None):
    if block is None:
        return None
    if org is None:
        return block.get("f1")
    return block.get(org, {}).get("f1")


def _mu_sweep_final(dataset: str, suffix: str):
    """Final-round per-org + global F1 from the dataset-optimal mu-sweep log."""
    d = "mu_Regularization_Sweep_Results" + ("_v2" if suffix else "")
    mu = OPTIMAL_MU[dataset]
    hits = glob.glob(str(REPO_ROOT / "eval" / "m4_server" / d / f"*mu_{mu}*.json"))
    if not hits:
        return None
    rounds = json.loads(Path(hits[0]).read_text(encoding="utf-8"))
    if not isinstance(rounds, list) or not rounds:
        return None
    last = rounds[-1]
    return {
        "mu": mu,
        "global_f1": last.get("global_f1"),
        "per_org": {o: last.get(f"org_{o}_f1") for o in ORGS},
    }


def build(dataset: str) -> dict:
    suffix = "_v2" if dataset.endswith("v2") else ""
    baseline = _load(REPO_ROOT / "eval" / "m1_cyber" / f"baseline_results{suffix}.json")
    fed = _load(REPO_ROOT / "eval" / "m1_cyber" / f"federated_results{suffix}.json")
    cent = _load(REPO_ROOT / "eval" / "m1_cyber" / f"centralized_results{suffix}.json")
    integ = _load(REPO_ROOT / "results" / f"integration_smoke_report{suffix}.json")
    comm = _load(REPO_ROOT / "eval" / "m4_server" / f"communication_overhead{suffix}.json")
    mu = _mu_sweep_final(dataset, suffix)

    fed_block = (fed or {}).get("federated", {})
    local_block = (fed or {}).get("local_only", {})

    # (A) same-harness ladder ------------------------------------------------
    local_pooled = (local_block.get("pooled_test_mean") or {})
    local_pooled_best = (local_block.get("pooled_test_best") or {})
    fedavg_pooled = fed_block.get("pooled_test") or {}
    cent_pooled = (cent or {}).get("pooled") or {}

    ladder = {
        "note": "Same in-process harness (evaluate()/masks) -> pooled F1 is apples-to-apples.",
        "pooled_f1": {
            "local_only_mean": local_pooled.get("f1"),
            "local_only_best_specialist": local_pooled_best.get("f1"),
            "fedavg": fedavg_pooled.get("f1"),
            "centralized": cent_pooled.get("f1"),
        },
        "per_org_f1": {
            "local_only": {o: _f1((baseline or {}).get("orgs"), o) for o in ORGS},
            "fedavg": {o: _f1(fed_block.get("per_org_test"), o) for o in ORGS},
            "centralized": {o: _f1((cent or {}).get("orgs"), o) for o in ORGS},
        },
        "macro_f1": {
            "local_only": (baseline or {}).get("macro_avg", {}).get("f1"),
            "centralized": (cent or {}).get("macro_avg", {}).get("f1"),
        },
    }

    # gaps
    def gap(a, b):
        return round(a - b, 4) if (a is not None and b is not None) else None

    fa = fedavg_pooled.get("f1")
    lm = local_pooled.get("f1")
    cp = cent_pooled.get("f1")
    ladder["gaps"] = {
        "federation_uplift_fedavg_minus_localmean": gap(fa, lm),
        "headroom_centralized_minus_fedavg": gap(cp, fa),
        "centralized_minus_localmean": gap(cp, lm),
    }

    # (B) production deployment ----------------------------------------------
    production = {
        "note": "Live Flower + FedProx + SecAgg+ + on-chain. Global-F1 is the server "
                "metric; NOT numerically comparable to block-A pooled-union F1.",
        "global_f1": (integ or {}).get("federated", {}).get("final_global_f1"),
        "optimal_mu": (mu or {}).get("mu"),
        "mu_sweep_final_global_f1": (mu or {}).get("global_f1"),
        "per_org_f1": (mu or {}).get("per_org"),
        "audit_backend": (integ or {}).get("audit", {}).get("backend"),
        "onchain_rounds_verified": (integ or {}).get("audit", {}).get("onchain", {}).get("num_rounds_onchain"),
    }

    return {
        "table": "Table 1 - Main comparison (federated learning ladder)",
        "dataset": dataset,
        "block_A_same_harness_ladder": ladder,
        "block_B_production_fedshield": production,
        "communication_overhead": {
            "fedshield_overhead_vs_fedavg_pct": (comm or {}).get("overhead_vs_fedavg_pct"),
            "fedavg_mb_per_round": round((comm or {}).get("fedavg_per_round_bytes", 0) / 1048576, 3) if comm else None,
        },
        "source_files": {
            "local": f"eval/m1_cyber/baseline_results{suffix}.json",
            "fedavg": f"eval/m1_cyber/federated_results{suffix}.json",
            "centralized": f"eval/m1_cyber/centralized_results{suffix}.json",
            "production": f"results/integration_smoke_report{suffix}.json",
            "comm": f"eval/m4_server/communication_overhead{suffix}.json",
        },
    }


def render_md(r: dict) -> str:
    ds = r["dataset"]
    A = r["block_A_same_harness_ladder"]
    B = r["block_B_production_fedshield"]
    po = A["per_org_f1"]
    pf = A["pooled_f1"]
    g = A["gaps"]

    def cell(x):
        return f"{x:.4f}" if isinstance(x, float) else ("-" if x is None else str(x))

    lines = [
        f"# Table 1 - Main Comparison ({ds})",
        "",
        "## Block A - Same-harness ladder (directly comparable; in-process eval())",
        "",
        "Binary detection F1. Pooled = one model over the union of all 3 orgs' test sets.",
        "",
        "| Setting | Org A | Org B | Org C | Macro | Pooled |",
        "|---|---|---|---|---|---|",
        f"| Local-only (lower bound) | {cell(po['local_only']['A'])} | {cell(po['local_only']['B'])} | "
        f"{cell(po['local_only']['C'])} | {cell(A['macro_f1']['local_only'])} | "
        f"{cell(pf['local_only_mean'])} (mean local) |",
        f"| FedAvg (in-process) | {cell(po['fedavg']['A'])} | {cell(po['fedavg']['B'])} | "
        f"{cell(po['fedavg']['C'])} | - | {cell(pf['fedavg'])} |",
        f"| **Centralized (pooled ref.)** | {cell(po['centralized']['A'])} | {cell(po['centralized']['B'])} | "
        f"{cell(po['centralized']['C'])} | {cell(A['macro_f1']['centralized'])} | {cell(pf['centralized'])} |",
        "",
        f"- Federation uplift (FedAvg pooled - mean-local pooled): **{cell(g['federation_uplift_fedavg_minus_localmean'])}**",
        f"- Centralized vs mean-local pooled: **{cell(g['centralized_minus_localmean'])}** (pooling data beats isolated local training)",
        f"- Centralized vs FedAvg pooled: **{cell(g['headroom_centralized_minus_fedavg'])}** "
        f"(the single-threshold centralized model does NOT upper-bound FedAvg under extreme non-IID: "
        f"the org whose class balance most opposes the pool collapses -- see note)",
        "",
        "> **Centralized note.** Trained on a 1/3 stratified subsample of the pooled, globally-normalized "
        "graph (memory fit on 16 GB), one model, pooled class-weighted CE, best-pooled-val selection. "
        "It beats mean-local (data pooling helps) but sits BELOW FedAvg: a single global decision "
        "threshold cannot serve both the benign-heavy and attack-heavy orgs at once, so one org "
        "collapses (Org A on v3; Org B on v2). FedAvg's per-client class-adaptive weighting, baked into "
        "the average, avoids this -- evidence FOR federation, not a mis-tuned baseline. Ladder: "
        "**mean-local < centralized < FedAvg**.",
        "",
        "## Block B - Production FedProx / FedShield-CTI (live Flower + SecAgg+ + on-chain)",
        "",
        f"- Production global F1 (final round): **{cell(B['global_f1'])}** "
        f"(optimal mu={cell(B['optimal_mu'])})",
        f"- Per-org F1 (mu-sweep final): A {cell((B['per_org_f1'] or {}).get('A'))} / "
        f"B {cell((B['per_org_f1'] or {}).get('B'))} / C {cell((B['per_org_f1'] or {}).get('C'))}",
        f"- Audit: {cell(B['audit_backend'])}, {cell(B['onchain_rounds_verified'])} rounds verified on-chain",
        f"- Communication overhead vs FedAvg: "
        f"+{cell(r['communication_overhead']['fedshield_overhead_vs_fedavg_pct'])}%",
        "",
        "> Block B's live global-F1 metric uses a different eval protocol than Block A's "
        "pooled-union F1 and is not directly comparable; it is the deployed-system number.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Assemble Table 1 main comparison")
    ap.add_argument("--dataset", default="NF-ToN-IoT-v3",
                    choices=("NF-ToN-IoT-v3", "NF-ToN-IoT-v2"))
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    suffix = "_v2" if args.dataset.endswith("v2") else ""
    out_json = args.out_json or (REPO_ROOT / "eval" / f"full_comparison{suffix}.json")
    out_md = args.out_md or (REPO_ROOT / "eval" / f"full_comparison_table{suffix}.md")

    r = build(args.dataset)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(r, indent=2), encoding="utf-8")
    out_md.write_text(render_md(r), encoding="utf-8")

    A = r["block_A_same_harness_ladder"]
    print(f"Table 1 [{args.dataset}] assembled:")
    print(f"  pooled F1  local={A['pooled_f1']['local_only_mean']}  "
          f"fedavg={A['pooled_f1']['fedavg']}  centralized={A['pooled_f1']['centralized']}")
    print(f"  gaps: {A['gaps']}")
    print(f"  Wrote {out_json}")
    print(f"  Wrote {out_md}")


if __name__ == "__main__":
    main()
