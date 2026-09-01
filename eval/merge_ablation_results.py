"""
eval/merge_ablation_results.py -- merge leave-one-out ablation shards into one result file.

Same reason as `merge_competitor_results.py`: the sweep is long, this machine is shared,
and seeds get added in later passes. Each shard is a complete `ablation_study.json`
covering some (arm, seed) pairs. This merges them, de-duplicates on (arm, seed) keeping
the LAST occurrence, and recomputes the summary with the same aggregator the sweep uses,
so a merged file is indistinguishable from one uninterrupted run.

Usage:
  python eval/merge_ablation_results.py results/ablation_study.json \
      results/ablation_seeds_45_46.json --out results/ablation_study.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "graph"))
sys.path.insert(0, str(REPO_ROOT / "eval"))

from ablation_study import _aggregate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Merge leave-one-out ablation shards")
    p.add_argument("shards", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "ablation_study.json")
    args = p.parse_args()

    base, runs = None, {}
    for shard in args.shards:
        if not shard.exists():
            print(f"  [skip] missing {shard}")
            continue
        d = json.loads(shard.read_text(encoding="utf-8"))
        if base is None:
            base = d
        for r in d.get("runs", []):
            runs[(r["arm"], r["seed"])] = r             # last shard wins
        print(f"  {shard.name}: {len(d.get('runs', []))} runs")

    if base is None:
        raise SystemExit("no shards found")

    merged = sorted(runs.values(), key=lambda r: (r["arm"], r["seed"]))
    base["runs"] = merged
    base["summary"] = _aggregate(merged)
    base["arms_run"] = sorted({r["arm"] for r in merged})
    base["seeds"] = sorted({r["seed"] for r in merged})
    base["merged_from"] = [str(s.name) for s in args.shards]

    args.out.write_text(json.dumps(base, indent=2), encoding="utf-8")
    print(f"\nmerged {len(merged)} runs over {len(base['arms_run'])} arms -> {args.out}")
    for a, rec in sorted(base["summary"].items(), key=lambda kv: -(kv[1]["pooled_f1"]["mean"])):
        print(f"  {a:22s} pooled {rec['pooled_f1']['mean']:.4f} +/- {rec['pooled_f1']['std']:.4f} "
              f"  macro {rec['macro_f1']['mean']:.4f}  (n={rec['n_seeds']})")


if __name__ == "__main__":
    main()
