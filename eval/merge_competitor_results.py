"""
eval/merge_competitor_results.py -- merge competitor-baseline shards into one result file.

The competitor sweep is long and this machine is shared, so it is run in shards (and
sometimes interrupted). Each shard is a complete `competitor_baselines.json` covering
some (method, seed) pairs. This merges them, de-duplicates on (method, seed) keeping the
LAST occurrence, and recomputes the summary with the same aggregator the sweep uses, so a
merged file is indistinguishable from one produced by a single uninterrupted run.

Usage:
  python eval/merge_competitor_results.py results/competitor_partial_fedshield.json \
      results/competitor_rest.json --out results/competitor_baselines.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "graph"))
sys.path.insert(0, str(REPO_ROOT / "eval"))

from competitor_baselines import _aggregate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Merge competitor-baseline shards")
    p.add_argument("shards", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "competitor_baselines.json")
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
            runs[(r["method"], r["seed"])] = r          # last shard wins
        print(f"  {shard.name}: {len(d.get('runs', []))} runs")

    if base is None:
        raise SystemExit("no shards found")

    merged = sorted(runs.values(), key=lambda r: (r["method"], r["seed"]))
    base["runs"] = merged
    base["summary"] = _aggregate(merged)
    base["methods_run"] = sorted({r["method"] for r in merged})
    base["seeds"] = sorted({r["seed"] for r in merged})
    base["merged_from"] = [str(s.name) for s in args.shards]

    args.out.write_text(json.dumps(base, indent=2), encoding="utf-8")
    print(f"\nmerged {len(merged)} runs over {len(base['methods_run'])} methods -> {args.out}")
    for m, rec in sorted(base["summary"].items(), key=lambda kv: -(kv[1]["pooled_f1"]["mean"])):
        print(f"  {m:16s} pooled {rec['pooled_f1']['mean']:.4f} +/- {rec['pooled_f1']['std']:.4f} "
              f"(n={rec['n_seeds']})")


if __name__ == "__main__":
    main()
