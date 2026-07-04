"""
finalize_psi_results.py

Day 6, Task 3 — Log PSI benefit to psi_results.json.

This does NOT need anything new from other members. It consolidates output
already produced by your own earlier scripts into one validated, complete
file:

    Day 4 — measure_intersections.py        -> intersection_sizes, intersection_detail
    Day 5 — integrate_psi.py                  -> extended_node_counts, seed_node_counts
    Day 6 — measure_f1_with_vs_without_psi.py -> f1_with_psi, f1_without_psi, psi_uplift, f1_per_org

Each of those scripts already merges into the same psi_results.json (they
all read-modify-write the same file). This script's job is purely to:
  1. Verify all expected top-level keys are present after a full pipeline run
  2. Fill any genuinely missing section with an explicit null + a note,
     rather than silently leaving it absent (so M5's Day 11 summary.py
     doesn't choke on a missing key)
  3. Print a clean final report

Usage
-----
Run your other scripts first (in any order), THEN run this to validate:

    python -m privacy.measure_intersections --simulate
    python -m privacy.measure_f1_with_vs_without_psi --simulate
    python -m privacy.finalize_psi_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


# ---------------------------------------------------------------------------
# Expected schema — what the FINAL psi_results.json must contain
# ---------------------------------------------------------------------------

REQUIRED_KEYS = {
    "intersection_sizes":   "Day 4 — measure_intersections.py",
    "intersection_detail":  "Day 4 — measure_intersections.py",
    "f1_with_psi":          "Day 6 — measure_f1_with_vs_without_psi.py",
    "f1_without_psi":       "Day 6 — measure_f1_with_vs_without_psi.py",
    "psi_uplift":           "Day 6 — measure_f1_with_vs_without_psi.py",
    "f1_per_org":           "Day 6 — measure_f1_with_vs_without_psi.py",
}

OPTIONAL_KEYS = {
    "extended_node_counts": "Day 5 — integrate_psi.py",
    "seed_node_counts":     "Day 5 — integrate_psi.py",
    "f1_model_is_real":     "Day 6 — flags whether real M2 model was used",
    "f1_graph_is_synthetic": "Day 6 — flags whether real M1 .pt files were used",
}


def validate_and_finalize(results_path: Path) -> Dict[str, Any]:
    if not results_path.exists():
        raise FileNotFoundError(
            f"{results_path} does not exist. Run measure_intersections.py and "
            f"measure_f1_with_vs_without_psi.py first."
        )

    data = json.loads(results_path.read_text(encoding="utf-8"))

    print("=" * 68)
    print("PSI Results — Schema Validation")
    print("=" * 68)

    missing_required = []
    for key, source in REQUIRED_KEYS.items():
        if key not in data or data[key] is None:
            missing_required.append((key, source))
            print(f"  ✗ MISSING (required): {key:<22} ← {source}")
        else:
            print(f"  ✓ present : {key:<22} ← {source}")

    for key, source in OPTIONAL_KEYS.items():
        if key not in data:
            print(f"  · absent  : {key:<22} ← {source} (optional, not blocking)")
        else:
            print(f"  ✓ present : {key:<22} ← {source}")

    # Fill missing required keys with explicit null + reason, rather than
    # silently omitting — so downstream summary.py (Day 11) doesn't KeyError
    for key, source in missing_required:
        data[key] = None
        data.setdefault("_missing_sections", {})[key] = (
            f"Not yet computed — run {source}"
        )

    if missing_required:
        print(f"\n⚠ {len(missing_required)} required section(s) missing — "
              f"filled with null + note in '_missing_sections'")
        print("  Run the scripts listed above, then re-run this finalizer.")
    else:
        print("\n✓ All required sections present — psi_results.json is complete")
        data.pop("_missing_sections", None)

    results_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"\n  Finalized → {results_path}")

    return data


def print_summary(data: Dict[str, Any]) -> None:
    print("\n" + "=" * 68)
    print("PSI Benefit Summary")
    print("=" * 68)

    if data.get("intersection_sizes"):
        print("\nIntersection sizes:")
        for pair, size in data["intersection_sizes"].items():
            print(f"  {pair:<12} : {size} shared nodes")

    if data.get("f1_with_psi") is not None:
        print(f"\nF1 with PSI    : {data['f1_with_psi']}")
        print(f"F1 without PSI : {data['f1_without_psi']}")
        print(f"PSI uplift     : {data['psi_uplift']:+}")

    if data.get("f1_graph_is_synthetic"):
        print("\n[WARN] F1 numbers used synthetic graph data - not real org_a/b/c.pt")
    if data.get("_missing_sections"):
        print(f"\n[WARN] Incomplete sections: {list(data['_missing_sections'].keys())}")

    print("=" * 68)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize and validate psi_results.json")
    parser.add_argument(
        "--path", type=Path,
        default=Path("eval/m5_privacy/results/psi_results.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = validate_and_finalize(args.path)
    print_summary(data)


if __name__ == "__main__":
    main()