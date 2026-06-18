"""
measure_intersections.py

Task 6 — Measure intersection sizes across all 3 org pairs.

Goes beyond the basic count in integrate_psi.py to produce:
  - Intersection size broken down by node type (ip, flow_session, service, mitre_technique)
  - Overlap percentage relative to each org's total nodes
  - Jaccard similarity per pair
  - Summary table ready for paper / psi_results.json

Usage
-----
    python measure_intersections.py --simulate
    python measure_intersections.py --graph-dir /data/graphs/NF-ToN-IoT-v2
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from integrate_psi import (
    build_simulated_graphs,
    extract_node_ids,
    load_graphs,
)
from psi import (
    BLOOM_PARAMS,
    ROUND_SALT,
    compute_intersection,
    hash_nodes,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def node_type(node_id: str) -> str:
    return node_id.split(":")[0]


def group_by_type(node_ids) -> Dict[str, Set[str]]:
    groups: Dict[str, Set[str]] = defaultdict(set)
    for nid in node_ids:
        groups[node_type(nid)].add(nid)
    return dict(groups)


def jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

NODE_TYPES = ["ip", "flow_session", "service", "mitre_technique"]


def measure_pairwise(
    org_x: str,
    org_y: str,
    ids_x: List[str],
    ids_y: List[str],
) -> dict:
    """
    Compute full intersection metrics between two orgs.
    Both orgs check against each other's Bloom filter and we take the union
    of both directions to get the symmetric intersection.
    """
    bloom_x = hash_nodes(ids_x, params=BLOOM_PARAMS, salt=ROUND_SALT)
    bloom_y = hash_nodes(ids_y, params=BLOOM_PARAMS, salt=ROUND_SALT)

    # x checks against y's filter, y checks against x's filter
    x_sees_y = compute_intersection(ids_x, bloom_y, params=BLOOM_PARAMS, salt=ROUND_SALT)
    y_sees_x = compute_intersection(ids_y, bloom_x, params=BLOOM_PARAMS, salt=ROUND_SALT)

    # Symmetric intersection — union of both directions
    shared = x_sees_y | y_sees_x

    set_x = set(ids_x)
    set_y = set(ids_y)

    by_type_x   = group_by_type(ids_x)
    by_type_y   = group_by_type(ids_y)
    by_type_shared = group_by_type(shared)

    per_type = {}
    for nt in NODE_TYPES:
        sx = by_type_x.get(nt, set())
        sy = by_type_y.get(nt, set())
        sh = by_type_shared.get(nt, set())
        per_type[nt] = {
            f"{org_x}_count":    len(sx),
            f"{org_y}_count":    len(sy),
            "shared_count":      len(sh),
            f"overlap_{org_x}":  round(len(sh) / len(sx) * 100, 1) if sx else 0.0,
            f"overlap_{org_y}":  round(len(sh) / len(sy) * 100, 1) if sy else 0.0,
            "jaccard":           round(jaccard(sx, sy), 4),
            "shared_nodes":      sorted(sh),
        }

    return {
        "pair":              f"{org_x}_{org_y[4:]}",
        "total_shared":      len(shared),
        f"{org_x}_total":    len(set_x),
        f"{org_y}_total":    len(set_y),
        f"overlap_{org_x}":  round(len(shared) / len(set_x) * 100, 1) if set_x else 0.0,
        f"overlap_{org_y}":  round(len(shared) / len(set_y) * 100, 1) if set_y else 0.0,
        "jaccard_overall":   round(jaccard(set_x, set_y), 4),
        "per_type":          per_type,
    }


def run_measurements(graphs: dict) -> Tuple[List[dict], Dict[str, int]]:
    node_ids = {org: extract_node_ids(G) for org, G in graphs.items()}

    pairs = [
        ("org_a", "org_b"),
        ("org_a", "org_c"),
        ("org_b", "org_c"),
    ]

    results = []
    intersection_sizes = {}

    for org_x, org_y in pairs:
        metrics = measure_pairwise(
            org_x, org_y,
            node_ids[org_x], node_ids[org_y],
        )
        results.append(metrics)
        intersection_sizes[metrics["pair"]] = metrics["total_shared"]

    return results, intersection_sizes


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_report(results: List[dict]) -> None:
    print("\n" + "=" * 68)
    print("Intersection Size Report — FedShield-CTI PSI")
    print("=" * 68)

    for m in results:
        pair    = m["pair"]
        org_x   = "org_" + pair.split("_")[1]
        org_y   = "org_" + pair.split("_")[2]

        print(f"\n{'─' * 68}")
        print(f"  {org_x.upper()} ∩ {org_y.upper()}")
        print(f"{'─' * 68}")
        print(f"  Total shared nodes : {m['total_shared']}")
        print(f"  {org_x} total       : {m[f'{org_x}_total']}  "
              f"(overlap: {m[f'overlap_{org_x}']}%)")
        print(f"  {org_y} total       : {m[f'{org_y}_total']}  "
              f"(overlap: {m[f'overlap_{org_y}']}%)")
        print(f"  Jaccard similarity : {m['jaccard_overall']}")

        print(f"\n  {'Node type':<20} "
              f"{'Org X':>6} {'Org Y':>6} {'Shared':>8} "
              f"{'Ovlp X':>8} {'Ovlp Y':>8} {'Jaccard':>8}")
        print(f"  {'-'*20} "
              f"{'-'*6} {'-'*6} {'-'*8} "
              f"{'-'*8} {'-'*8} {'-'*8}")

        for nt in NODE_TYPES:
            pt = m["per_type"][nt]
            print(
                f"  {nt:<20} "
                f"{pt[f'{org_x}_count']:>6} "
                f"{pt[f'{org_y}_count']:>6} "
                f"{pt['shared_count']:>8} "
                f"{pt[f'overlap_{org_x}']:>7.1f}% "
                f"{pt[f'overlap_{org_y}']:>7.1f}% "
                f"{pt['jaccard']:>8.4f}"
            )

        # Print shared nodes per type (skip flow_session to keep output clean)
        print(f"\n  Shared CTI nodes (non-flow):")
        for nt in ["ip", "service", "mitre_technique"]:
            nodes = m["per_type"][nt]["shared_nodes"]
            if nodes:
                print(f"    [{nt}]")
                for n in nodes:
                    print(f"      {n}")
            else:
                print(f"    [{nt}] — none")

    print("\n" + "=" * 68)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_results(
    results:            List[dict],
    intersection_sizes: Dict[str, int],
    out_path:           Path,
) -> None:
    # Load existing psi_results.json if it exists and merge
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    existing["intersection_sizes"]     = intersection_sizes
    existing["intersection_detail"]    = results
    # Keep f1 fields from prior runs if present
    existing.setdefault("f1_with_psi",    None)
    existing.setdefault("f1_without_psi", None)
    existing.setdefault("psi_uplift",     None)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\n  Updated → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure PSI intersection sizes")
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument(
        "--out", type=Path,
        default=Path("eval/m5_privacy/results/psi_results.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.simulate or not args.graph_dir:
        graphs = build_simulated_graphs()
    else:
        graphs = load_graphs(args.graph_dir)

    results, intersection_sizes = run_measurements(graphs)
    print_report(results)
    save_results(results, intersection_sizes, args.out)
    print("\n✓ Intersection measurement complete")


if __name__ == "__main__":
    main()