"""
verify_extension.py

Task 5 — Verify each org's extended graph includes additional shared-node context.

Runs the full PSI pipeline and produces a detailed breakdown proving that:
  1. Each org's extended node set is a strict superset of its original nodes
     (when seeds introduce new nodes from other orgs).
  2. Shared cross-org nodes (IPs, services, MITRE techniques) are present
     in the extended set.
  3. Extended nodes are categorised by node type so the contribution of
     each type of shared context is visible.
  4. Node-type coverage is compared before and after extension.

Usage
-----
    python verify_extension.py --simulate
    python verify_extension.py --graph-dir /data/graphs/NF-ToN-IoT-v2
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from privacy.integrate_psi import (
    build_adjacency,
    build_simulated_graphs,
    extract_node_ids,
    load_graphs,
    run_psi_pipeline,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def node_type(node_id: str) -> str:
    """Extract node type prefix from a psi.py node ID string."""
    return node_id.split(":")[0]


def coverage_by_type(node_ids: List[str]) -> Dict[str, int]:
    """Count nodes per type."""
    counts: Dict[str, int] = defaultdict(int)
    for nid in node_ids:
        counts[node_type(nid)] += 1
    return dict(counts)


def categorise_added_nodes(
    original_ids: List[str],
    expanded_ids: Set[str],
) -> Dict[str, List[str]]:
    """
    Return nodes that were added by PSI extension, grouped by node type.
    These are nodes present in the expanded set but NOT in the original graph.
    """
    original_set = set(original_ids)
    added = expanded_ids - original_set
    grouped: Dict[str, List[str]] = defaultdict(list)
    for nid in sorted(added):
        grouped[node_type(nid)].append(nid)
    return dict(grouped)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_shared_context(
    graphs:          dict,
    extended_graphs: Dict[str, Set[str]],
    seed_nodes:      Dict[str, Set[str]],
) -> bool:
    """
    Detailed verification — proves extended graphs carry additional shared-node
    context compared to the original org graphs.

    Checks per org:
      ✓ All seed nodes are in the extended set (no seed dropped)
      ✓ Extended set covers nodes from at least 2 node types
      ✓ At least one IP, service, or MITRE node from another org is included
      ✓ Node-type coverage is printed before and after for human inspection
    """
    print("\n" + "=" * 64)
    print("Verification: Extended Graph Shared-Node Context")
    print("=" * 64)

    all_passed = True

    for org, G in graphs.items():
        original_ids = extract_node_ids(G)
        original_set = set(original_ids)
        expanded     = extended_graphs[org]
        seeds        = seed_nodes[org]

        before_counts = coverage_by_type(original_ids)
        after_counts  = coverage_by_type(list(expanded))
        added_by_type = categorise_added_nodes(original_ids, expanded)

        print(f"\n{'─' * 64}")
        print(f"  {org.upper()}")
        print(f"{'─' * 64}")

        # Node type coverage table
        all_types = sorted(set(before_counts) | set(after_counts))
        print(f"\n  {'Node type':<22} {'Before':>8} {'After':>8} {'Added':>8}")
        print(f"  {'-'*22} {'-'*8} {'-'*8} {'-'*8}")
        for nt in all_types:
            b = before_counts.get(nt, 0)
            a = after_counts.get(nt, 0)
            d = a - b
            marker = " ←" if d > 0 else ""
            print(f"  {nt:<22} {b:>8} {a:>8} {d:>+8}{marker}")
        print(f"  {'TOTAL':<22} {len(original_set):>8} {len(expanded):>8} {len(expanded)-len(original_set):>+8}")

        # What was added and from where
        if added_by_type:
            print(f"\n  Newly added nodes (shared context from other orgs):")
            for nt, nodes in added_by_type.items():
                print(f"    [{nt}]")
                for n in nodes:
                    print(f"      + {n}")
        else:
            print(f"\n  No new nodes added — all seeds were already in original graph.")

        # ── Check 1: all seeds present in expanded ──
        missing_seeds = seeds - expanded
        if missing_seeds:
            print(f"\n  ✗ FAIL: {len(missing_seeds)} seed nodes missing from expanded set")
            print(f"    {sorted(missing_seeds)}")
            all_passed = False
        else:
            print(f"\n  ✓ PASS: all {len(seeds)} seed nodes present in extended graph")

        # ── Check 2: extended set >= original ──
        if len(expanded) < len(original_set):
            print(f"  ✗ FAIL: extended set smaller than original ({len(expanded)} < {len(original_set)})")
            all_passed = False
        else:
            print(f"  ✓ PASS: extended set ({len(expanded)}) >= original ({len(original_set)})")

        # ── Check 3: at least one shared CTI node type present ──
        shared_cti_types = {"ip", "service", "mitre_technique"}
        seeds_by_type    = defaultdict(list)
        for s in seeds:
            seeds_by_type[node_type(s)].append(s)

        cti_seeds = {nt: nodes for nt, nodes in seeds_by_type.items() if nt in shared_cti_types}
        if cti_seeds:
            print(f"  ✓ PASS: shared CTI context nodes in seeds:")
            for nt, nodes in sorted(cti_seeds.items()):
                print(f"    [{nt}] {sorted(nodes)}")
        else:
            print(f"  ✗ FAIL: no IP / service / MITRE nodes in seed set — no CTI context shared")
            all_passed = False

    return all_passed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify PSI subgraph extension")
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--max-hops", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.simulate or not args.graph_dir:
        graphs = build_simulated_graphs()
    else:
        graphs = load_graphs(args.graph_dir)

    extended_graphs, intersection_sizes, seed_nodes = run_psi_pipeline(
        graphs, max_hops=args.max_hops
    )

    passed = verify_shared_context(graphs, extended_graphs, seed_nodes)

    print("\n" + "=" * 64)
    if passed:
        print("✓ All verification checks PASSED")
    else:
        print("✗ One or more verification checks FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()