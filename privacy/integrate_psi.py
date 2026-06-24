"""
integrate_psi.py

Task 4 — Integrate psi.py with the graph pipeline.

Loads three org graphs (org_a, org_b, org_c) produced by graph_builder.py,
runs pairwise Bloom-filter PSI across all three orgs, and extends each org's
local subgraph with shared-node context.

Usage
-----
# With real graph files (produced by graph_builder.py --save):
    python integrate_psi.py --graph-dir /data/graphs/NF-ToN-IoT-v2

# Without real files — runs on simulated graphs that mirror the real schema:
    python integrate_psi.py --simulate

Output
------
Prints per-org extension stats and writes eval/results/psi_results.json.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Set, Tuple

import networkx as nx

from privacy.psi import (
    BLOOM_PARAMS,
    ROUND_SALT,
    BloomParams,
    compute_intersection,
    extend_subgraph,
    hash_nodes,
)


# ---------------------------------------------------------------------------
# Node ID helpers — mirror graph_builder.py node key format
# ---------------------------------------------------------------------------

def node_id(node_key: tuple) -> str:
    """
    Convert a graph_builder.py node key to the string format used by psi.py.

    graph_builder.py keys:
        ("ip",    "192.168.1.1")        →  "ip:192.168.1.1"
        ("flow",  42)                   →  "flow_session:42"
        ("svc",   (80, 6))              →  "service:80_6"
        ("mitre", "T1046")              →  "mitre_technique:T1046"
    """
    prefix_map = {
        "ip":    "ip",
        "flow":  "flow_session",
        "svc":   "service",
        "mitre": "mitre_technique",
    }
    node_type, identifier = node_key
    prefix = prefix_map.get(node_type, node_type)

    # service key is a (port, protocol) tuple — flatten with underscore
    if isinstance(identifier, tuple):
        identifier = "_".join(str(v) for v in identifier)

    return f"{prefix}:{identifier}"


def build_adjacency(G: nx.MultiDiGraph) -> Dict[str, List[str]]:
    """
    Build the adjacency dict expected by extend_subgraph() from a NetworkX graph.
    Only node IDs (strings) are exposed — edges are never shared with remote orgs.
    """
    adjacency: Dict[str, List[str]] = {}
    for src, dst in G.edges():
        src_id = node_id(src)
        dst_id = node_id(dst)
        adjacency.setdefault(src_id, []).append(dst_id)
    return adjacency


def extract_node_ids(G: nx.MultiDiGraph) -> List[str]:
    """Return all node IDs in the graph as psi.py-compatible strings."""
    return [node_id(n) for n in G.nodes()]


# ---------------------------------------------------------------------------
# Graph loading
# ---------------------------------------------------------------------------

def load_graphs(graph_dir: Path) -> Dict[str, nx.MultiDiGraph]:
    """Load all three org graphs from .gpickle files."""
    graphs = {}
    for org in ("a", "b", "c"):
        path = graph_dir / f"org_{org}.gpickle"
        if not path.exists():
            raise FileNotFoundError(
                f"Graph file not found: {path}\n"
                "Run: python graph/graph_builder.py --format networkx --save"
            )
        print(f"  Loading org_{org} from {path} ...")
        with path.open("rb") as f:
            graphs[f"org_{org}"] = pickle.load(f)
    return graphs


# ---------------------------------------------------------------------------
# Simulated graphs — same schema as graph_builder.py, no CSV needed
# ---------------------------------------------------------------------------

def _make_simulated_graph(
    org_id: str,
    ip_pool: List[str],
    mitre_pool: List[str],
    n_flows: int,
    services: List[Tuple[int, int]],
) -> nx.MultiDiGraph:
    """
    Build a small NetworkX MultiDiGraph that mirrors the graph_builder.py schema.

    Node keys follow graph_builder.py conventions exactly:
        ("ip",    ip_str)
        ("flow",  int_index)
        ("svc",   (port, protocol))
        ("mitre", technique_id)
    """
    G = nx.MultiDiGraph(org=org_id, simulated=True)

    # IP nodes
    for ip in ip_pool:
        G.add_node(("ip", ip), node_type="ip", in_degree=1, out_degree=1)

    # Service nodes
    for port, protocol in services:
        G.add_node(
            ("svc", (port, protocol)),
            node_type="service",
            port=port,
            protocol=protocol,
            l7_proto=7,
        )

    # MITRE technique nodes
    try:
        from graph_schema import MITRE_TECHNIQUE_INDEX
    except ImportError:
        MITRE_TECHNIQUE_INDEX = {}
    for technique_id in mitre_pool:
        G.add_node(
            ("mitre", technique_id),
            node_type="mitre_technique",
            technique_id=technique_id,
            index=MITRE_TECHNIQUE_INDEX.get(technique_id, -1),
        )

    # Flow session nodes + edges
    ips = list(ip_pool)
    for i in range(n_flows):
        src_ip = ips[i % len(ips)]
        dst_ip = ips[(i + 1) % len(ips)]
        svc    = services[i % len(services)]
        mitre  = mitre_pool[i % len(mitre_pool)] if mitre_pool else None

        G.add_node(("flow", i), node_type="flow_session", label=1, attack="dos")

        # Edges: ip→ip, ip→flow, flow→service, flow→mitre
        G.add_edge(("ip", src_ip), ("ip", dst_ip), edge_type="communicates_with")
        G.add_edge(("ip", src_ip), ("flow", i),    edge_type="generates")
        G.add_edge(("flow", i), ("svc", svc),       edge_type="uses")
        if mitre:
            G.add_edge(("flow", i), ("mitre", mitre), edge_type="maps_to")

    return G


def build_simulated_graphs() -> Dict[str, nx.MultiDiGraph]:
    """
    Three simulated org graphs with deliberate overlaps:

        Shared IPs:
            A ∩ B : 192.168.1.10, 192.168.1.11
            A ∩ C : 192.168.1.10
            B ∩ C : 192.168.1.11, 10.0.0.1

        Shared services:
            A ∩ B : (80, 6)
            B ∩ C : (443, 6)

        Shared MITRE techniques:
            A ∩ B : T1499 (dos)
            B ∩ C : T1498 (ddos)
    """
    print("  Using simulated graphs (real schema, no CSV required).")

    graphs = {
        "org_a": _make_simulated_graph(
            org_id   = "A",
            ip_pool  = ["192.168.1.1", "192.168.1.2", "192.168.1.10", "192.168.1.11"],
            mitre_pool = ["T1499", "T1046"],
            n_flows  = 6,
            services = [(80, 6), (22, 6)],
        ),
        "org_b": _make_simulated_graph(
            org_id   = "B",
            ip_pool  = ["10.0.0.1", "10.0.0.2", "192.168.1.10", "192.168.1.11"],
            mitre_pool = ["T1499", "T1498"],
            n_flows  = 6,
            services = [(80, 6), (443, 6)],
        ),
        "org_c": _make_simulated_graph(
            org_id   = "C",
            ip_pool  = ["172.16.0.1", "172.16.0.2", "192.168.1.11", "10.0.0.1"],
            mitre_pool = ["T1498", "T1557"],
            n_flows  = 4,
            services = [(443, 6), (8080, 6)],
        ),
    }
    return graphs


# ---------------------------------------------------------------------------
# PSI pipeline
# ---------------------------------------------------------------------------

def run_psi_pipeline(
    graphs: Dict[str, nx.MultiDiGraph],
    params: BloomParams = BLOOM_PARAMS,
    salt:   bytes       = ROUND_SALT,
    max_hops: int       = 1,
) -> Tuple[Dict[str, Set[str]], Dict[str, int], Dict[str, Set[str]]]:
    """
    Full PSI pipeline across 3 orgs:

    1. Each org hashes its local node IDs into a Bloom filter.
    2. Each org computes pairwise intersections against the other two filters.
    3. Union of both intersections = seed nodes for subgraph extension.
    4. BFS expansion from seeds using the org's local adjacency.

    Returns
    -------
    extended_graphs   : {org_name: expanded node ID set}
    intersection_sizes: {pair_key: int}  e.g. {"org_a_b": 3}
    seed_nodes_per_org: {org_name: union of both pairwise intersections}
    """
    org_names  = list(graphs.keys())                          # ["org_a", "org_b", "org_c"]
    node_ids   = {org: extract_node_ids(G) for org, G in graphs.items()}
    adjacency  = {org: build_adjacency(G)  for org, G in graphs.items()}

    # Step 1 — build Bloom filters (only bytearrays are "shared", not raw IDs)
    print("\n[Step 1] Building Bloom filters ...")
    blooms: Dict[str, bytearray] = {}
    for org, ids in node_ids.items():
        blooms[org] = hash_nodes(ids, params=params, salt=salt)
        print(f"  {org}: {len(ids)} nodes → {len(blooms[org])} byte filter")

    # Step 2 — pairwise intersections
    print("\n[Step 2] Computing pairwise intersections ...")
    pairs = [
        ("org_a", "org_b"),
        ("org_a", "org_c"),
        ("org_b", "org_c"),
    ]
    pairwise: Dict[str, Set[str]] = {}
    intersection_sizes: Dict[str, int] = {}

    for org_x, org_y in pairs:
        # org_x checks its local nodes against org_y's Bloom filter
        shared_xy = compute_intersection(
            node_ids[org_x], blooms[org_y], params=params, salt=salt
        )
        pair_key = f"{org_x}_{org_y[4:]}"          # "org_a_b"
        pairwise[f"{org_x}↔{org_y}"] = shared_xy
        intersection_sizes[pair_key] = len(shared_xy)

        print(f"  {org_x} ∩ {org_y} : {len(shared_xy)} candidate nodes")
        if shared_xy:
            print(f"    → {sorted(shared_xy)}")

    # Step 3 — union of pairwise intersections per org = seed nodes
    seed_nodes_per_org: Dict[str, Set[str]] = {org: set() for org in org_names}

    seed_nodes_per_org["org_a"] = (
        pairwise["org_a↔org_b"] | pairwise["org_a↔org_c"]
    )
    seed_nodes_per_org["org_b"] = (
        pairwise["org_a↔org_b"] | pairwise["org_b↔org_c"]
    )
    seed_nodes_per_org["org_c"] = (
        pairwise["org_a↔org_c"] | pairwise["org_b↔org_c"]
    )

    # Step 4 — BFS subgraph extension from seed nodes
    print(f"\n[Step 3] Extending subgraphs (max_hops={max_hops}) ...")
    extended_graphs: Dict[str, Set[str]] = {}

    for org in org_names:
        seeds        = seed_nodes_per_org[org]
        original_set = set(node_ids[org])
        before       = len(original_set)
 
        # BFS expands from seeds, then union with original — an org always
        # keeps all its own nodes and gains shared-context nodes on top.
        bfs_expanded  = extend_subgraph(seeds, adjacency[org], max_hops=max_hops)
        full_extended = original_set | bfs_expanded
        after         = len(full_extended)
 
        extended_graphs[org] = full_extended
        added = after - before

        print(f"  {org}:")
        print(f"    original nodes : {before}")
        print(f"    seed nodes     : {len(seeds)}")
        print(f"    expanded nodes : {after}  (+{added} via BFS)")
        if seeds:
            print(f"    seeds          : {sorted(seeds)}")

    return extended_graphs, intersection_sizes, seed_nodes_per_org


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_extension(
    graphs:          Dict[str, nx.MultiDiGraph],
    extended_graphs: Dict[str, Set[str]],
    seed_nodes:      Dict[str, Set[str]],
) -> bool:
    """
    Verify that each org's extended graph actually contains its seed nodes,
    and that the extended set is a superset of the seeds.
    """
    print("\n[Verification]")
    all_passed = True

    for org, seeds in seed_nodes.items():
        if not seeds:
            print(f"  {org}: no shared nodes found — skipping verification")
            continue

        expanded = extended_graphs[org]

        # Every seed must be in the expanded set
        missing = seeds - expanded
        if missing:
            print(f"  {org}: FAIL — seeds missing from expanded set: {missing}")
            all_passed = False
        else:
            print(f"  {org}: PASS — all {len(seeds)} seed nodes present in expanded set")

        # Expanded must be >= seeds
        if len(expanded) < len(seeds):
            print(f"  {org}: FAIL — expanded ({len(expanded)}) < seeds ({len(seeds)})")
            all_passed = False
        else:
            extra = len(expanded) - len(seeds)
            print(f"  {org}: PASS — extended by {extra} additional BFS nodes")

    return all_passed


# ---------------------------------------------------------------------------
# Results output
# ---------------------------------------------------------------------------

def save_results(
    intersection_sizes: Dict[str, int],
    extended_graphs:    Dict[str, Set[str]],
    seed_nodes:         Dict[str, Set[str]],
    out_path:           Path,
) -> None:
    results = {
        "intersection_sizes": intersection_sizes,
        "extended_node_counts": {
            org: len(nodes) for org, nodes in extended_graphs.items()
        },
        "seed_node_counts": {
            org: len(seeds) for org, seeds in seed_nodes.items()
        },
        # f1_with_psi and f1_without_psi filled in on Day 6 after training
        "f1_with_psi":    None,
        "f1_without_psi": None,
        "psi_uplift":     None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  Results saved → {out_path}")


def print_summary(
    intersection_sizes: Dict[str, int],
    extended_graphs:    Dict[str, Set[str]],
    seed_nodes:         Dict[str, Set[str]],
) -> None:
    print("\n" + "=" * 60)
    print("PSI Integration Summary")
    print("=" * 60)

    print("\nIntersection sizes:")
    for pair, size in intersection_sizes.items():
        print(f"  {pair:<12} : {size} shared nodes")

    print("\nSubgraph extension:")
    for org in extended_graphs:
        seeds    = len(seed_nodes[org])
        expanded = len(extended_graphs[org])
        print(f"  {org}  seeds={seeds}  expanded={expanded}")

    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrate PSI with graph pipeline")
    parser.add_argument(
        "--graph-dir", type=Path,
        help="Directory containing org_a.gpickle, org_b.gpickle, org_c.gpickle",
    )
    parser.add_argument(
        "--simulate", action="store_true",
        help="Use simulated graphs (no CSV or .gpickle files required)",
    )
    parser.add_argument(
        "--max-hops", type=int, default=1,
        help="BFS depth for subgraph extension (default: 1)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("eval/m5_privacy/results/psi_results.json"),
        help="Path for psi_results.json output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("FedShield-CTI — PSI Graph Integration")
    print("=" * 60)

    if args.simulate or not args.graph_dir:
        print("\nLoading graphs ...")
        graphs = build_simulated_graphs()
    else:
        print("\nLoading graphs ...")
        graphs = load_graphs(args.graph_dir)

    extended_graphs, intersection_sizes, seed_nodes = run_psi_pipeline(
        graphs, max_hops=args.max_hops
    )

    passed = verify_extension(graphs, extended_graphs, seed_nodes)

    print_summary(intersection_sizes, extended_graphs, seed_nodes)
    save_results(intersection_sizes, extended_graphs, seed_nodes, args.out)

    if passed:
        print("\n✓ PSI graph integration end-to-end test PASSED")
    else:
        print("\n✗ PSI graph integration FAILED — check logs above")
        raise SystemExit(1)


if __name__ == "__main__":
    main()