"""
measure_f1_with_vs_without_psi.py

Day 6, Task 2 — Measure F1 with PSI extension vs without (same model).

STATUS: FULLY REAL — wired to M2's FedShieldRGAT / train_one_round AND
M1's real org_a.pt / org_b.pt / org_c.pt graphs (data/graphs/NF-ToN-IoT-v2/,
delivered via M2's Day 6 PR which included M1's real partition outputs).

Design
------
Run the SAME model architecture and SAME training procedure twice per org:
    1. WITHOUT PSI — train on the org's own local graph, full size.
    2. WITH PSI    — train on the org's graph restricted/extended to the
                      PSI-selected node subset (uses PyG's subgraph
                      utilities to slice the real HeteroData by node
                      indices, preserving real features and labels).

Compare F1 after training. The difference is the PSI uplift.

NOTE on scale: real org graphs have ~169K flow_session nodes. Training
on the full graph for repeated with/without comparisons is expensive —
this script supports --max-flow-nodes to cap the working set for fast
iteration; remove the cap for the final paper numbers.

Usage
-----
    python -m privacy.measure_f1_with_vs_without_psi --real
    python -m privacy.measure_f1_with_vs_without_psi --real --max-flow-nodes 2000
    python -m privacy.measure_f1_with_vs_without_psi --simulate   (fallback, synthetic data)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Set, Tuple

import torch
from torch_geometric.data import HeteroData

from model.model import FedShieldRGAT
from model.local_train import train_one_round, ensure_initialized, FocalLoss
from model.training_monitor import LocalTrainingMonitor
from privacy.psi import BLOOM_PARAMS, ROUND_SALT, compute_intersection, extend_subgraph, hash_nodes


GRAPH_DIR = Path("data/graphs/NF-ToN-IoT-v3")
NODE_TYPES = ["ip", "flow_session", "service", "mitre_technique"]
EDGE_TYPES = [
    ("ip", "communicates_with", "ip"),
    ("ip", "generates", "flow_session"),
    ("flow_session", "uses", "service"),
    ("flow_session", "maps_to", "mitre_technique"),
]


# ---------------------------------------------------------------------------
# Real graph loading + IP sidecar
# ---------------------------------------------------------------------------

def load_org_graph(org_id: str) -> HeteroData:
    """Load the real org graph saved by M1's graph_builder.py."""
    path = GRAPH_DIR / f"org_{org_id.lower()}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return torch.load(path, weights_only=False)


def load_ip_index(org_id: str) -> List[str]:
    """
    Load M1's ip_index sidecar — maps positional index i to real IP string.
    Returns a list where list[i] = real IP address for node ip:i.
    File: data/graphs/NF-ToN-IoT-v3/org_X.ip_index.json
    """
    path = GRAPH_DIR / f"org_{org_id.lower()}.ip_index.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Ask M1 to generate ip_index sidecars:\n"
            f"  pd.concat([IPV4_SRC_ADDR, IPV4_DST_ADDR]).dropna().unique()"
        )
    with open(path) as f:
        d = json.load(f)
    return d["ip_address"]  # list[str], index i == real IP for node ip:i


def node_ids_from_real_graph(data: HeteroData, org_id: str) -> List[str]:
    """
    Build PSI node ID strings using REAL IP address strings for ip nodes
    (from M1's ip_index sidecar), and positional indices for all other
    node types (flow_session, service, mitre_technique are org-local and
    don't have meaningful cross-org identity).
    """
    ip_index = load_ip_index(org_id)  # list[str]: index → real IP string
    node_ids = []

    for node_type in NODE_TYPES:
        if node_type not in data.node_types:
            continue
        num_nodes = data[node_type].x.shape[0]

        if node_type == "ip":
            # Use real IP string as identity — enables genuine cross-org PSI
            for i in range(num_nodes):
                ip_str = ip_index[i] if i < len(ip_index) else str(i)
                node_ids.append(f"ip:{ip_str}")
        else:
            # Other node types are org-local — positional index is fine
            node_ids.extend(f"{node_type}:{i}" for i in range(num_nodes))
    return node_ids


def build_adjacency_from_real_graph(data: HeteroData, org_id: str) -> Dict[str, List[str]]:
    """Build adjacency dict using real IP strings for ip nodes."""
    ip_index = load_ip_index(org_id)

    def node_key(node_type: str, idx: int) -> str:
        if node_type == "ip":
            ip_str = ip_index[idx] if idx < len(ip_index) else str(idx)
            return f"ip:{ip_str}"
        return f"{node_type}:{idx}"

    adjacency: Dict[str, List[str]] = {}
    for (src_type, _rel, dst_type) in EDGE_TYPES:
        edge_key = (src_type, _rel, dst_type)
        if edge_key not in data.edge_index_dict:
            continue
        edge_index = data.edge_index_dict[edge_key]
        for src_idx, dst_idx in edge_index.t().tolist():
            src_key = node_key(src_type, src_idx)
            dst_key = node_key(dst_type, dst_idx)
            adjacency.setdefault(src_key, []).append(dst_key)
    return adjacency


def subset_graph(data: HeteroData, node_subset: Set[str], org_id: str = None) -> HeteroData:
    """
    Build a new HeteroData restricted to the given node ID subset.

    Re-indexes nodes per type to be contiguous 0..N-1 (required by PyG),
    keeps only edges where BOTH endpoints are in the subset, and preserves
    real feature tensors / labels for the kept nodes — no synthetic data.
    """
    # Build ip_str -> positional index reverse map for ip nodes
    # (node_ids use real IP strings like "ip:192.168.1.1" but PyG needs int indices)
    # We rebuild this from the adjacency's ip_index — passed via org_id
    # For non-ip nodes, idx_str is already an integer string.

    # Group subset indices by node type
    keep_by_type: Dict[str, List[int]] = {nt: [] for nt in NODE_TYPES}
    ip_str_to_idx: Dict[str, int] = {}  # populated on first ip node seen

    for node_id in node_subset:
        node_type, idx_str = node_id.split(":", 1)
        if node_type not in keep_by_type:
            continue
        if node_type == "ip":
            # idx_str is a real IP string — need to resolve to positional index
            # Store for bulk resolution below
            ip_str_to_idx[idx_str] = -1  # placeholder
        else:
            keep_by_type[node_type].append(int(idx_str))

    # Resolve real IP strings to positional indices using the ip_index sidecar
    if ip_str_to_idx and org_id is not None:
        ip_index = load_ip_index(org_id)
        ip_to_pos = {ip: i for i, ip in enumerate(ip_index)}
        for ip_str in ip_str_to_idx:
            if ip_str in ip_to_pos:
                keep_by_type["ip"].append(ip_to_pos[ip_str])

    for nt in NODE_TYPES:
        keep_by_type[nt] = sorted(set(keep_by_type[nt]))

    # Build old_idx -> new_idx remapping per type
    remap: Dict[str, Dict[int, int]] = {
        nt: {old: new for new, old in enumerate(keep_by_type[nt])}
        for nt in NODE_TYPES
    }

    new_data = HeteroData()

    for nt in NODE_TYPES:
        if nt not in data.node_types or not keep_by_type[nt]:
            continue
        idx_tensor = torch.tensor(keep_by_type[nt], dtype=torch.long)
        new_data[nt].x = data[nt].x[idx_tensor]
        if nt == "flow_session" and "y" in data[nt]:
            new_data[nt].y = data[nt].y[idx_tensor]

    for (src_type, rel, dst_type) in EDGE_TYPES:
        edge_key = (src_type, rel, dst_type)
        if edge_key not in data.edge_index_dict:
            continue
        edge_index = data.edge_index_dict[edge_key]
        src_remap = remap.get(src_type, {})
        dst_remap = remap.get(dst_type, {})

        kept_src, kept_dst = [], []
        for src_idx, dst_idx in edge_index.t().tolist():
            if src_idx in src_remap and dst_idx in dst_remap:
                kept_src.append(src_remap[src_idx])
                kept_dst.append(dst_remap[dst_idx])

        if kept_src:
            new_data[edge_key].edge_index = torch.tensor([kept_src, kept_dst], dtype=torch.long)
        else:
            new_data[edge_key].edge_index = torch.empty((2, 0), dtype=torch.long)

    return new_data


# ---------------------------------------------------------------------------
# Training function interface
# ---------------------------------------------------------------------------

TrainFn = Callable[[str, Set[str]], Dict[str, float]]
# Signature: train_fn(org_id: str, node_subset: Set[str]) -> {"f1": float, "loss": float}


def real_train_and_eval(org_id: str, node_subset: Set[str], full_graph_cache: Dict[str, HeteroData]) -> Dict[str, float]:
    """
    Real training using M2's FedShieldRGAT + train_one_round, on a REAL
    subgraph sliced from M1's actual org_X.pt — not synthetic data.
    """
    torch.manual_seed(hash(org_id) % (2**31))

    full_graph = full_graph_cache[org_id]
    data = subset_graph(full_graph, node_subset, org_id=org_id)

    model = FedShieldRGAT()
    ensure_initialized(model, data)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
    monitor = LocalTrainingMonitor(org=org_id, round_id=1)

    metrics = train_one_round(
        model=model, data=data, optimizer=optimizer,
        epochs=5, mu=0.01, monitor=monitor,
    )
    return {"f1": metrics["f1"], "loss": metrics["loss"]}


# ---------------------------------------------------------------------------
# Optional cap for fast local iteration on full-size real graphs
# ---------------------------------------------------------------------------

def cap_flow_nodes(node_ids: List[str], max_flow_nodes: int) -> List[str]:
    """
    Keep all non-flow_session nodes, but cap flow_session nodes to the
    first max_flow_nodes — real graphs have ~169K flow sessions, full-scale
    training per comparison run is slow for iterative testing.
    """
    if max_flow_nodes is None:
        return node_ids
    flow_nodes = [n for n in node_ids if n.startswith("flow_session:")]
    other_nodes = [n for n in node_ids if not n.startswith("flow_session:")]
    return other_nodes + flow_nodes[:max_flow_nodes]


# ---------------------------------------------------------------------------
# PSI extension — now driven by REAL graph node IDs / adjacency
# ---------------------------------------------------------------------------

def compute_psi_extended_nodes(
    org_id: str,
    org_node_ids: Dict[str, List[str]],
    org_adjacency: Dict[str, Dict[str, List[str]]],
) -> Set[str]:
    """Run PSI for one org against the other two and return its extended node set."""
    local_nodes = org_node_ids[org_id]
    local_set = set(local_nodes)

    blooms = {
        other_org: hash_nodes(nodes, params=BLOOM_PARAMS, salt=ROUND_SALT)
        for other_org, nodes in org_node_ids.items()
        if other_org != org_id
    }

    shared: Set[str] = set()
    for other_bloom in blooms.values():
        shared |= compute_intersection(local_nodes, other_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT)

    expanded = local_set | extend_subgraph(shared, org_adjacency[org_id], max_hops=1)
    return expanded


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def measure_f1_uplift(max_flow_nodes: int = None) -> Dict[str, dict]:
    results = {}

    print("\nLoading real org graphs...")
    full_graphs = {org_id: load_org_graph(org_id) for org_id in ("A", "B", "C")}
    for org_id, g in full_graphs.items():
        print(f"  Org {org_id}: {g['flow_session'].x.shape[0]:,} flow_session nodes "
              f"(real data from M1)")

    print("\nExtracting node IDs and adjacency for PSI (using real IP strings)...")
    org_node_ids = {org_id: node_ids_from_real_graph(g, org_id) for org_id, g in full_graphs.items()}
    org_adjacency = {org_id: build_adjacency_from_real_graph(g, org_id) for org_id, g in full_graphs.items()}

    if max_flow_nodes is not None:
        print(f"\n⚠ Capping flow_session nodes to {max_flow_nodes:,} per org for fast iteration")
        org_node_ids = {org_id: cap_flow_nodes(ids, max_flow_nodes) for org_id, ids in org_node_ids.items()}

    for org_id in ("A", "B", "C"):
        without_psi_nodes = set(org_node_ids[org_id])
        with_psi_nodes = compute_psi_extended_nodes(org_id, org_node_ids, org_adjacency)

        print(f"\nOrg {org_id}: training WITHOUT PSI ({len(without_psi_nodes):,} nodes)...")
        metrics_without = real_train_and_eval(org_id, without_psi_nodes, full_graphs)

        print(f"Org {org_id}: training WITH PSI ({len(with_psi_nodes):,} nodes)...")
        metrics_with = real_train_and_eval(org_id, with_psi_nodes, full_graphs)

        uplift = round(metrics_with["f1"] - metrics_without["f1"], 4)

        results[f"org_{org_id.lower()}"] = {
            "nodes_without_psi": len(without_psi_nodes),
            "nodes_with_psi":    len(with_psi_nodes),
            "f1_without_psi":    metrics_without["f1"],
            "f1_with_psi":       metrics_with["f1"],
            "f1_uplift":         uplift,
            "loss_without_psi":  metrics_without["loss"],
            "loss_with_psi":     metrics_with["loss"],
        }

    return results


def aggregate(results: Dict[str, dict]) -> Dict[str, float]:
    """Average F1 with/without PSI across all 3 orgs."""
    f1_without = [r["f1_without_psi"] for r in results.values()]
    f1_with    = [r["f1_with_psi"] for r in results.values()]
    return {
        "f1_without_psi": round(sum(f1_without) / len(f1_without), 4),
        "f1_with_psi":    round(sum(f1_with) / len(f1_with), 4),
        "psi_uplift":     round(sum(f1_with) / len(f1_with) - sum(f1_without) / len(f1_without), 4),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(results: Dict[str, dict], summary: Dict[str, float], max_flow_nodes) -> None:
    print("\n" + "=" * 68)
    print("F1 With PSI vs Without PSI — Per Org")
    print("=" * 68)
    print("✓ Using REAL FedShieldRGAT model + train_one_round (M2's code)")
    print("✓ Using REAL org_a/b/c.pt graphs (M1's data, via M2's Day 6 PR)")
    if max_flow_nodes is not None:
        print(f"⚠ flow_session nodes capped at {max_flow_nodes:,} per org for fast iteration —")
        print(f"⚠ remove --max-flow-nodes for final paper numbers on full ~169K-node graphs")

    print(f"\n  {'Org':<8} {'Nodes (no PSI)':>15} {'Nodes (PSI)':>13} "
          f"{'F1 (no PSI)':>12} {'F1 (PSI)':>10} {'Uplift':>8}")
    print(f"  {'-'*8} {'-'*15} {'-'*13} {'-'*12} {'-'*10} {'-'*8}")
    for org, r in results.items():
        print(
            f"  {org:<8} {r['nodes_without_psi']:>15} {r['nodes_with_psi']:>13} "
            f"{r['f1_without_psi']:>12.4f} {r['f1_with_psi']:>10.4f} {r['f1_uplift']:>+8.4f}"
        )

    print(f"\n  {'AVERAGE':<8} {'':>15} {'':>13} "
          f"{summary['f1_without_psi']:>12.4f} {summary['f1_with_psi']:>10.4f} "
          f"{summary['psi_uplift']:>+8.4f}")
    print("=" * 68)


def save_results(results: Dict[str, dict], summary: Dict[str, float], out_path: Path, max_flow_nodes) -> None:
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    existing["f1_with_psi"]    = summary["f1_with_psi"]
    existing["f1_without_psi"] = summary["f1_without_psi"]
    existing["psi_uplift"]     = summary["psi_uplift"]
    existing["f1_per_org"]     = results
    existing["f1_model_is_real"] = True   # FedShieldRGAT + train_one_round (M2's code)
    existing["f1_graph_is_real"] = True   # real org_a/b/c.pt (M1's data)
    existing["f1_flow_nodes_capped_at"] = max_flow_nodes  # None = full graph used

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\n  Saved → {out_path}")
    if max_flow_nodes is not None:
        print(f"  ⚠ flow_session nodes capped at {max_flow_nodes:,} — rerun without "
              f"--max-flow-nodes for final paper numbers")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure F1 with vs without PSI")
    parser.add_argument("--real", action="store_true",
                         help="Use real org_a/b/c.pt graphs (default if no flag given)")
    parser.add_argument("--simulate", action="store_true",
                         help="(Deprecated) no longer supported — real .pt files are required now")
    parser.add_argument("--max-flow-nodes", type=int, default=None,
                         help="Cap flow_session nodes per org for fast local iteration "
                              "(real graphs have ~169K nodes; e.g. --max-flow-nodes 2000)")
    parser.add_argument(
        "--out", type=Path,
        default=Path("eval/m5_privacy/results/psi_results.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.simulate:
        print("⚠ --simulate is deprecated now that real .pt files are available.")
        print("⚠ Running with --real instead. Use --max-flow-nodes to cap for speed.")

    results = measure_f1_uplift(max_flow_nodes=args.max_flow_nodes)
    summary = aggregate(results)

    print_report(results, summary, args.max_flow_nodes)
    save_results(results, summary, args.out, args.max_flow_nodes)


if __name__ == "__main__":
    main()