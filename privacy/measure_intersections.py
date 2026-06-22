"""
measure_intersections.py — REAL cross-org PSI intersection sizes.

Only ``ip`` nodes have a cross-org-meaningful identity (real IP string, via M1's
``org_x.ip_index.json`` sidecar). ``flow_session`` / ``service`` / ``mitre`` are
org-local positional, so PSI over them produces a spurious ~100% overlap — they
are deliberately NOT counted here. This measures the real IP-indicator overlap
across all 3 org pairs using the same Bloom-filter PSI as the live protocol, and
writes it to ``eval/m5_privacy/results/psi_results.json``.

Usage
-----
    python -m privacy.measure_intersections                # real .pt graphs (default)
    python -m privacy.measure_intersections --simulate     # legacy toy graphs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

from privacy.psi import BLOOM_PARAMS, ROUND_SALT, compute_intersection, hash_nodes
from privacy.real_identity import (
    DEFAULT_DATASET,
    psi_node_ids,
    resolve_graph_dir,
    shared_ips_from_node_ids,
)

ORGS = ("A", "B", "C")
PAIRS = [("A", "B"), ("A", "C"), ("B", "C")]


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# Real-graph path (default)
# ---------------------------------------------------------------------------

def real_ip_id_sets(dataset: str, graph_dir) -> Dict[str, List[str]]:
    return {org: psi_node_ids(None, org, dataset, graph_dir) for org in ORGS}


def measure_pairwise(org_x: str, org_y: str, ids: Dict[str, List[str]]) -> dict:
    """Symmetric Bloom-filter PSI between two orgs over real IP ids."""
    bloom_x = hash_nodes(ids[org_x], params=BLOOM_PARAMS, salt=ROUND_SALT)
    bloom_y = hash_nodes(ids[org_y], params=BLOOM_PARAMS, salt=ROUND_SALT)

    x_sees_y = compute_intersection(ids[org_x], bloom_y, params=BLOOM_PARAMS, salt=ROUND_SALT)
    y_sees_x = compute_intersection(ids[org_y], bloom_x, params=BLOOM_PARAMS, salt=ROUND_SALT)
    shared = shared_ips_from_node_ids(x_sees_y | y_sees_x)

    set_x = shared_ips_from_node_ids(ids[org_x])
    set_y = shared_ips_from_node_ids(ids[org_y])

    return {
        "pair": f"org_{org_x.lower()}_{org_y.lower()}",
        "node_type": "ip",
        "total_shared": len(shared),
        f"org_{org_x.lower()}_total": len(set_x),
        f"org_{org_y.lower()}_total": len(set_y),
        f"overlap_org_{org_x.lower()}": round(len(shared) / len(set_x) * 100, 1) if set_x else 0.0,
        f"overlap_org_{org_y.lower()}": round(len(shared) / len(set_y) * 100, 1) if set_y else 0.0,
        "jaccard": round(jaccard(set_x, set_y), 4),
        "shared_sample": sorted(shared)[:10],
    }


def run_real(dataset: str, graph_dir) -> Tuple[List[dict], Dict[str, int], dict]:
    ids = real_ip_id_sets(dataset, graph_dir)
    detail = [measure_pairwise(x, y, ids) for x, y in PAIRS]
    sizes = {m["pair"]: m["total_shared"] for m in detail}

    sets = {org: shared_ips_from_node_ids(ids[org]) for org in ORGS}
    all3 = sets["A"] & sets["B"] & sets["C"]
    summary = {
        "all_three_shared": len(all3),
        "node_type": "ip (real IP indicators; other node types are org-local)",
        "dataset": dataset,
    }
    return detail, sizes, summary


# ---------------------------------------------------------------------------
# Legacy simulated path (kept for the toy end-to-end demo / unit sanity)
# ---------------------------------------------------------------------------

def run_simulated() -> Tuple[List[dict], Dict[str, int], dict]:
    from privacy.integrate_psi import build_simulated_graphs, extract_node_ids  # lazy

    graphs = build_simulated_graphs()
    ids = {org_name[-1].upper(): extract_node_ids(g) for org_name, g in graphs.items()}
    detail, sizes = [], {}
    for x, y in PAIRS:
        bloom_y = hash_nodes(ids[y], params=BLOOM_PARAMS, salt=ROUND_SALT)
        bloom_x = hash_nodes(ids[x], params=BLOOM_PARAMS, salt=ROUND_SALT)
        shared = compute_intersection(ids[x], bloom_y, params=BLOOM_PARAMS, salt=ROUND_SALT) | \
            compute_intersection(ids[y], bloom_x, params=BLOOM_PARAMS, salt=ROUND_SALT)
        pair = f"org_{x.lower()}_{y.lower()}"
        sizes[pair] = len(shared)
        detail.append({"pair": pair, "total_shared": len(shared), "shared_sample": sorted(shared)[:10]})
    return detail, sizes, {"node_type": "ALL (toy graph — positional ids)", "dataset": "simulated"}


# ---------------------------------------------------------------------------
# Reporting + save
# ---------------------------------------------------------------------------

def print_report(detail: List[dict], summary: dict) -> None:
    print("\n" + "=" * 64)
    print("PSI Intersection Sizes — FedShield-CTI (real IP indicators)")
    print("=" * 64)
    for m in detail:
        print(f"\n  {m['pair']}  shared={m['total_shared']}"
              + (f"  jaccard={m.get('jaccard')}" if 'jaccard' in m else ""))
        if m.get("shared_sample"):
            print(f"    e.g. {m['shared_sample'][:5]}")
    if "all_three_shared" in summary:
        print(f"\n  shared by ALL three orgs: {summary['all_three_shared']}")
    print("=" * 64)


def save_results(detail: List[dict], sizes: Dict[str, int], summary: dict, out_path: Path) -> None:
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    existing["intersection_sizes"] = sizes
    existing["intersection_detail"] = detail
    existing["intersection_summary"] = summary
    existing.setdefault("f1_with_psi", None)
    existing.setdefault("f1_without_psi", None)
    existing.setdefault("psi_uplift", None)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\n  Updated → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure real cross-org PSI intersection sizes")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--graph-dir", type=Path, default=None,
                   help="Override data/graphs/<dataset> location")
    p.add_argument("--simulate", action="store_true", help="Use legacy toy graphs")
    p.add_argument("--out", type=Path, default=Path("eval/m5_privacy/results/psi_results.json"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.simulate:
        detail, sizes, summary = run_simulated()
    else:
        graph_dir = resolve_graph_dir(args.dataset, args.graph_dir)
        print(f"Loading real IP indicators from {graph_dir}")
        detail, sizes, summary = run_real(args.dataset, graph_dir)
    print_report(detail, summary)
    save_results(detail, sizes, summary, args.out)
    print("\n✓ Intersection measurement complete")


if __name__ == "__main__":
    main()
