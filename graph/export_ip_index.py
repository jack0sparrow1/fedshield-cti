"""
Export the ip-node index -> real-IP mapping for PSI (FedShield-CTI C2 / M5).

The saved HeteroData graphs store ``ip`` node identity *positionally only*: node
``i`` is row ``i`` of ``ip.x`` (z-scored log degree), with no IP string attached.
The IP->index map is built in graph_builder (``ip_to_idx``) and discarded after
the graph is written. Running PSI over the positional indices therefore finds a
spurious ~100% overlap (every org numbers its IPs 0..N-1), masking the real
shared-indicator signal.

This tool reproduces graph_builder's *exact* ``ip_values`` construction from the
partition CSV (``pd.concat([src, dst]).dropna().unique()`` -> order of first
appearance) and writes one side-car per org:

    data/graphs/<dataset><suffix>/org_<x>.ip_index.json

The CSV and the .pt graphs are left untouched (this is purely additive). The
exported ``ip_address[i]`` is the real IP for ip node index ``i``, aligned to the
``ip.x`` rows -- verified here by asserting len(ip_values) == ip.x.shape[0].

PSI usage:
    m = json.load(open("org_a.ip_index.json"))
    ips = set(m["ip_address"])                       # private set for PSI
    idx_to_ip = m["ip_address"]                       # node index -> IP
    ip_to_idx = {ip: i for i, ip in enumerate(m["ip_address"])}  # IP -> node index

Examples:
    python graph/export_ip_index.py                  # primary v3, orgs A/B/C
    python graph/export_ip_index.py --partition dirichlet --dirichlet-alpha 0.3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "graph"))

import graph_schema as gs  # noqa: E402

IP_SRC_COL = gs.IP_SRC_COL
IP_DST_COL = gs.IP_DST_COL


def ip_values_from_csv(csv_path: Path) -> pd.Index:
    """Reproduce graph_builder.build_pyg_heterodata's ip_values exactly."""
    df = pd.read_csv(csv_path, usecols=[IP_SRC_COL, IP_DST_COL], dtype=str)
    return pd.Index(
        pd.concat([df[IP_SRC_COL], df[IP_DST_COL]], ignore_index=True).dropna().unique()
    )


def _ip_x_rows(graph_path: Path) -> int | None:
    """Number of ip nodes in the saved graph, for the alignment assertion."""
    try:
        import torch
    except ModuleNotFoundError:
        return None
    if not graph_path.exists():
        return None
    data = torch.load(graph_path, weights_only=False)
    return int(data["ip"].x.shape[0])


def export_one(csv_path: Path, graph_path: Path, out_path: Path, dataset: str, org: str) -> dict:
    ip_values = ip_values_from_csv(csv_path)
    ip_list = [str(v) for v in ip_values]

    n_graph = _ip_x_rows(graph_path)
    if n_graph is not None and n_graph != len(ip_list):
        raise RuntimeError(
            f"Alignment check FAILED for org {org}: CSV yields {len(ip_list)} IPs but "
            f"{graph_path.name} has {n_graph} ip nodes. The side-car would not align "
            f"to ip.x -- was the graph built from a different CSV?"
        )

    payload = {
        "dataset": dataset,
        "org": org,
        "source_csv": str(csv_path),
        "num_ip_nodes": len(ip_list),
        "aligned_to": "ip.x rows (index i == ip_address[i])",
        "verified_against_graph": graph_path.name if n_graph is not None else None,
        "construction": "pd.concat([IPV4_SRC_ADDR, IPV4_DST_ADDR]).dropna().unique()",
        "ip_address": ip_list,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export ip index->IP side-car for PSI")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)

    part_dir = cfg.partition_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not part_dir.exists():
        raise FileNotFoundError(f"Partition CSV dir not found: {part_dir}")
    graph_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting ip index->IP side-cars for {cfg.name} [{args.partition}{suffix}]")
    print(f"  CSVs   : {part_dir}")
    print(f"  out    : {graph_dir}/org_*.ip_index.json")

    sets = {}
    for org in gs.ORG_IDS:
        csv_path = part_dir / f"org_{org.lower()}.csv"
        graph_path = graph_dir / f"org_{org.lower()}.pt"
        out_path = graph_dir / f"org_{org.lower()}.ip_index.json"
        payload = export_one(csv_path, graph_path, out_path, cfg.name, org)
        sets[org] = set(payload["ip_address"])
        chk = "verified" if payload["verified_against_graph"] else "graph not loaded"
        print(f"  org {org}: {payload['num_ip_nodes']} IPs -> {out_path.name} ({chk})")

    if len(sets) > 1:
        print("\n  real-IP overlap (sanity):")
        orgs = list(sets)
        for i in range(len(orgs)):
            for j in range(i + 1, len(orgs)):
                a, b = orgs[i], orgs[j]
                print(f"    org_{a} n org_{b}: {len(sets[a] & sets[b])} shared")
        common = set.intersection(*sets.values())
        print(f"    all {len(orgs)} orgs   : {len(common)} shared")


if __name__ == "__main__":
    main()
