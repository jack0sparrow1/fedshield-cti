"""
Build heterogeneous CTI graphs from org partition CSVs.

Examples:
  python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --org A
  python graph/graph_builder.py --dataset NF-CICIDS2018-v2 --format networkx
  python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --format pyg --save

The default output is a NetworkX MultiDiGraph because it matches the current
requirements.txt. Use --format pyg when torch_geometric is installed and the
model handoff needs torch_geometric.data.HeteroData.
"""

from __future__ import annotations

import argparse
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

try:
    from graph_schema import (
        ATTACK_COL,
        DEFAULT_DATASET,
        IP_DST_COL,
        IP_SRC_COL,
        LABEL_COL,
        MITRE_TECHNIQUE_INDEX,
        SERVICE_FEATURE_COLS,
        SERVICE_KEY_COLS,
        default_data_dir,
        get_dataset_spec,
        get_flow_feature_cols,
        is_benign_attack,
        list_datasets,
        technique_for_attack,
        validate_columns,
    )
except ImportError:  # pragma: no cover - package-style imports
    from .graph_schema import (
        ATTACK_COL,
        DEFAULT_DATASET,
        IP_DST_COL,
        IP_SRC_COL,
        LABEL_COL,
        MITRE_TECHNIQUE_INDEX,
        SERVICE_FEATURE_COLS,
        SERVICE_KEY_COLS,
        default_data_dir,
        get_dataset_spec,
        get_flow_feature_cols,
        is_benign_attack,
        list_datasets,
        technique_for_attack,
        validate_columns,
    )


ORG_IDS = ("A", "B", "C")


def _clean_int(value: object, default: int = -1) -> int:
    if pd.isna(value):
        return default
    return int(value)


def service_key_from_values(values: Iterable[object]) -> Tuple[int, int]:
    port, protocol = values
    return _clean_int(port), _clean_int(protocol)


def mode_numeric(values: pd.Series) -> int:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return -1
    mode = values.mode()
    return int(mode.iloc[0] if not mode.empty else values.iloc[0])


def load_partition_csv(csv_path: Path, dataset_name: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    validate_columns(df.columns, dataset_name)
    return df


# NetworkX builder -------------------------------------------------------------

def add_ip_nodes(G: nx.MultiDiGraph, df: pd.DataFrame) -> None:
    in_deg = df[IP_DST_COL].value_counts().to_dict()
    out_deg = df[IP_SRC_COL].value_counts().to_dict()
    all_ips = set(df[IP_SRC_COL]) | set(df[IP_DST_COL])
    for ip in all_ips:
        G.add_node(
            ("ip", ip),
            node_type="ip",
            in_degree=int(in_deg.get(ip, 0)),
            out_degree=int(out_deg.get(ip, 0)),
        )


def add_flow_nodes(G: nx.MultiDiGraph, df: pd.DataFrame, dataset_name: str) -> None:
    flow_feature_cols = get_flow_feature_cols(dataset_name)
    for idx, row in df.iterrows():
        G.add_node(
            ("flow", idx),
            node_type="flow_session",
            features={col: row[col] for col in flow_feature_cols},
            label=int(row[LABEL_COL]),
            attack=str(row[ATTACK_COL]),
        )


def add_service_nodes(G: nx.MultiDiGraph, df: pd.DataFrame) -> None:
    l7_mode = (
        df.groupby(list(SERVICE_KEY_COLS), dropna=False)["L7_PROTO"]
        .agg(mode_numeric)
        .reset_index()
    )
    for _, row in l7_mode.iterrows():
        key = service_key_from_values(row[list(SERVICE_KEY_COLS)])
        G.add_node(
            ("svc", key),
            node_type="service",
            port=key[0],
            protocol=key[1],
            l7_proto=_clean_int(row["L7_PROTO"]),
        )


def add_mitre_nodes(G: nx.MultiDiGraph, df: pd.DataFrame, dataset_name: str) -> None:
    technique_ids = {}
    for attack in df[ATTACK_COL].unique():
        if is_benign_attack(attack):
            continue
        technique_id, technique_name = technique_for_attack(attack, dataset_name)
        technique_ids[technique_id] = technique_name

    for technique_id, technique_name in technique_ids.items():
        G.add_node(
            ("mitre", technique_id),
            node_type="mitre_technique",
            technique_id=technique_id,
            technique_name=technique_name,
            index=MITRE_TECHNIQUE_INDEX.get(technique_id, -1),
        )


def add_edges(G: nx.MultiDiGraph, df: pd.DataFrame, dataset_name: str) -> None:
    pair_durations: Dict[Tuple[object, object], List[float]] = defaultdict(list)
    for _, row in df.iterrows():
        pair_durations[(row[IP_SRC_COL], row[IP_DST_COL])].append(
            float(row["FLOW_DURATION_MILLISECONDS"])
        )

    for (src_ip, dst_ip), durations in pair_durations.items():
        G.add_edge(
            ("ip", src_ip),
            ("ip", dst_ip),
            edge_type="communicates_with",
            flow_count=len(durations),
            timestamp_delta=sum(durations) / len(durations),
        )

    for idx, row in df.iterrows():
        src_ip = row[IP_SRC_COL]
        svc_key = service_key_from_values(row[list(SERVICE_KEY_COLS)])
        attack = row[ATTACK_COL]

        G.add_edge(("ip", src_ip), ("flow", idx), edge_type="generates")
        G.add_edge(("flow", idx), ("svc", svc_key), edge_type="uses")

        if not is_benign_attack(attack):
            technique_id, _ = technique_for_attack(attack, dataset_name)
            G.add_edge(
                ("flow", idx),
                ("mitre", technique_id),
                edge_type="maps_to",
            )


def build_networkx_graph(csv_path: Path, dataset_name: str) -> nx.MultiDiGraph:
    df = load_partition_csv(csv_path, dataset_name)

    G = nx.MultiDiGraph(dataset=dataset_name, source_csv=str(csv_path))
    print("  Adding IP nodes ...")
    add_ip_nodes(G, df)
    print("  Adding flow_session nodes ...")
    add_flow_nodes(G, df, dataset_name)
    print("  Adding service nodes ...")
    add_service_nodes(G, df)
    print("  Adding mitre_technique nodes ...")
    add_mitre_nodes(G, df, dataset_name)
    print("  Adding edges ...")
    add_edges(G, df, dataset_name)
    return G


# PyG builder ------------------------------------------------------------------

def _edge_index_from_pairs(pairs: List[Tuple[int, int]]):
    import torch

    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def build_pyg_heterodata(csv_path: Path, dataset_name: str):
    """Build torch_geometric.data.HeteroData for the selected partition CSV."""
    try:
        import torch
        from torch_geometric.data import HeteroData
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyG output requires torch and torch_geometric. Install torch_geometric "
            "or run with --format networkx."
        ) from exc

    df = load_partition_csv(csv_path, dataset_name)
    flow_feature_cols = get_flow_feature_cols(dataset_name)

    data = HeteroData()
    data.dataset_name = dataset_name
    data.source_csv = str(csv_path)

    ip_values = pd.Index(
        pd.concat([df[IP_SRC_COL], df[IP_DST_COL]], ignore_index=True).dropna().unique()
    )
    ip_to_idx = {ip: idx for idx, ip in enumerate(ip_values)}
    in_deg = df[IP_DST_COL].value_counts().to_dict()
    out_deg = df[IP_SRC_COL].value_counts().to_dict()
    ip_features = [
        [float(in_deg.get(ip, 0)), float(out_deg.get(ip, 0))]
        for ip in ip_values
    ]
    data["ip"].x = torch.tensor(ip_features, dtype=torch.float32)

    flow_x = (
        df[flow_feature_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.float32)
    )
    flow_x = np.log1p(np.clip(flow_x, a_min=0, a_max=None))
    data["flow_session"].x = torch.tensor(flow_x, dtype=torch.float32)
    data["flow_session"].y = torch.tensor(
        df[LABEL_COL].astype("int64").to_numpy(),
        dtype=torch.long,
    )

    service_df = (
        df.groupby(list(SERVICE_KEY_COLS), dropna=False)["L7_PROTO"]
        .agg(mode_numeric)
        .reset_index()
    )
    service_keys = [
        service_key_from_values(row)
        for row in service_df[list(SERVICE_KEY_COLS)].itertuples(index=False, name=None)
    ]
    service_to_idx = {key: idx for idx, key in enumerate(service_keys)}
    service_features = service_df[SERVICE_FEATURE_COLS].fillna(-1).to_numpy(dtype=np.float32)
    data["service"].x = torch.tensor(service_features, dtype=torch.float32)

    technique_ids: List[str] = []
    technique_names: Dict[str, str] = {}
    for attack in df[ATTACK_COL].unique():
        if is_benign_attack(attack):
            continue
        technique_id, technique_name = technique_for_attack(attack, dataset_name)
        if technique_id not in technique_names:
            technique_ids.append(technique_id)
            technique_names[technique_id] = technique_name

    technique_to_idx = {technique_id: idx for idx, technique_id in enumerate(technique_ids)}
    mitre_features = [
        [MITRE_TECHNIQUE_INDEX.get(technique_id, -1)]
        for technique_id in technique_ids
    ]
    if mitre_features:
        data["mitre_technique"].x = torch.tensor(mitre_features, dtype=torch.long)
    else:
        data["mitre_technique"].x = torch.empty((0, 1), dtype=torch.long)
    data["mitre_technique"].technique_id = technique_ids
    data["mitre_technique"].technique_name = [
        technique_names[technique_id] for technique_id in technique_ids
    ]

    ip_pairs = [
        (ip_to_idx[src], ip_to_idx[dst])
        for src, dst in df[[IP_SRC_COL, IP_DST_COL]].drop_duplicates().itertuples(index=False, name=None)
    ]
    data["ip", "communicates_with", "ip"].edge_index = _edge_index_from_pairs(ip_pairs)

    flow_indices = list(range(len(df)))
    generates_pairs = [
        (ip_to_idx[src], idx)
        for idx, src in enumerate(df[IP_SRC_COL])
    ]
    data["ip", "generates", "flow_session"].edge_index = _edge_index_from_pairs(
        generates_pairs
    )

    service_pairs = [
        (idx, service_to_idx[service_key_from_values(values)])
        for idx, values in enumerate(
            df[list(SERVICE_KEY_COLS)].itertuples(index=False, name=None)
        )
    ]
    data["flow_session", "uses", "service"].edge_index = _edge_index_from_pairs(
        service_pairs
    )

    maps_to_pairs = []
    for idx, attack in zip(flow_indices, df[ATTACK_COL]):
        if is_benign_attack(attack):
            continue
        technique_id, _ = technique_for_attack(attack, dataset_name)
        maps_to_pairs.append((idx, technique_to_idx[technique_id]))
    data["flow_session", "maps_to", "mitre_technique"].edge_index = _edge_index_from_pairs(
        maps_to_pairs
    )

    return data


# Validation and CLI -----------------------------------------------------------

def validate_and_print_networkx(G: nx.MultiDiGraph, org_id: str, dataset_name: str) -> None:
    node_type_counts: Counter = Counter()
    label_counts: Counter = Counter()
    mitre_nodes: List[str] = []

    for _, attrs in G.nodes(data=True):
        node_type = attrs.get("node_type", "unknown")
        node_type_counts[node_type] += 1
        if node_type == "flow_session":
            label_counts[attrs["label"]] += 1
        if node_type == "mitre_technique":
            mitre_nodes.append(attrs["technique_id"])

    edge_type_counts: Counter = Counter()
    for _, _, attrs in G.edges(data=True):
        edge_type_counts[attrs.get("edge_type", "unknown")] += 1

    print(f"\n{dataset_name} Org {org_id} - nx.MultiDiGraph")
    print("  Nodes")
    print(f"    ip              : {node_type_counts['ip']:,}")
    print(
        f"    flow_session    : {node_type_counts['flow_session']:,}"
        f" (benign={label_counts[0]:,} / attack={label_counts[1]:,})"
    )
    print(f"    service         : {node_type_counts['service']:,}")
    print(
        f"    mitre_technique : {node_type_counts['mitre_technique']:,}"
        f" {sorted(mitre_nodes)}"
    )
    print("  Edges")
    for edge_type in ("communicates_with", "generates", "uses", "maps_to"):
        print(f"    {edge_type:<22}: {edge_type_counts[edge_type]:,}")
    print(f"  Total nodes : {G.number_of_nodes():,}")
    print(f"  Total edges : {G.number_of_edges():,}")


def validate_and_print_pyg(data, org_id: str, dataset_name: str) -> None:
    print(f"\n{dataset_name} Org {org_id} - HeteroData")
    for node_type in data.node_types:
        node_data = data[node_type]
        x_shape = tuple(node_data.x.shape) if "x" in node_data else None
        print(f"  {node_type:<16} x={x_shape}")
        if node_type == "flow_session":
            labels = node_data.y.bincount(minlength=2)
            print(f"  {'':<16} benign={int(labels[0]):,} attack={int(labels[1]):,}")
    for edge_type in data.edge_types:
        edge_index = data[edge_type].edge_index
        print(f"  {edge_type}: {edge_index.shape[1]:,} edges")


def partition_csv_path(data_dir: Path, dataset_name: str, org_id: str) -> Path:
    return data_dir / "partitions" / dataset_name / f"org_{org_id.lower()}.csv"


def save_graph(graph, output_path: Path, output_format: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "networkx":
        with output_path.open("wb") as handle:
            pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)
    elif output_format == "pyg":
        import torch

        torch.save(graph, output_path)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported output format: {output_format}")
    print(f"  Saved -> {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build heterogeneous CTI graphs")
    parser.add_argument("--dataset", choices=list_datasets(), default=DEFAULT_DATASET)
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--org", choices=ORG_IDS, help="Build a single org; default builds all")
    parser.add_argument("--csv", type=Path, help="Build one graph from an explicit CSV path")
    parser.add_argument(
        "--format",
        choices=("networkx", "pyg"),
        default="networkx",
        help="Output graph representation",
    )
    parser.add_argument("--save", action="store_true", help="Persist graph files")
    parser.add_argument("--output-dir", type=Path, help="Directory for saved graphs")
    return parser.parse_args()


def build_one(csv_path: Path, dataset_name: str, output_format: str):
    if output_format == "networkx":
        return build_networkx_graph(csv_path, dataset_name)
    if output_format == "pyg":
        return build_pyg_heterodata(csv_path, dataset_name)
    raise ValueError(f"Unsupported output format: {output_format}")


def main() -> None:
    args = parse_args()
    get_dataset_spec(args.dataset)

    if args.csv:
        targets = [("custom", args.csv)]
    else:
        orgs = [args.org] if args.org else list(ORG_IDS)
        targets = [
            (org, partition_csv_path(args.data_dir, args.dataset, org))
            for org in orgs
        ]

    output_dir = args.output_dir or args.data_dir / "graphs" / args.dataset
    extension = "gpickle" if args.format == "networkx" else "pt"

    for org_id, csv_path in targets:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Partition CSV not found: {csv_path}. "
                f"Run org_partition.py --dataset {args.dataset} first."
            )

        print(f"\nBuilding {args.dataset} Org {org_id} from {csv_path.name} ...")
        graph = build_one(csv_path, args.dataset, args.format)

        if args.format == "networkx":
            validate_and_print_networkx(graph, org_id, args.dataset)
        else:
            validate_and_print_pyg(graph, org_id, args.dataset)

        if args.save:
            output_path = output_dir / f"org_{org_id.lower()}.{extension}"
            save_graph(graph, output_path, args.format)

    print("\nDone.")


if __name__ == "__main__":
    main()
