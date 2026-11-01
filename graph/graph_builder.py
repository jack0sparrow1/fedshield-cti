"""
Build heterogeneous CTI graphs from NF-ToN-IoT org partition CSVs (v2/v3).

Examples:
  python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --org A
  python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --format pyg --save
  python graph/graph_builder.py --dataset NF-ToN-IoT-v2 --format pyg --save

Key properties of the saved PyG graph:
  * ``maps_to`` (flow -> MITRE) is NOT a model-input edge (it leaks the label).
    Attack type is stored as ``flow_session.attack_type`` instead, and MITRE nodes
    are retained (feature-only, no edges) for schema completeness.
  * Rare destination ports are bucketed into a single ("other", protocol) service
    node so the service layer is comparable across orgs.
  * Reverse edges (``rev_*``) are emitted so flow nodes receive messages.
  * ``flow_session`` carries train/val/test boolean masks from the partition CSV's
    ``split`` column.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

try:
    import graph_schema as gs
except ImportError:  # pragma: no cover - package-style imports
    from . import graph_schema as gs

ATTACK_COL = gs.ATTACK_COL
IP_DST_COL = gs.IP_DST_COL
IP_SRC_COL = gs.IP_SRC_COL
LABEL_COL = gs.LABEL_COL
ORG_IDS = gs.ORG_IDS
SERVICE_FEATURE_COLS = gs.SERVICE_FEATURE_COLS
SERVICE_KEY_COLS = gs.SERVICE_KEY_COLS

# Service-port bucketing policy: keep well-known ports (<1024) and the most
# frequent ports; collapse everything else into an OTHER_PORT bucket per protocol.
WELL_KNOWN_PORT_MAX = 1024
TOP_PORTS_KEPT = 64
OTHER_PORT = -1
UNKNOWN_PROTOCOL = -1
SPLIT_NAMES = ("train", "val", "test")


def _clean_int(value: object, default: int = -1) -> int:
    if pd.isna(value):
        return default
    return int(value)


def mode_numeric(values: pd.Series) -> int:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return -1
    mode = values.mode()
    return int(mode.iloc[0] if not mode.empty else values.iloc[0])


def load_partition_csv(csv_path: Path, cfg: gs.DatasetConfig) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    cfg.validate_columns(df.columns)
    return df


# Service-port bucketing -------------------------------------------------------

def compute_port_keep_set(df: pd.DataFrame) -> set:
    counts = (
        pd.to_numeric(df["L4_DST_PORT"], errors="coerce").dropna().astype(int).value_counts()
    )
    well_known = {int(p) for p in counts.index if 0 <= int(p) < WELL_KNOWN_PORT_MAX}
    top = {int(p) for p in counts.head(TOP_PORTS_KEPT).index}
    return well_known | top


def _bucketed_ports(df: pd.DataFrame, keep_set: set) -> pd.Series:
    ports = pd.to_numeric(df["L4_DST_PORT"], errors="coerce").fillna(OTHER_PORT).astype(int)
    return ports.where(ports.isin(keep_set), OTHER_PORT)


def _protocols(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["PROTOCOL"], errors="coerce").fillna(OTHER_PORT).astype(int)


def service_key_list(df: pd.DataFrame, keep_set: set) -> List[Tuple[int, int]]:
    """Per-row bucketed service key (port, protocol)."""
    ports = _bucketed_ports(df, keep_set).tolist()
    protos = _protocols(df).tolist()
    return list(zip(ports, protos))


def build_service_table(df: pd.DataFrame, keep_set: set) -> pd.DataFrame:
    """One row per bucketed (port, protocol) with mode-aggregated L7_PROTO."""
    tmp = pd.DataFrame(
        {
            "port": _bucketed_ports(df, keep_set).to_numpy(),
            "protocol": _protocols(df).to_numpy(),
            "L7_PROTO": df["L7_PROTO"].to_numpy(),
        }
    )
    agg = (
        tmp.groupby(["port", "protocol"], dropna=False)["L7_PROTO"]
        .agg(mode_numeric)
        .reset_index()
    )
    return agg


# NetworkX builder (inspection / C1 visualization) -----------------------------

def add_ip_nodes(G: nx.MultiDiGraph, df: pd.DataFrame) -> None:
    in_deg = df[IP_DST_COL].value_counts().to_dict()
    out_deg = df[IP_SRC_COL].value_counts().to_dict()
    for ip in set(df[IP_SRC_COL]) | set(df[IP_DST_COL]):
        G.add_node(
            ("ip", ip),
            node_type="ip",
            in_degree=int(in_deg.get(ip, 0)),
            out_degree=int(out_deg.get(ip, 0)),
        )


def add_flow_nodes(G: nx.MultiDiGraph, df: pd.DataFrame, cfg: gs.DatasetConfig) -> None:
    has_split = "split" in df.columns
    for idx, row in df.iterrows():
        G.add_node(
            ("flow", idx),
            node_type="flow_session",
            features={col: row[col] for col in cfg.flow_feature_cols},
            label=int(row[LABEL_COL]),
            attack=str(row[ATTACK_COL]),
            attack_type=gs.attack_type_id(row[ATTACK_COL]),
            split=str(row["split"]) if has_split else "train",
        )


def add_service_nodes(G: nx.MultiDiGraph, service_table: pd.DataFrame) -> None:
    for _, row in service_table.iterrows():
        key = (int(row["port"]), int(row["protocol"]))
        G.add_node(
            ("svc", key),
            node_type="service",
            port=key[0],
            protocol=key[1],
            l7_proto=_clean_int(row["L7_PROTO"]),
        )


def add_mitre_nodes(G: nx.MultiDiGraph, df: pd.DataFrame) -> None:
    seen: Dict[str, str] = {}
    for attack in df[ATTACK_COL].unique():
        if gs.is_benign_attack(attack):
            continue
        technique_id, technique_name = gs.technique_for_attack(attack)
        seen[technique_id] = technique_name
    for technique_id, technique_name in seen.items():
        G.add_node(
            ("mitre", technique_id),
            node_type="mitre_technique",
            technique_id=technique_id,
            technique_name=technique_name,
            index=gs.MITRE_TECHNIQUE_INDEX.get(technique_id, -1),
        )


def add_edges(G: nx.MultiDiGraph, df: pd.DataFrame, keep_set: set) -> None:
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

    svc_keys = service_key_list(df, keep_set)
    for pos, (idx, row) in enumerate(df.iterrows()):
        src_ip = row[IP_SRC_COL]
        G.add_edge(("ip", src_ip), ("flow", idx), edge_type="generates")
        G.add_edge(("flow", idx), ("svc", svc_keys[pos]), edge_type="uses")
        # maps_to kept here for the conceptual C1 view only; it is intentionally
        # NOT emitted into the trainable PyG graph (label leak).
        if not gs.is_benign_attack(row[ATTACK_COL]):
            technique_id, _ = gs.technique_for_attack(row[ATTACK_COL])
            G.add_edge(("flow", idx), ("mitre", technique_id), edge_type="maps_to", aux=True)


def build_networkx_graph(csv_path: Path, cfg: gs.DatasetConfig) -> nx.MultiDiGraph:
    df = load_partition_csv(csv_path, cfg)
    keep_set = compute_port_keep_set(df)
    service_table = build_service_table(df, keep_set)

    G = nx.MultiDiGraph(dataset=cfg.name, source_csv=str(csv_path))
    print("  Adding IP nodes ...")
    add_ip_nodes(G, df)
    print("  Adding flow_session nodes ...")
    add_flow_nodes(G, df, cfg)
    print("  Adding service nodes ...")
    add_service_nodes(G, service_table)
    print("  Adding mitre_technique nodes ...")
    add_mitre_nodes(G, df)
    print("  Adding edges ...")
    add_edges(G, df, keep_set)
    return G


# PyG builder (trainable artifact) ---------------------------------------------

def _edge_index_from_pairs(pairs: List[Tuple[int, int]]):
    import torch

    if not pairs:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def _zscore(arr: np.ndarray) -> np.ndarray:
    """Per-column standardization; zero-variance columns left as-is (sd->1).

    The GAT message-passes from ip/service nodes into flow_session, so these
    node features must be on the same ~unit scale as the (already z-scored) flow
    features. Raw ip degrees (up to ~70k) and raw service ports (up to ~65k)
    otherwise blow up the logits and destabilize training. Stats are computed
    over all nodes of the type (ip/service nodes carry no train/val/test split
    and no per-node label, so there is no target leakage to guard against).
    """
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0)
    sd[sd == 0] = 1.0
    return ((arr - mu) / sd).astype(np.float32)


def build_pyg_heterodata(csv_path: Path, cfg: gs.DatasetConfig):
    """Build a leakage-free torch_geometric HeteroData from a partition CSV."""
    try:
        import torch
        from torch_geometric.data import HeteroData
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyG output requires torch and torch_geometric. Install torch_geometric "
            "or run with --format networkx."
        ) from exc

    df = load_partition_csv(csv_path, cfg)
    keep_set = compute_port_keep_set(df)

    data = HeteroData()
    data.dataset_name = cfg.name
    data.source_csv = str(csv_path)

    # ip nodes
    ip_values = pd.Index(
        pd.concat([df[IP_SRC_COL], df[IP_DST_COL]], ignore_index=True).dropna().unique()
    )
    ip_to_idx = {ip: idx for idx, ip in enumerate(ip_values)}
    in_deg = df[IP_DST_COL].value_counts().to_dict()
    out_deg = df[IP_SRC_COL].value_counts().to_dict()
    ip_features = np.array(
        [[float(in_deg.get(ip, 0)), float(out_deg.get(ip, 0))] for ip in ip_values],
        dtype=np.float64,
    ).reshape(-1, 2)
    # Degrees are heavy-tailed counts: log1p compresses the tail, then z-score.
    ip_features = _zscore(np.log1p(ip_features))
    data["ip"].x = torch.tensor(ip_features, dtype=torch.float32)

    # flow_session nodes: features, binary target, attack-type aux target, masks
    # Compute in float64 so huge v2 throughput values do not overflow to inf
    # before log1p compresses them; guard any residual inf/nan.
    flow_x = (
        df[list(cfg.flow_feature_cols)]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.float64)
    )
    flow_x = np.log1p(np.clip(flow_x, a_min=0, a_max=None))
    flow_x = np.nan_to_num(flow_x, nan=0.0, posinf=0.0, neginf=0.0)
    # Per-feature z-score using TRAIN rows only (no leakage); stabilizes GNN training.
    train_rows = (
        (df["split"] == "train").to_numpy() if "split" in df.columns else np.ones(len(df), bool)
    )
    ref = flow_x[train_rows] if train_rows.any() else flow_x
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0)
    sd[sd == 0] = 1.0
    flow_x = ((flow_x - mu) / sd).astype(np.float32)
    data["flow_session"].x = torch.tensor(flow_x, dtype=torch.float32)
    data["flow_session"].y = torch.tensor(
        df[LABEL_COL].astype("int64").to_numpy(), dtype=torch.long
    )
    data["flow_session"].attack_type = torch.tensor(
        df[ATTACK_COL].map(gs.attack_type_id).astype("int64").to_numpy(), dtype=torch.long
    )
    _attach_masks(data, df)

    # service nodes (bucketed)
    service_table = build_service_table(df, keep_set)
    service_to_idx = {
        (int(r["port"]), int(r["protocol"])): i for i, r in service_table.iterrows()
    }
    # port/protocol/L7_PROTO are identity-style integers (port can be -1 for the
    # "other" bucket, so log1p does not apply); standardize to keep the GAT inputs
    # on a sane scale. NOTE: treating port/protocol as continuous is a baseline
    # simplification — M2 should switch these to learned embeddings.
    service_features = service_table[["port", "protocol", "L7_PROTO"]].to_numpy(dtype=np.float64)
    service_features = (
        _zscore(service_features) if len(service_features) else service_features.astype(np.float32)
    )
    data["service"].x = torch.tensor(service_features, dtype=torch.float32)

    # mitre nodes (feature-only, no edges — schema completeness, not a model input)
    technique_ids: List[str] = []
    technique_names: List[str] = []
    seen = set()
    for attack in df[ATTACK_COL].unique():
        if gs.is_benign_attack(attack):
            continue
        tid, tname = gs.technique_for_attack(attack)
        if tid not in seen:
            seen.add(tid)
            technique_ids.append(tid)
            technique_names.append(tname)
    if technique_ids:
        data["mitre_technique"].x = torch.tensor(
            [[gs.MITRE_TECHNIQUE_INDEX.get(tid, -1)] for tid in technique_ids], dtype=torch.long
        )
    else:
        data["mitre_technique"].x = torch.empty((0, 1), dtype=torch.long)
    data["mitre_technique"].technique_id = technique_ids
    data["mitre_technique"].technique_name = technique_names

    # forward model edges
    comm_pairs = [
        (ip_to_idx[src], ip_to_idx[dst])
        for src, dst in df[[IP_SRC_COL, IP_DST_COL]].drop_duplicates().itertuples(index=False, name=None)
    ]
    comm_ei = _edge_index_from_pairs(comm_pairs)
    data["ip", "communicates_with", "ip"].edge_index = comm_ei

    gen_ei = _edge_index_from_pairs(
        [(ip_to_idx[src], i) for i, src in enumerate(df[IP_SRC_COL])]
    )
    data["ip", "generates", "flow_session"].edge_index = gen_ei

    svc_keys = service_key_list(df, keep_set)
    uses_ei = _edge_index_from_pairs(
        [(i, service_to_idx[key]) for i, key in enumerate(svc_keys)]
    )
    data["flow_session", "uses", "service"].edge_index = uses_ei

    # reverse edges so flow/service/ip nodes all receive messages (PyG rev_ naming)
    data["ip", "rev_communicates_with", "ip"].edge_index = comm_ei.flip(0)
    data["flow_session", "rev_generates", "ip"].edge_index = gen_ei.flip(0)
    data["service", "rev_uses", "flow_session"].edge_index = uses_ei.flip(0)

    return data


def _attach_masks(data, df: pd.DataFrame) -> None:
    import torch

    n = len(df)
    if "split" in df.columns:
        split = df["split"].astype(str).to_numpy()
    else:
        print("  WARNING: partition CSV has no 'split' column; marking all flows train.")
        split = np.array(["train"] * n)
    for name in SPLIT_NAMES:
        data["flow_session"][f"{name}_mask"] = torch.tensor(split == name, dtype=torch.bool)


# Split-isolated builder -------------------------------------------------------

def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flow_matrix(df: pd.DataFrame, cfg: gs.DatasetConfig) -> np.ndarray:
    """Raw log1p flow features for every row (scaling is applied later)."""
    flow_x = (
        df[list(cfg.flow_feature_cols)]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.float64)
    )
    flow_x = np.log1p(np.clip(flow_x, a_min=0, a_max=None))
    return np.nan_to_num(flow_x, nan=0.0, posinf=0.0, neginf=0.0)


def _fit_scaler(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"scaler input must be 2-D, got {arr.shape}")
    if arr.size == 0:
        return np.zeros(arr.shape[1], dtype=np.float64), np.ones(arr.shape[1], dtype=np.float64)
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return mu.astype(np.float64), sd.astype(np.float64)


def _apply_scaler(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    return ((arr - mu) / sd).astype(np.float32)


def _ip_log_degrees(df: pd.DataFrame) -> Tuple[List[str], np.ndarray]:
    """Sorted unique IPs and log1p(in_degree, out_degree) within ``df``."""
    if df.empty:
        return [], np.zeros((0, 2), dtype=np.float64)
    ips = set(df[IP_SRC_COL].dropna().astype(str)) | set(df[IP_DST_COL].dropna().astype(str))
    ip_values = sorted(ips)
    in_deg = df[IP_DST_COL].value_counts().to_dict()
    out_deg = df[IP_SRC_COL].value_counts().to_dict()
    raw = np.array(
        [[float(in_deg.get(ip, 0)), float(out_deg.get(ip, 0))] for ip in ip_values],
        dtype=np.float64,
    )
    return ip_values, np.log1p(raw)


def _service_vocabulary(train_df: pd.DataFrame) -> Tuple[set, pd.DataFrame, Dict[Tuple[int, int], np.ndarray]]:
    """Train-only service vocabulary; always includes an explicit unknown bucket."""
    keep_set = compute_port_keep_set(train_df)
    table = build_service_table(train_df, keep_set)
    keys = set(zip(table["port"].astype(int), table["protocol"].astype(int)))
    if (OTHER_PORT, UNKNOWN_PROTOCOL) not in keys:
        table = pd.concat(
            [
                table,
                pd.DataFrame(
                    [{"port": OTHER_PORT, "protocol": UNKNOWN_PROTOCOL, "L7_PROTO": -1}]
                ),
            ],
            ignore_index=True,
        )
    table = (
        table.drop_duplicates(subset=["port", "protocol"])
        .sort_values(["port", "protocol"])
        .reset_index(drop=True)
    )
    features = {
        (int(row.port), int(row.protocol)): np.array(
            [float(row.port), float(row.protocol), float(row.L7_PROTO)], dtype=np.float64
        )
        for row in table.itertuples(index=False)
    }
    return keep_set, table, features


def _map_service_keys(
    df: pd.DataFrame, keep_set: set, known_keys: set
) -> List[Tuple[int, int]]:
    """Map rows to train-vocabulary service keys; unseen keys -> unknown bucket."""
    ports = _bucketed_ports(df, keep_set).tolist()
    protos = _protocols(df).tolist()
    mapped: List[Tuple[int, int]] = []
    for port, protocol in zip(ports, protos):
        key = (int(port), int(protocol))
        if key in known_keys:
            mapped.append(key)
        elif (OTHER_PORT, int(protocol)) in known_keys:
            mapped.append((OTHER_PORT, int(protocol)))
        else:
            mapped.append((OTHER_PORT, UNKNOWN_PROTOCOL))
    return mapped


def fit_split_preprocessing(df: pd.DataFrame, cfg: gs.DatasetConfig) -> Dict:
    """Fit all split-isolated preprocessing statistics on the train split only."""
    if "split" not in df.columns:
        raise ValueError("split-isolated graph construction requires a 'split' column")
    train_mask = (df["split"] == "train").to_numpy()
    if not train_mask.any():
        raise ValueError("cannot fit preprocessing: train split is empty")
    train_df = df.loc[train_mask]

    flow_all = _flow_matrix(df, cfg)
    flow_mu, flow_sd = _fit_scaler(flow_all[train_mask])

    keep_set, service_table, service_by_key = _service_vocabulary(train_df)
    service_raw = np.array(list(service_by_key.values()), dtype=np.float64)
    service_mu, service_sd = _fit_scaler(service_raw)

    _, ip_log_train = _ip_log_degrees(train_df)
    ip_mu, ip_sd = _fit_scaler(ip_log_train)

    return {
        "fit_split": "train",
        "flow_all": flow_all,
        "flow_mu": flow_mu,
        "flow_sd": flow_sd,
        "keep_set": keep_set,
        "service_table": service_table,
        "service_by_key": service_by_key,
        "service_keys": set(service_by_key),
        "service_mu": service_mu,
        "service_sd": service_sd,
        "ip_mu": ip_mu,
        "ip_sd": ip_sd,
    }


def build_split_graph(df: pd.DataFrame, split: str, pre: Dict, cfg: gs.DatasetConfig):
    """Build one split-isolated HeteroData graph using train-fitted preprocessing."""
    import torch
    from torch_geometric.data import HeteroData

    part = df[df["split"] == split]
    flow_ids = part.index.to_numpy(dtype=np.int64)

    data = HeteroData()
    data.dataset_name = cfg.name
    data.split_name = split
    data.split_unit = "organization x Attack category (including Benign)"
    data.fit_split = "train"
    data.flow_id_policy = "stable source row index of the organization partition CSV"

    # flow_session nodes
    flow_x = _apply_scaler(pre["flow_all"][flow_ids], pre["flow_mu"], pre["flow_sd"])
    data["flow_session"].x = torch.tensor(flow_x, dtype=torch.float32)
    data["flow_session"].y = torch.tensor(
        part[LABEL_COL].astype("int64").to_numpy(), dtype=torch.long
    )
    data["flow_session"].attack_type = torch.tensor(
        part[ATTACK_COL].map(gs.attack_type_id).astype("int64").to_numpy(), dtype=torch.long
    )
    data["flow_session"].flow_id = torch.tensor(flow_ids, dtype=torch.long)
    _attach_masks(data, part)

    # ip nodes (local to this split; degree features use train-fitted scaler)
    ip_values, ip_log = _ip_log_degrees(part)
    ip_to_idx = {ip: idx for idx, ip in enumerate(ip_values)}
    if len(ip_values):
        ip_x = _apply_scaler(ip_log, pre["ip_mu"], pre["ip_sd"])
    else:
        ip_x = np.zeros((0, 2), dtype=np.float32)
    data["ip"].x = torch.tensor(ip_x, dtype=torch.float32)

    # service nodes (train-only vocabulary; unseen keys map to unknown bucket)
    mapped_keys = _map_service_keys(part, pre["keep_set"], pre["service_keys"])
    local_keys = sorted(set(mapped_keys) | {(OTHER_PORT, UNKNOWN_PROTOCOL)})
    service_idx = {key: idx for idx, key in enumerate(local_keys)}
    service_raw = np.array([pre["service_by_key"][key] for key in local_keys], dtype=np.float64)
    service_x = _apply_scaler(service_raw, pre["service_mu"], pre["service_sd"])
    data["service"].x = torch.tensor(service_x, dtype=torch.float32)

    # mitre_technique nodes: schema completeness only, no edges (label-derived aux)
    technique_ids: List[str] = []
    technique_names: List[str] = []
    seen = set()
    for attack in sorted(part[ATTACK_COL].astype(str).unique()):
        if gs.is_benign_attack(attack):
            continue
        tid, tname = gs.technique_for_attack(attack)
        if tid not in seen:
            seen.add(tid)
            technique_ids.append(tid)
            technique_names.append(tname)
    if technique_ids:
        data["mitre_technique"].x = torch.tensor(
            [[gs.MITRE_TECHNIQUE_INDEX.get(tid, -1)] for tid in technique_ids],
            dtype=torch.long,
        )
    else:
        data["mitre_technique"].x = torch.empty((0, 1), dtype=torch.long)
    data["mitre_technique"].technique_id = technique_ids
    data["mitre_technique"].technique_name = technique_names

    # forward edges
    comm_pairs: List[Tuple[int, int]] = []
    for src, dst in part[[IP_SRC_COL, IP_DST_COL]].drop_duplicates().itertuples(
        index=False, name=None
    ):
        if pd.isna(src) or pd.isna(dst):
            continue
        comm_pairs.append((ip_to_idx[str(src)], ip_to_idx[str(dst)]))
    comm_ei = _edge_index_from_pairs(comm_pairs)
    data["ip", "communicates_with", "ip"].edge_index = comm_ei

    gen_pairs: List[Tuple[int, int]] = []
    for local_idx, src in enumerate(part[IP_SRC_COL].tolist()):
        if pd.isna(src):
            continue
        gen_pairs.append((ip_to_idx[str(src)], local_idx))
    gen_ei = _edge_index_from_pairs(gen_pairs)
    data["ip", "generates", "flow_session"].edge_index = gen_ei

    uses_pairs = [(i, service_idx[key]) for i, key in enumerate(mapped_keys)]
    uses_ei = _edge_index_from_pairs(uses_pairs)
    data["flow_session", "uses", "service"].edge_index = uses_ei

    # reverse edges so flow/service/ip nodes all receive messages
    data["ip", "rev_communicates_with", "ip"].edge_index = comm_ei.flip(0)
    data["flow_session", "rev_generates", "ip"].edge_index = gen_ei.flip(0)
    data["service", "rev_uses", "flow_session"].edge_index = uses_ei.flip(0)

    return data


def _hash_value(digest, value) -> None:
    import torch

    if torch.is_tensor(value):
        digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(value, np.ndarray):
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, (list, tuple)):
        digest.update(repr(value).encode())
    else:
        digest.update(repr(value).encode())


def graph_fingerprint(data) -> str:
    """Stable SHA-256 over node/edge tensors and auxiliary attributes."""
    digest = hashlib.sha256()
    for node_type in sorted(data.node_types):
        digest.update(b"node:")
        digest.update(node_type.encode())
        store = data[node_type]
        for key in sorted(store.keys()):
            digest.update(b"key:")
            digest.update(key.encode())
            _hash_value(digest, store[key])
    for edge_type in sorted(data.edge_types, key=lambda x: tuple(x)):
        digest.update(b"edge:")
        digest.update(repr(edge_type).encode())
        store = data[edge_type]
        for key in sorted(store.keys()):
            digest.update(b"key:")
            digest.update(key.encode())
            _hash_value(digest, store[key])
    return digest.hexdigest()


def split_graph_stats(
    csv_path: Path, df: pd.DataFrame, graphs: Dict[str, object], pre: Dict, cfg: gs.DatasetConfig
) -> Dict:
    service_table = pre["service_table"]
    split_stats: Dict[str, Dict] = {}
    for split, graph in graphs.items():
        flow_store = graph["flow_session"]
        split_stats[split] = {
            "rows": int(flow_store.num_nodes),
            "nodes": {node_type: int(graph[node_type].num_nodes) for node_type in graph.node_types},
            "edges": {
                "|".join(edge_type): int(graph[edge_type].edge_index.shape[1])
                for edge_type in graph.edge_types
            },
            "flow_id_sha256": hashlib.sha256(
                flow_store.flow_id.cpu().numpy().tobytes()
            ).hexdigest(),
            "graph_sha256": graph_fingerprint(graph),
        }
    return {
        "dataset": cfg.name,
        "source_csv": str(csv_path),
        "source_csv_sha256": _file_sha256(csv_path),
        "fit_split": "train",
        "split_unit": "organization x Attack category (including Benign)",
        "split_protocol": "class_conditional_sequential_temporal",
        "flow_id_policy": "stable source row index of the organization partition CSV",
        "flow_feature_cols": list(cfg.flow_feature_cols),
        "flow_scaler": {
            "mean": [float(x) for x in pre["flow_mu"]],
            "std": [float(x) for x in pre["flow_sd"]],
        },
        "ip_scaler": {
            "mean": [float(x) for x in pre["ip_mu"]],
            "std": [float(x) for x in pre["ip_sd"]],
        },
        "service_scaler": {
            "mean": [float(x) for x in pre["service_mu"]],
            "std": [float(x) for x in pre["service_sd"]],
        },
        "port_keep_set": sorted(int(p) for p in pre["keep_set"]),
        "unknown_service_key": [OTHER_PORT, UNKNOWN_PROTOCOL],
        "service_vocabulary": [
            [int(row.port), int(row.protocol), int(row.L7_PROTO)]
            for row in service_table.itertuples(index=False)
        ],
        "splits": split_stats,
    }


def build_split_graphs(csv_path: Path, cfg: gs.DatasetConfig):
    """Build train/val/test graphs and their preprocessing manifest from one org CSV."""
    df = load_partition_csv(csv_path, cfg)
    if "split" not in df.columns:
        raise ValueError(
            f"{csv_path} has no 'split' column; run graph/org_partition.py --splits-only first"
        )
    df = df.reset_index(drop=True)
    pre = fit_split_preprocessing(df, cfg)
    graphs = {
        split: build_split_graph(df, split, pre, cfg) for split in SPLIT_NAMES
    }
    stats = split_graph_stats(csv_path, df, graphs, pre, cfg)
    return graphs, stats


def save_graph_stats(stats: dict, out_path: Path, org: str) -> None:
    """Merge one organization's stats into the shared graph_stats.json."""
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing.setdefault("dataset", stats["dataset"])
    existing.setdefault("fit_split", "train")
    existing.setdefault("split_unit", stats["split_unit"])
    existing.setdefault("split_protocol", stats.get("split_protocol"))
    existing.setdefault("flow_id_policy", stats["flow_id_policy"])
    existing.setdefault("organizations", {})[org] = stats
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"  Graph stats -> {out_path}")


# Validation and CLI -----------------------------------------------------------

def validate_and_print_networkx(G: nx.MultiDiGraph, org_id: str, cfg: gs.DatasetConfig) -> None:
    node_type_counts: Counter = Counter()
    label_counts: Counter = Counter()
    mitre_nodes: List[str] = []
    for _, attrs in G.nodes(data=True):
        nt = attrs.get("node_type", "unknown")
        node_type_counts[nt] += 1
        if nt == "flow_session":
            label_counts[attrs["label"]] += 1
        if nt == "mitre_technique":
            mitre_nodes.append(attrs["technique_id"])

    edge_type_counts: Counter = Counter()
    for _, _, attrs in G.edges(data=True):
        edge_type_counts[attrs.get("edge_type", "unknown")] += 1

    print(f"\n{cfg.name} Org {org_id} - nx.MultiDiGraph")
    print("  Nodes")
    print(f"    ip              : {node_type_counts['ip']:,}")
    print(
        f"    flow_session    : {node_type_counts['flow_session']:,}"
        f" (benign={label_counts[0]:,} / attack={label_counts[1]:,})"
    )
    print(f"    service         : {node_type_counts['service']:,}")
    print(f"    mitre_technique : {node_type_counts['mitre_technique']:,} {sorted(mitre_nodes)}")
    print("  Edges")
    for edge_type in ("communicates_with", "generates", "uses", "maps_to"):
        suffix = "  (aux/visualization only)" if edge_type == "maps_to" else ""
        print(f"    {edge_type:<22}: {edge_type_counts[edge_type]:,}{suffix}")
    print(f"  Total nodes : {G.number_of_nodes():,}")
    print(f"  Total edges : {G.number_of_edges():,}")


def validate_and_print_pyg(data, org_id: str, cfg: gs.DatasetConfig) -> None:
    print(f"\n{cfg.name} Org {org_id} - HeteroData")
    for node_type in data.node_types:
        node_data = data[node_type]
        x_shape = tuple(node_data.x.shape) if "x" in node_data else None
        print(f"  {node_type:<16} x={x_shape}")
        if node_type == "flow_session":
            labels = node_data.y.bincount(minlength=2)
            print(f"  {'':<16} benign={int(labels[0]):,} attack={int(labels[1]):,}")
            masks = {m: int(node_data[f"{m}_mask"].sum()) for m in SPLIT_NAMES}
            print(f"  {'':<16} masks={masks}  attack_type classes={int(node_data.attack_type.max()) + 1}")
    print("  Edges")
    has_maps_to = False
    for edge_type in data.edge_types:
        ei = data[edge_type].edge_index
        print(f"    {edge_type}: {ei.shape[1]:,}")
        if edge_type[1] == "maps_to":
            has_maps_to = True
    status = "LEAK!" if has_maps_to else "ok (no maps_to in model graph)"
    print(f"  Leakage check: {status}")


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
    parser = argparse.ArgumentParser(description="Build NF-ToN-IoT heterogeneous CTI graphs")
    parser.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    parser.add_argument(
        "--partition", default="attack_family", choices=("attack_family", "dirichlet")
    )
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    parser.add_argument("--org", choices=ORG_IDS, help="Build a single org; default builds all")
    parser.add_argument("--csv", type=Path, help="Build one graph from an explicit CSV path")
    parser.add_argument("--format", choices=("networkx", "pyg"), default="networkx")
    parser.add_argument("--save", action="store_true", help="Persist graph files")
    parser.add_argument("--output-dir", type=Path, help="Directory for saved graphs")
    parser.add_argument(
        "--split-mode",
        choices=("full", "isolated"),
        default="full",
        help=(
            "full = legacy single graph with masks; isolated = one graph per "
            "organization x split with train-only preprocessing (paper protocol)"
        ),
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        help="Path for graph_stats.json in isolated mode (default: <output-dir>/graph_stats.json)",
    )
    return parser.parse_args()


def build_one(csv_path: Path, output_format: str, cfg: gs.DatasetConfig):
    if output_format == "networkx":
        return build_networkx_graph(csv_path, cfg)
    if output_format == "pyg":
        return build_pyg_heterodata(csv_path, cfg)
    raise ValueError(f"Unsupported output format: {output_format}")


def _run_isolated(args, cfg, targets, output_dir: Path) -> None:
    if args.format != "pyg":
        raise ValueError("--split-mode isolated requires --format pyg")
    stats_path = args.stats_path or (output_dir / "graph_stats.json")
    for org_id, csv_path in targets:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Partition CSV not found: {csv_path}. Run graph/org_partition.py first."
            )
        print(f"\nBuilding split-isolated {cfg.name} Org {org_id} from {csv_path.name} ...")
        graphs, stats = build_split_graphs(csv_path, cfg)
        for split in SPLIT_NAMES:
            graph = graphs[split]
            validate_and_print_pyg(graph, f"{org_id}/{split}", cfg)
            if args.save:
                save_graph(graph, output_dir / f"org_{org_id.lower()}_{split}.pt", "pyg")
        if args.save:
            save_graph_stats(stats, stats_path, org_id)
        else:
            print(
                f"  (not saved) rows="
                + ", ".join(f"{s}={stats['splits'][s]['rows']}" for s in SPLIT_NAMES)
            )


def main() -> None:
    args = parse_args()
    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    partition_dir = cfg.partition_dir(args.data_dir).parent / f"{cfg.name}{suffix}"

    if args.csv:
        targets = [("custom", args.csv)]
    else:
        orgs = [args.org] if args.org else list(ORG_IDS)
        targets = [(org, partition_dir / f"org_{org.lower()}.csv") for org in orgs]

    output_dir = args.output_dir or (cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}")
    extension = "gpickle" if args.format == "networkx" else "pt"

    if args.split_mode == "isolated":
        _run_isolated(args, cfg, targets, output_dir)
        print("\nDone.")
        return

    for org_id, csv_path in targets:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Partition CSV not found: {csv_path}. Run graph/org_partition.py first."
            )
        print(f"\nBuilding {cfg.name} Org {org_id} from {csv_path.name} ...")
        graph = build_one(csv_path, args.format, cfg)
        if args.format == "networkx":
            validate_and_print_networkx(graph, org_id, cfg)
        else:
            validate_and_print_pyg(graph, org_id, cfg)
        if args.save:
            save_graph(graph, output_dir / f"org_{org_id.lower()}.{extension}", args.format)

    print("\nDone.")


if __name__ == "__main__":
    main()
