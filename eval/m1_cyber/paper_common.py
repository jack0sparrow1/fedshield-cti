"""
Shared evaluation harness for the FedShield-CTI paper campaign.

This module owns the frozen protocol constants, seed-specific matched
initialization, split-graph loading, metric definitions, and the two training
algorithms used by the paper:

  * local-only: 90 continuous full-batch epochs with one persistent Adam per
    organization;
  * FedAvg: 30 rounds x 3 local epochs with a fresh Adam per client per round.

Both arms use the same seed-specific initial state, data, model, loss, and Adam
hyperparameters. The optimizer-state lifecycle difference is intentional and is
documented in ``paper/PROTOCOL.md``.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = REPO_ROOT / "graph"
EVAL_DIR = REPO_ROOT / "eval" / "m1_cyber"
for _path in (GRAPH_DIR, EVAL_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import graph_schema as gs  # noqa: E402

PROTOCOL_VERSION = "paper-finalization-v1"
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")

HIDDEN = 64
HEADS = 4
DROPOUT = 0.5
LR = 0.005
WEIGHT_DECAY = 5e-4

LOCAL_ONLY_EPOCHS = 90
FEDAVG_ROUNDS = 30
FEDAVG_LOCAL_EPOCHS = 3

MODEL_DESCRIPTION = "HeteroGATv2 (to_hetero, 2 layers)"
MODEL_NODE_TYPES = ("ip", "flow_session", "service")


# Seeding / hashing -----------------------------------------------------------

def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_dict_hash(state: Dict[str, "object"]) -> str:
    """Stable SHA-256 over parameter names, shapes, dtypes, and bytes."""
    import torch

    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        digest.update(key.encode("utf-8"))
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(tensor.numpy().tobytes())
        else:
            digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def graph_hash(data) -> str:
    """Stable SHA-256 over a HeteroData graph's node/edge tensors."""
    digest = hashlib.sha256()
    for node_type in sorted(data.node_types):
        digest.update(b"node:" + node_type.encode("utf-8"))
        store = data[node_type]
        for key in sorted(store.keys()):
            digest.update(b"key:" + key.encode("utf-8"))
            value = store[key]
            if hasattr(value, "detach"):
                tensor = value.detach().cpu().contiguous()
                digest.update(str(tuple(tensor.shape)).encode("utf-8"))
                digest.update(str(tensor.dtype).encode("utf-8"))
                digest.update(tensor.numpy().tobytes())
            else:
                digest.update(repr(value).encode("utf-8"))
    for edge_type in sorted(data.edge_types, key=lambda x: tuple(x)):
        digest.update(b"edge:" + repr(edge_type).encode("utf-8"))
        store = data[edge_type]
        for key in sorted(store.keys()):
            digest.update(b"key:" + key.encode("utf-8"))
            value = store[key]
            if hasattr(value, "detach"):
                tensor = value.detach().cpu().contiguous()
                digest.update(str(tuple(tensor.shape)).encode("utf-8"))
                digest.update(str(tensor.dtype).encode("utf-8"))
                digest.update(tensor.numpy().tobytes())
            else:
                digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


# Canonical model initialization ---------------------------------------------

def canonical_dummy_data():
    """Schema-only HeteroData with one node per type and one edge per relation.

    The graph builder drops ``mitre_technique`` before message passing, so the
    model metadata has exactly three node types and six edge types. This dummy
    graph materializes every lazy GATv2 parameter without reading real data,
    which makes the seed-specific initial state independent of organization.
    """
    import torch
    from torch_geometric.data import HeteroData

    data = HeteroData()
    data["ip"].x = torch.zeros((1, 2), dtype=torch.float32)
    data["flow_session"].x = torch.zeros(
        (1, len(gs.get_config().flow_feature_cols)), dtype=torch.float32
    )
    data["service"].x = torch.zeros((1, 3), dtype=torch.float32)

    edge_types = [
        ("ip", "communicates_with", "ip"),
        ("ip", "generates", "flow_session"),
        ("flow_session", "uses", "service"),
        ("ip", "rev_communicates_with", "ip"),
        ("flow_session", "rev_generates", "ip"),
        ("service", "rev_uses", "flow_session"),
    ]
    for edge_type in edge_types:
        data[edge_type].edge_index = torch.tensor([[0], [0]], dtype=torch.long)
    return data


def build_model_for_metadata(metadata, hidden: int = HIDDEN, heads: int = HEADS, dropout: float = DROPOUT):
    import baseline_eval as base

    return base.build_model(metadata, hidden, heads, dropout)


def model_metadata(data):
    """Return the model-visible (node_types, edge_types) for a graph.

    The graph builder keeps ``mitre_technique`` for schema completeness, but
    those nodes are not part of message passing and must not appear in
    ``to_hetero`` metadata.
    """
    node_types = [nt for nt in data.node_types if nt in MODEL_NODE_TYPES]
    node_set = set(node_types)
    edge_types = [
        et
        for et in data.edge_types
        if et[0] in node_set and et[2] in node_set
    ]
    return node_types, edge_types


def make_initial_state(
    seed: int,
    hidden: int = HIDDEN,
    heads: int = HEADS,
    dropout: float = DROPOUT,
    device: str = "cpu",
):
    """Create one seed-specific state dict shared by both paper arms.

    Returns ``(state_dict, hash, parameter_count, metadata)``. The state is
    materialized with a canonical schema-only forward pass, so it does not
    depend on any organization's graph or data.
    """
    import torch

    set_seed(seed)
    dummy = canonical_dummy_data().to(device)
    metadata = dummy.metadata()
    model = build_model_for_metadata(metadata, hidden, heads, dropout).to(device)
    model.eval()
    with torch.no_grad():
        model(dummy.x_dict, dummy.edge_index_dict)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    count = sum(p.numel() for p in model.parameters())
    return state, state_dict_hash(state), int(count), metadata


def materialize_and_load(model, data, state: Dict[str, "object"]):
    """Materialize lazy parameters with a no-dropout forward, then load ``state``."""
    import torch

    model.eval()
    with torch.no_grad():
        model(data.x_dict, data.edge_index_dict)
    model.load_state_dict(state)
    return model


def parameter_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# Graph loading ---------------------------------------------------------------

def split_graph_path(graph_dir: Path, org: str, split: str) -> Path:
    return Path(graph_dir) / f"org_{org.lower()}_{split}.pt"


def load_split_graph(graph_dir: Path, org: str, split: str, device: str = "cpu"):
    import torch

    path = split_graph_path(graph_dir, org, split)
    if not path.exists():
        raise FileNotFoundError(
            f"Split graph not found: {path}. Build with graph/graph_builder.py --split-mode isolated."
        )
    data = torch.load(path, weights_only=False)
    if "mitre_technique" in data.node_types:
        del data["mitre_technique"]
    data = data.to(device)
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split: {split}")
    return data


def load_all_split_graphs(graph_dir: Path, device: str = "cpu") -> Dict[str, Dict[str, object]]:
    return {
        org: {split: load_split_graph(graph_dir, org, split, device) for split in SPLIT_NAMES}
        for org in gs.ORG_IDS
    }


# Metrics ---------------------------------------------------------------------

def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    both = len(np.unique(y_true)) > 1
    return {
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)) if both else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "n": int(len(y_true)),
        "benign_n": int((y_true == 0).sum()),
        "attack_n": int((y_true == 1).sum()),
    }


def metrics_from_arrays(y_true, y_pred, y_prob) -> Dict:
    """Binary detection metrics from raw arrays (per-org and pooled)."""
    return _binary_metrics(
        np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob)
    )


def class_macro_f1(y_true, y_pred) -> float:
    """Conventional two-class macro F1 over pooled predictions."""
    from sklearn.metrics import f1_score

    return float(
        f1_score(
            np.asarray(y_true),
            np.asarray(y_pred),
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )
    )


def organization_mean_f1(per_org: Dict[str, Dict]) -> float:
    """Primary metric: unweighted mean of per-organization attack-positive F1."""
    return float(np.mean([per_org[org]["f1"] for org in gs.ORG_IDS]))


def prediction_arrays(model, data, split: Optional[str] = None):
    import torch

    model.eval()
    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)
    fs = data["flow_session"]
    if split is None:
        mask = torch.ones(fs.num_nodes, dtype=torch.bool, device=fs.y.device)
    else:
        mask = getattr(fs, f"{split}_mask")
    return (
        fs.y[mask].detach().cpu().numpy(),
        preds[mask].detach().cpu().numpy(),
        probs[mask].detach().cpu().numpy(),
    )


def evaluate_on_graph(model, data, split: Optional[str] = None) -> Dict:
    return metrics_from_arrays(*prediction_arrays(model, data, split))


def evaluate_models(
    models: Dict[str, object],
    graphs: Dict[str, Dict[str, object]],
    split: str = "test",
) -> Dict:
    """Evaluate one model per organization and compute paper metrics.

    ``models`` maps organization -> model. For FedAvg, pass the same global model
    for every organization.
    """
    per_org = {
        org: evaluate_on_graph(models[org], graphs[org][split], split)
        for org in gs.ORG_IDS
    }
    y_true, y_pred, y_prob = [], [], []
    for org in gs.ORG_IDS:
        a, b, c = prediction_arrays(models[org], graphs[org][split], split)
        y_true.append(a)
        y_pred.append(b)
        y_prob.append(c)
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_prob = np.concatenate(y_prob)
    pooled = metrics_from_arrays(y_true, y_pred, y_prob)
    return {
        "per_org": per_org,
        "organization_mean_f1": organization_mean_f1(per_org),
        "pooled": pooled,
        "class_macro_f1": class_macro_f1(y_true, y_pred),
    }


# Training --------------------------------------------------------------------

def class_weights_tensor_from_train(data, device: str = "cpu"):
    import torch

    fs = data["flow_session"]
    mask = fs.train_mask
    labels = fs.y[mask].detach().cpu().tolist()
    weights = gs.class_weights(labels)
    return torch.tensor(
        [weights.get(0, 1.0), weights.get(1, 1.0)], dtype=torch.float32, device=device
    )


def train_epochs(model, data, optimizer, criterion, epochs: int) -> List[float]:
    """Run ``epochs`` full-batch gradient updates on the train graph."""
    fs = data["flow_session"]
    train_mask = fs.train_mask
    losses: List[float] = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = criterion(logits[train_mask], fs.y[train_mask])
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return losses


def train_local_only(
    train_graphs: Dict[str, object],
    init_state: Dict[str, "object"],
    val_graphs: Optional[Dict[str, object]] = None,
    epochs: int = LOCAL_ONLY_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    hidden: int = HIDDEN,
    heads: int = HEADS,
    dropout: float = DROPOUT,
    device: str = "cpu",
) -> Tuple[Dict[str, object], Dict[str, Dict]]:
    """Train one independent model per organization with persistent Adam.

    The optimizer is created once per organization and retained across all
    ``epochs`` updates. There is no early stopping and no best-epoch selection.
    """
    import torch
    from torch import nn

    models: Dict[str, object] = {}
    diagnostics: Dict[str, Dict] = {}
    for org in gs.ORG_IDS:
        start = time.time()
        data = train_graphs[org]
        model = build_model_for_metadata(model_metadata(data), hidden, heads, dropout).to(device)
        model = materialize_and_load(model, data, init_state)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights_tensor_from_train(data, device)
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        losses = train_epochs(model, data, optimizer, criterion, epochs)
        val_metrics = (
            evaluate_on_graph(model, val_graphs[org], "val")
            if val_graphs is not None and org in val_graphs
            else None
        )
        models[org] = model
        diagnostics[org] = {
            "epochs": int(epochs),
            "optimizer": "one persistent Adam optimizer for all epochs",
            "optimizer_steps": int(epochs),
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "val": val_metrics,
            "seconds": round(time.time() - start, 1),
        }
    return models, diagnostics


def _average_states(
    client_states: Dict[str, Dict[str, "object"]],
    weights: Dict[str, float],
    reference_state: Dict[str, "object"],
) -> Dict[str, "object"]:
    import torch

    averaged: Dict[str, object] = {}
    for key, ref in reference_state.items():
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for org, state in client_states.items():
                acc += weights[org] * state[key].to(torch.float64)
            averaged[key] = acc.to(ref.dtype)
        else:
            averaged[key] = client_states[gs.ORG_IDS[0]][key].clone()
    return averaged


def fedavg_train(
    train_graphs: Dict[str, object],
    init_state: Dict[str, "object"],
    val_graphs: Optional[Dict[str, object]] = None,
    rounds: int = FEDAVG_ROUNDS,
    local_epochs: int = FEDAVG_LOCAL_EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    hidden: int = HIDDEN,
    heads: int = HEADS,
    dropout: float = DROPOUT,
    device: str = "cpu",
) -> Tuple[object, Dict]:
    """In-process FedAvg with fresh Adam per client per round.

    Each round broadcasts the global state, each client runs ``local_epochs``
    full-batch updates with a freshly constructed Adam, and the server performs
    size-weighted averaging. The final global state is returned; no best-round
    selection is performed.
    """
    import torch
    from torch import nn

    metadata = model_metadata(train_graphs[gs.ORG_IDS[0]])
    global_model = build_model_for_metadata(metadata, hidden, heads, dropout).to(device)
    global_model = materialize_and_load(
        global_model, train_graphs[gs.ORG_IDS[0]], init_state
    )
    global_state = {
        k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()
    }

    # Reuse one client model object; weights are overwritten from the broadcast
    # state and the optimizer is freshly constructed every client-round.
    client_model = build_model_for_metadata(metadata, hidden, heads, dropout).to(device)
    client_model.eval()
    with torch.no_grad():
        client_model(
            train_graphs[gs.ORG_IDS[0]].x_dict,
            train_graphs[gs.ORG_IDS[0]].edge_index_dict,
        )

    train_n = {
        org: int(train_graphs[org]["flow_session"].train_mask.sum())
        for org in gs.ORG_IDS
    }
    total_n = float(sum(train_n.values()))
    weights = {org: train_n[org] / total_n for org in gs.ORG_IDS}
    criteria = {
        org: nn.CrossEntropyLoss(weight=class_weights_tensor_from_train(train_graphs[org], device))
        for org in gs.ORG_IDS
    }

    round_info: List[Dict] = []
    for rnd in range(1, rounds + 1):
        client_states: Dict[str, Dict[str, object]] = {}
        client_losses: Dict[str, float] = {}
        for org in gs.ORG_IDS:
            client_model.load_state_dict(global_state)
            optimizer = torch.optim.Adam(
                client_model.parameters(), lr=lr, weight_decay=weight_decay
            )
            losses = train_epochs(
                client_model, train_graphs[org], optimizer, criteria[org], local_epochs
            )
            client_losses[org] = losses[-1] if losses else float("nan")
            client_states[org] = {
                k: v.detach().cpu().clone() for k, v in client_model.state_dict().items()
            }
        global_state = _average_states(client_states, weights, global_state)
        global_model.load_state_dict(global_state)
        info = {
            "round": rnd,
            "client_final_loss": client_losses,
        }
        if val_graphs is not None and (rnd == 1 or rnd % 5 == 0 or rnd == rounds):
            # ``evaluate_models`` expects {org: {split: graph}}; ``val_graphs``
            # arrives flat as {org: graph}.
            nested_val = {org: {"val": val_graphs[org]} for org in gs.ORG_IDS}
            info["val"] = evaluate_models(
                {org: global_model for org in gs.ORG_IDS}, nested_val, "val"
            )
        round_info.append(info)

    return global_model, {
        "rounds": int(rounds),
        "local_epochs": int(local_epochs),
        "optimizer": "fresh Adam per client per round",
        "optimizer_steps_per_org": int(rounds * local_epochs),
        "train_n": train_n,
        "aggregation_weights": {org: round(weights[org], 8) for org in gs.ORG_IDS},
        "round_info": round_info,
    }


# Result provenance -----------------------------------------------------------

def protocol_metadata() -> Dict:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "model": MODEL_DESCRIPTION,
        "seed_list": list(SEEDS),
        "local_only_epochs": LOCAL_ONLY_EPOCHS,
        "fedavg_rounds": FEDAVG_ROUNDS,
        "fedavg_local_epochs": FEDAVG_LOCAL_EPOCHS,
        "total_local_updates_per_org": LOCAL_ONLY_EPOCHS,
        "optimizer_state_lifecycle": {
            "local_only": "one persistent Adam per organization for 90 epochs",
            "fedavg": "fresh Adam per client per round (30 rounds x 3 epochs)",
        },
        "hyperparams": {
            "hidden": HIDDEN,
            "heads": HEADS,
            "dropout": DROPOUT,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "loss": "per-organization class-weighted cross-entropy from train labels only",
            "batch": "full-batch",
        },
        "selection": "none; final state evaluated; validation diagnostic only",
        "primary_metric": "organization_mean_f1 (unweighted mean of per-org attack-positive F1)",
        "secondary_metrics": ["pooled_f1", "class_macro_f1", "per-org metrics"],
        "inference": (
            "offline batch detection on split-isolated test graphs; test-test edges "
            "permitted; no test nodes, edges, or statistics enter training; not "
            "causal streaming or strict inductive inference"
        ),
        "split": {
            "unit": "organization x Attack category (including Benign)",
            "protocol": "class-conditional sequential temporal",
            "ratios": {"train": 0.7, "val": 0.1, "test": 0.2},
            "ordering": "timestamp ascending, stable source row index tie-breaker",
            "global_chronology_claimed": False,
        },
        "excluded": [
            "audit integrity",
            "GNN-vs-MLP comparison",
            "FedProx/SecAgg+/DP/PSI",
            "extra seeds, models, datasets, ablations, hyperparameter search",
        ],
    }


def write_json(path: Path, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json(path: Path) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
