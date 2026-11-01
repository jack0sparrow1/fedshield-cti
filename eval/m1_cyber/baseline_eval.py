"""
Local-only (non-federated) arm for the FedShield-CTI paper.

Each organization trains an independent 2-layer heterogeneous GATv2 on its own
train graph. The graph is split-isolated: the train graph contains only train
flows, validation/test graphs contain only their own flows, and all vocabulary
and scalers are fitted on train only.

Frozen protocol:
  * 90 continuous full-batch epochs per organization;
  * one persistent Adam optimizer per organization for all 90 epochs;
  * per-organization class-weighted cross-entropy from train labels only;
  * no early stopping, no best-epoch selection; the final state is evaluated;
  * validation is diagnostic only.

The legacy full-graph helpers (``build_model``, ``load_org_graph``,
``class_weights_tensor``, ``evaluate``) are retained for other analysis scripts.
The paper arm uses split-isolated graphs via ``paper_common``.

Examples:
  python eval/m1_cyber/baseline_eval.py --seed 42
  python eval/m1_cyber/baseline_eval.py --seed 42 --out results/paper/local_only_42.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "graph"))
sys.path.insert(0, str(REPO_ROOT / "eval" / "m1_cyber"))

import graph_schema as gs  # noqa: E402
import paper_common as pc  # noqa: E402


def _import_torch():
    try:
        import torch
        from torch_geometric.data import HeteroData  # noqa: F401
        from torch_geometric.nn import GATv2Conv, to_hetero
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "baseline_eval requires torch and torch_geometric (use conda env 'base')."
        ) from exc
    return torch, GATv2Conv, to_hetero


# Model -----------------------------------------------------------------------

def build_model(metadata, hidden: int, heads: int, dropout: float):
    """A 2-layer GATv2 lifted to the heterogeneous graph via to_hetero."""
    torch, GATv2Conv, to_hetero = _import_torch()
    import torch.nn.functional as F
    from torch import nn

    class GAT(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GATv2Conv(
                (-1, -1), hidden, heads=heads, dropout=dropout, add_self_loops=False
            )
            self.conv2 = GATv2Conv(
                (-1, -1), hidden, heads=1, concat=False, dropout=dropout, add_self_loops=False
            )

        def forward(self, x, edge_index):
            x = F.elu(self.conv1(x, edge_index))
            x = self.conv2(x, edge_index)
            return x

    gnn = to_hetero(GAT(), metadata, aggr="sum")

    class HeteroBaseline(nn.Module):
        def __init__(self):
            super().__init__()
            self.gnn = gnn
            self.head = nn.Linear(hidden, 2)

        def forward(self, x_dict, edge_index_dict):
            h = self.gnn(x_dict, edge_index_dict)
            return self.head(h["flow_session"])

    return HeteroBaseline()


# Legacy full-graph helpers (other analysis scripts) ---------------------------

def load_org_graph(graph_dir: Path, org: str):
    """Load a legacy full-split graph (``org_a.pt``) with masks."""
    torch, _, _ = _import_torch()
    data = torch.load(graph_dir / f"org_{org.lower()}.pt", weights_only=False)
    if "mitre_technique" in data.node_types:
        del data["mitre_technique"]
    return data


def class_weights_tensor(labels, train_mask):
    torch, _, _ = _import_torch()
    y = labels[train_mask].tolist()
    weights = gs.class_weights(y)
    return torch.tensor(
        [weights.get(0, 1.0), weights.get(1, 1.0)], dtype=torch.float32
    )


def evaluate(model, data, mask, device):
    """Legacy full-graph evaluation used by other analysis modules."""
    torch, _, _ = _import_torch()
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    model.eval()
    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)

    y_true = data["flow_session"].y[mask].cpu().numpy()
    y_pred = preds[mask].cpu().numpy()
    y_prob = probs[mask].cpu().numpy()

    both_classes = len(np.unique(y_true)) > 1
    auc = float(roc_auc_score(y_true, y_prob)) if both_classes else None
    pr_auc = float(average_precision_score(y_true, y_prob)) if both_classes else None
    # Raw confusion-matrix counts (attack = positive class) so downstream reports
    # can quote TP/TN/FP/FN and the false-alarm rate (FAR = FP/(FP+TN)) that IDS
    # papers use, not just the derived F1/precision/recall.
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    far = float(fp / (fp + tn)) if (fp + tn) else 0.0
    return {
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc_roc": auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "false_alarm_rate": far,
    }


# Paper arm -------------------------------------------------------------------

def train_local_org(train_data, val_data, init_state, args, device):
    """Train one organization with persistent Adam; return model and diagnostics."""
    import torch
    from torch import nn

    model = pc.build_model_for_metadata(
        train_data.metadata(), args.hidden, args.heads, args.dropout
    ).to(device)
    model = pc.materialize_and_load(model, train_data, init_state)
    criterion = nn.CrossEntropyLoss(
        weight=pc.class_weights_tensor_from_train(train_data, device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    losses = pc.train_epochs(model, train_data, optimizer, criterion, args.epochs)
    val_metrics = pc.evaluate_on_graph(model, val_data, "val")
    return model, {
        "epochs": int(args.epochs),
        "optimizer": "one persistent Adam optimizer for all epochs",
        "optimizer_steps": int(args.epochs),
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "val": val_metrics,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local-only split-isolated GATv2 arm (paper)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--epochs", type=int, default=pc.LOCAL_ONLY_EPOCHS)
    p.add_argument("--hidden", type=int, default=pc.HIDDEN)
    p.add_argument("--heads", type=int, default=pc.HEADS)
    p.add_argument("--dropout", type=float, default=pc.DROPOUT)
    p.add_argument("--lr", type=float, default=pc.LR)
    p.add_argument("--weight-decay", type=float, default=pc.WEIGHT_DECAY)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).with_name("baseline_results.json"),
    )
    return p.parse_args()


def main() -> None:
    torch, _, _ = _import_torch()
    args = parse_args()
    device = pc.require_device(args.device)
    env_info = pc.environment_info(device)
    pc.set_seed(args.seed)

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(
            f"Graph dir not found: {graph_dir}. Build split graphs with "
            "graph/graph_builder.py --split-mode isolated first."
        )

    print(f"Local-only paper arm on {cfg.name} [{args.partition}{suffix}]")
    print(f"  graphs: {graph_dir}")
    print(
        f"  device: {device}  GPU: {env_info.get('device_name')}  epochs: {args.epochs}  "
        f"hidden: {args.hidden}  heads: {args.heads}  seed: {args.seed}"
    )
    print(
        f"  environment: python {env_info['python']}  torch {env_info['torch']}  "
        f"CUDA {env_info['torch_cuda_build']}  PyG {env_info['torch_geometric']}  "
        f"driver {env_info.get('driver_version')}"
    )

    t_all = time.time()
    graphs = pc.load_all_split_graphs(graph_dir, device)
    for org in gs.ORG_IDS:
        for split in pc.SPLIT_NAMES:
            pc.verify_graph_device(graphs[org][split], device)
    init_state, init_hash, param_count, _ = pc.make_initial_state(
        args.seed, args.hidden, args.heads, args.dropout, device
    )
    print(f"  initial state: {init_hash[:16]}...  parameters: {param_count:,}")

    train_graphs = {org: graphs[org]["train"] for org in gs.ORG_IDS}
    val_graphs = {org: graphs[org]["val"] for org in gs.ORG_IDS}
    test_graphs = {org: graphs[org]["test"] for org in gs.ORG_IDS}

    pc.reset_peak_memory_stats(device)
    models, diagnostics = pc.train_local_only(
        train_graphs,
        init_state,
        val_graphs=val_graphs,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden=args.hidden,
        heads=args.heads,
        dropout=args.dropout,
        device=device,
    )
    model_device = {
        org: pc.verify_model_device(model, device) for org, model in models.items()
    }
    evaluation = pc.evaluate_models(models, graphs, "test")
    peak_memory = pc.device_memory_stats(device)
    for org in gs.ORG_IDS:
        evaluation["per_org"][org]["train"] = diagnostics[org]
        evaluation["per_org"][org]["seconds"] = diagnostics[org].get("seconds")

    results = {
        "experiment": "local_only_split_isolated",
        "protocol": pc.protocol_metadata(),
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "model": pc.MODEL_DESCRIPTION,
        "device": pc.device_provenance(device),
        "environment": env_info,
        "model_device": {"per_org": model_device, "all_models_verified": True},
        "peak_memory": peak_memory,
        "architecture": {
            "layers": 2,
            "layer_type": "GATv2Conv",
            "lifting": "to_hetero(..., aggr='sum')",
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "classifier": "Linear(hidden, 2)",
            "flow_features": len(cfg.flow_feature_cols),
            "node_types": ["ip", "flow_session", "service"],
            "edge_types": [list(e) for e in gs.MODEL_EDGE_TYPES]
            + [
                ["ip", "rev_communicates_with", "ip"],
                ["flow_session", "rev_generates", "ip"],
                ["service", "rev_uses", "flow_session"],
            ],
        },
        "parameter_count": param_count,
        "initialization": {
            "scheme": "one seed-specific state dict shared by all organizations",
            "seed": args.seed,
            "state_hash": init_hash,
        },
        "hyperparams": {
            "epochs": args.epochs,
            "optimizer": "Adam",
            "persistent_optimizer": True,
            "optimizer_steps_per_org": args.epochs,
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "loss": "per-org class-weighted cross-entropy from train labels only",
            "batch": "full-batch",
            "early_stopping": False,
            "best_epoch_selection": False,
            "device": device,
        },
        "orgs": evaluation["per_org"],
        "organization_mean_f1": evaluation["organization_mean_f1"],
        "pooled": evaluation["pooled"],
        "pooled_f1": evaluation["pooled"]["f1"],
        "class_macro_f1": evaluation["class_macro_f1"],
        "seconds": round(time.time() - t_all, 1),
    }

    pc.write_json(args.out, results)
    print("\n  === summary ===")
    print(
        "  per-org test F1: "
        + ", ".join(f"{o}={evaluation['per_org'][o]['f1']:.4f}" for o in gs.ORG_IDS)
    )
    print(f"  organization_mean_f1: {evaluation['organization_mean_f1']:.4f}")
    print(f"  pooled_f1: {evaluation['pooled']['f1']:.4f}")
    print(f"  class_macro_f1: {evaluation['class_macro_f1']:.4f}")
    print(f"  seconds: {results['seconds']}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
