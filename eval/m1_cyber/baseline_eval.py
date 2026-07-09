"""
Non-federated baseline for FedShield-CTI (M1 lower bound).

Trains a heterogeneous GATv2 *locally and independently* on each org's graph
(no federation, no weight sharing) and reports per-org binary detection metrics
(F1 / precision / recall / AUC-ROC) on each org's held-out test mask.

This is the lower-bound comparison: each org learns only from its own private
subgraph. The federated R-GAT (M2/M3) should beat the macro average here, and a
centralized model should be the upper bound.

The model is intentionally self-contained (M2 owns the production R-GAT). It
message-passes over the 6 model edge types only — never ``maps_to`` (label leak).

Examples:
  python eval/m1_cyber/baseline_eval.py                       # v3 attack_family
  python eval/m1_cyber/baseline_eval.py --dataset NF-ToN-IoT-v2
  python eval/m1_cyber/baseline_eval.py --partition dirichlet --dirichlet-alpha 0.3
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

import graph_schema as gs  # noqa: E402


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


# Train / evaluate one org -----------------------------------------------------

def load_org_graph(graph_dir: Path, org: str):
    torch, _, _ = _import_torch()
    data = torch.load(graph_dir / f"org_{org.lower()}.pt", weights_only=False)
    # MITRE nodes are edge-less / aux only; drop so to_hetero sees a clean graph.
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
    # PR-AUC (average precision) is the imbalance-aware complement to ROC-AUC;
    # balanced accuracy = mean(recall_benign, recall_attack) corrects the
    # accuracy paradox on benign-dominated orgs (e.g. v3 Org A ~83% benign).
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


def train_one_org(data, args, device) -> Dict:
    torch, _, _ = _import_torch()
    from torch import nn

    fs = data["flow_session"]
    train_mask = fs.train_mask.to(device)
    val_mask = fs.val_mask.to(device)
    test_mask = fs.test_mask.to(device)
    data = data.to(device)

    model = build_model(data.metadata(), args.hidden, args.heads, args.dropout).to(device)
    # Lazy GATv2 params initialize on the first forward pass.
    with torch.no_grad():
        model(data.x_dict, data.edge_index_dict)

    weight = class_weights_tensor(fs.y, fs.train_mask).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = criterion(logits[train_mask], data["flow_session"].y[train_mask])
        loss.backward()
        optimizer.step()

        val_metrics = evaluate(model, data, val_mask, device)
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"      epoch {epoch:3d}  loss {loss.item():.4f}  val_f1 {val_metrics['f1']:.4f}")
        if patience >= args.patience:
            print(f"      early stop at epoch {epoch} (best val_f1 {best_val_f1:.4f} @ {best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, data, test_mask, device)
    test_metrics.update(
        {
            "train_n": int(fs.train_mask.sum()),
            "val_n": int(fs.val_mask.sum()),
            "test_n": int(fs.test_mask.sum()),
            "best_epoch": best_epoch,
            "train_benign": int((fs.y[fs.train_mask] == 0).sum()),
            "train_attack": int((fs.y[fs.train_mask] == 1).sum()),
        }
    )
    return test_metrics


# CLI -------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Non-federated local-GAT baseline (M1 lower bound)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--partition", default="attack_family", choices=("attack_family", "dirichlet"))
    p.add_argument("--dirichlet-alpha", type=float, default=0.3)
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("baseline_results.json"))
    return p.parse_args()


def main() -> None:
    torch, _, _ = _import_torch()
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = gs.get_config(args.dataset)
    suffix = gs.partition_label(args.partition, args.dirichlet_alpha)
    graph_dir = cfg.graph_dir(args.data_dir).parent / f"{cfg.name}{suffix}"
    if not graph_dir.exists():
        raise FileNotFoundError(
            f"Graph dir not found: {graph_dir}. Build graphs with graph/graph_builder.py first."
        )

    print(f"Baseline (local-only GATv2) on {cfg.name} [{args.partition}{suffix}]")
    print(f"  graphs: {graph_dir}")
    print(f"  device: {args.device}  epochs<= {args.epochs}  hidden {args.hidden}  heads {args.heads}")

    org_results: Dict[str, Dict] = {}
    for org in gs.ORG_IDS:
        print(f"\n  === Org {org} ===")
        start = time.time()
        data = load_org_graph(graph_dir, org)
        metrics = train_one_org(data, args, torch.device(args.device))
        metrics["seconds"] = round(time.time() - start, 1)
        org_results[org] = metrics
        print(
            f"    test: f1={metrics['f1']:.4f} prec={metrics['precision']:.4f} "
            f"rec={metrics['recall']:.4f} auc={metrics['auc_roc']} acc={metrics['accuracy']:.4f}"
        )

    def macro(metric: str) -> float:
        vals = [r[metric] for r in org_results.values() if r.get(metric) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    results = {
        "experiment": "non_federated_local_baseline",
        "role": "lower_bound",
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "model": "HeteroGATv2 (to_hetero, 2 layers)",
        "edge_types_used": [list(e) for e in gs.MODEL_EDGE_TYPES]
        + [["ip", "rev_communicates_with", "ip"],
           ["flow_session", "rev_generates", "ip"],
           ["service", "rev_uses", "flow_session"]],
        "hyperparams": {
            "epochs": args.epochs,
            "patience": args.patience,
            "hidden": args.hidden,
            "heads": args.heads,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "loss": "per-org class-weighted cross-entropy",
            "seed": args.seed,
            "device": args.device,
        },
        "orgs": org_results,
        "macro_avg": {
            "f1": macro("f1"),
            "precision": macro("precision"),
            "recall": macro("recall"),
            "auc_roc": macro("auc_roc"),
            "pr_auc": macro("pr_auc"),
            "accuracy": macro("accuracy"),
            "balanced_accuracy": macro("balanced_accuracy"),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nMacro avg: {results['macro_avg']}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
