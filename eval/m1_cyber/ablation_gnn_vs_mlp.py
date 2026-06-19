"""
GNN-vs-MLP ablation for FedShield-CTI (M1 Day 5).

Trains a plain MLP on each org's ``flow_session`` feature matrix alone --
no edges, no message passing, same features the HeteroGATv2 baseline sees on
its ``flow_session`` nodes. This isolates how much of ``baseline_eval.py``'s
performance comes from graph structure versus the raw per-flow features.

Same per-org class-weighted CE loss, same train/val/test masks, same epoch
budget / early stopping / optimizer as the GAT baseline, and a capacity-matched
architecture (MLP hidden dims mirror the GAT's heads*hidden -> hidden collapse)
so the comparison isolates the structure, not extra parameters.

Reads the existing ``baseline_results.json`` (GAT) and writes
``ablation_results.json`` with the MLP results plus a per-org and macro delta.

Examples:
  python eval/m1_cyber/ablation_gnn_vs_mlp.py                       # v3 attack_family
  python eval/m1_cyber/ablation_gnn_vs_mlp.py --dataset NF-ToN-IoT-v2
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
        from torch_geometric.data import HeteroData  # noqa: F401  (needed to unpickle .pt graphs)
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "ablation_gnn_vs_mlp requires torch and torch_geometric (use conda env 'base')."
        ) from exc
    return torch


# Model -----------------------------------------------------------------------

def build_model(in_dim: int, hidden: int, heads: int, dropout: float):
    """Capacity-matched MLP: mirrors the GAT's heads*hidden -> hidden -> 2 collapse."""
    torch = _import_torch()
    from torch import nn

    wide = hidden * heads  # GAT layer-1 concat width (heads=4, hidden=64 -> 256)
    return nn.Sequential(
        nn.Linear(in_dim, wide),
        nn.ELU(),
        nn.Dropout(dropout),
        nn.Linear(wide, hidden),
        nn.ELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, 2),
    )


# Train / evaluate one org -----------------------------------------------------

def load_org_graph(graph_dir: Path, org: str):
    torch = _import_torch()
    return torch.load(graph_dir / f"org_{org.lower()}.pt", weights_only=False)


def class_weights_tensor(labels, train_mask):
    torch = _import_torch()
    y = labels[train_mask].tolist()
    weights = gs.class_weights(y)
    return torch.tensor(
        [weights.get(0, 1.0), weights.get(1, 1.0)], dtype=torch.float32
    )


def evaluate(model, x, y, mask, device):
    torch = _import_torch()
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)

    y_true = y[mask].cpu().numpy()
    y_pred = preds[mask].cpu().numpy()
    y_prob = probs[mask].cpu().numpy()

    auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) > 1
        else None
    )
    return {
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "auc_roc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def train_one_org(data, args, device) -> Dict:
    torch = _import_torch()
    from torch import nn

    fs = data["flow_session"]
    x = fs.x.to(device)
    y = fs.y.to(device)
    train_mask = fs.train_mask.to(device)
    val_mask = fs.val_mask.to(device)
    test_mask = fs.test_mask.to(device)

    model = build_model(x.size(1), args.hidden, args.heads, args.dropout).to(device)
    weight = class_weights_tensor(fs.y, fs.train_mask).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        val_metrics = evaluate(model, x, y, val_mask, device)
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
    test_metrics = evaluate(model, x, y, test_mask, device)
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
    p = argparse.ArgumentParser(description="GNN-vs-MLP ablation (M1 Day 5)")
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
    p.add_argument(
        "--gat-results",
        type=Path,
        default=Path(__file__).with_name("baseline_results.json"),
        help="Path to the GAT baseline_results.json to diff against.",
    )
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("ablation_results.json"))
    return p.parse_args()


def main() -> None:
    torch = _import_torch()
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

    print(f"Ablation (flow-features-only MLP, no graph) on {cfg.name} [{args.partition}{suffix}]")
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

    def macro(results: Dict[str, Dict], metric: str):
        vals = [r[metric] for r in results.values() if r.get(metric) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    mlp_macro = {
        "f1": macro(org_results, "f1"),
        "precision": macro(org_results, "precision"),
        "recall": macro(org_results, "recall"),
        "auc_roc": macro(org_results, "auc_roc"),
        "accuracy": macro(org_results, "accuracy"),
    }

    comparison = None
    if args.gat_results.exists():
        gat = json.loads(args.gat_results.read_text(encoding="utf-8"))
        if gat.get("dataset") == cfg.name and gat.get("partition_mode") == args.partition:
            gat_orgs = gat["orgs"]
            per_org_delta = {
                org: {
                    metric: (
                        round(gat_orgs[org][metric] - org_results[org][metric], 4)
                        if gat_orgs[org].get(metric) is not None
                        and org_results[org].get(metric) is not None
                        else None
                    )
                    for metric in ("f1", "precision", "recall", "auc_roc", "accuracy")
                }
                for org in org_results
                if org in gat_orgs
            }
            macro_delta = {
                metric: (
                    round(gat["macro_avg"][metric] - mlp_macro[metric], 4)
                    if gat["macro_avg"].get(metric) is not None and mlp_macro.get(metric) is not None
                    else None
                )
                for metric in ("f1", "precision", "recall", "auc_roc", "accuracy")
            }
            comparison = {
                "note": "delta = GAT_metric - MLP_metric (positive => graph structure helps)",
                "gat_macro_avg": gat["macro_avg"],
                "mlp_macro_avg": mlp_macro,
                "macro_delta": macro_delta,
                "per_org_delta": per_org_delta,
            }
        else:
            print(
                f"  [warn] {args.gat_results} is for dataset={gat.get('dataset')} "
                f"partition={gat.get('partition_mode')}, not {cfg.name}/{args.partition} -- skipping comparison"
            )

    results = {
        "experiment": "gnn_vs_mlp_ablation",
        "role": "structure_attribution",
        "dataset": cfg.name,
        "partition_mode": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha if args.partition == "dirichlet" else None,
        "model": "MLP (no edges, flow_session.x only)",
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
        "macro_avg": mlp_macro,
        "comparison_vs_gat": comparison,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nMLP macro avg: {mlp_macro}")
    if comparison:
        print(f"Macro delta (GAT - MLP): {comparison['macro_delta']}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
