"""
Centralized upper-bound baseline for FedShield-CTI (Day 9 M4 deliverable).

Trains ONE HeteroGATv2 on a **pooled, globally-normalized** graph built from all
3 orgs' flows together (`graph/graph_builder.py --csv <pooled.csv>` z-scores flow
features over the pooled train rows -- a single global normalization, unlike the
per-org-normalized org_{a,b,c}.pt). This is the textbook federated-learning UPPER
bound: one model, all data, no privacy boundary. The ladder is

    Local-only  <  FedAvg  <  FedProx (FedShield-CTI)  <  Centralized

and the gap ``Centralized - FedShield`` is the price of keeping data private.

A naive "centralized" that instead sums losses over the three *per-org-normalized*
graphs is NOT a valid upper bound: the hard benign-heavy org collapses because the
same feature has a different z-score in each org. Pooling the raw flows and
normalizing once removes that confound.

The pooled graph preserves flow row order (A rows, then B, then C), so per-org test
metrics are recovered by slicing flow_session node ranges. Reuses ``baseline_eval``
helpers so the model/masks/metrics match the rest of the M1 suite (incl. the
balanced-accuracy and PR-AUC added in ``baseline_eval.evaluate``).

Prereq -- build the pooled graph once (see scripts in this repo):
  # concat data/partitions/<ds>/org_{a,b,c}.csv (A,B,C order) -> pooled.csv
  python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --csv pooled.csv \
      --format pyg --save --output-dir data/graphs/NF-ToN-IoT-v3-centralized

Run:
  python eval/m1_cyber/centralized_eval.py                       # v3
  python eval/m1_cyber/centralized_eval.py --dataset NF-ToN-IoT-v2 \
      --out eval/m1_cyber/centralized_results_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(REPO_ROOT / "graph"))

import baseline_eval as base  # noqa: E402  (reuse model + helpers)
import graph_schema as gs  # noqa: E402

METRIC_KEYS = (
    "f1", "precision", "recall", "auc_roc", "pr_auc", "accuracy", "balanced_accuracy",
)


def _metrics(y_true, y_pred, y_prob) -> Dict:
    from sklearn.metrics import (
        accuracy_score, average_precision_score, balanced_accuracy_score,
        f1_score, precision_score, recall_score, roc_auc_score,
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
    }


def _load_graph(path: Path):
    torch, _, _ = base._import_torch()
    data = torch.load(path, weights_only=False)
    if "mitre_technique" in data.node_types:
        del data["mitre_technique"]
    return data


def _train_pooled(data, args, device):
    """Best-pooled-val-F1 training on the single pooled graph; returns the model."""
    torch, _, _ = base._import_torch()
    from torch import nn

    fs = data["flow_session"]
    data = data.to(device)
    model = base.build_model(data.metadata(), args.hidden, args.heads, args.dropout).to(device)
    with torch.no_grad():
        model(data.x_dict, data.edge_index_dict)

    weight = base.class_weights_tensor(fs.y, fs.train_mask).to(device)  # pooled (global) weights
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_mask = fs.train_mask.to(device)
    val_mask = fs.val_mask.to(device)

    best_val_f1, best_state, best_epoch, patience = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x_dict, data.edge_index_dict)
        loss = criterion(logits[train_mask], data["flow_session"].y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        vm = base.evaluate(model, data, val_mask, device)
        if vm["f1"] > best_val_f1:
            best_val_f1, best_epoch, patience = vm["f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"      epoch {epoch:3d}  loss {loss.item():.4f}  pooled_val_f1 {vm['f1']:.4f}")
        if patience >= args.patience:
            print(f"      early stop at epoch {epoch} (best pooled_val_f1 {best_val_f1:.4f} @ {best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, data


def _org_flow_sizes(dataset: str, data_dir: Path) -> List[int]:
    """Per-org flow_session node counts (define the pooled A/B/C node ranges)."""
    torch, _, _ = base._import_torch()
    cfg = gs.get_config(dataset)
    graph_dir = cfg.graph_dir(data_dir).parent / cfg.name
    sizes = []
    for org in gs.ORG_IDS:
        g = torch.load(graph_dir / f"org_{org.lower()}.pt", weights_only=False)
        sizes.append(int(g["flow_session"].num_nodes))
    return sizes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Centralized-GAT upper bound (pooled global-norm graph)")
    p.add_argument("--dataset", default=gs.DEFAULT_DATASET, choices=sorted(gs.DATASETS))
    p.add_argument("--data-dir", type=Path, default=gs.default_data_dir())
    p.add_argument("--graph-file", type=Path, default=None,
                   help="pooled graph .pt (default: data/graphs/<name>-centralized/org_custom.pt)")
    p.add_argument("--org-sizes", default=None,
                   help="comma-sep flow-node counts per org in pooled node order (A,B,C); "
                        "overrides reading full per-org graph sizes (use when the pooled graph "
                        "is a subsample)")
    p.add_argument("--subsample-frac", type=float, default=None,
                   help="documented in output: fraction each org was subsampled to build the "
                        "pooled graph (memory fit); None = full pooled graph")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=gs.RANDOM_SEED)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("centralized_results.json"))
    return p.parse_args()


def main() -> None:
    torch, _, _ = base._import_torch()
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = gs.get_config(args.dataset)
    graph_file = args.graph_file or (
        cfg.graph_dir(args.data_dir).parent / f"{cfg.name}-centralized" / "org_custom.pt"
    )
    if not graph_file.exists():
        raise FileNotFoundError(
            f"Pooled graph not found: {graph_file}. Build it first:\n"
            f"  concat data/partitions/{cfg.name}/org_[a,b,c].csv (A,B,C) -> pooled.csv\n"
            f"  python graph/graph_builder.py --dataset {cfg.name} --csv pooled.csv "
            f"--format pyg --save --output-dir {graph_file.parent}"
        )

    print(f"Centralized upper bound (pooled global-norm) on {cfg.name}")
    print(f"  pooled graph: {graph_file}")
    device = torch.device(args.device)

    data = _load_graph(graph_file)
    n_pooled = int(data["flow_session"].num_nodes)
    if args.org_sizes:
        sizes = [int(x) for x in args.org_sizes.split(",")]
    else:
        sizes = _org_flow_sizes(args.dataset, args.data_dir)
    if sum(sizes) != n_pooled:
        print(f"  [WARN] per-org sizes {sizes} sum={sum(sizes)} != pooled flow nodes {n_pooled}; "
              f"per-org slicing may be off.")

    start = time.time()
    model, best_epoch, data = _train_pooled(data, args, device)
    seconds = round(time.time() - start, 1)

    # predictions over all flow_session nodes
    model.eval()
    with torch.no_grad():
        logits = model(data.x_dict, data.edge_index_dict)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()
    y = data["flow_session"].y.cpu().numpy()
    test_mask = data["flow_session"].test_mask.cpu().numpy()

    pooled = _metrics(y[test_mask], preds[test_mask], probs[test_mask])

    # per-org via flow node ranges (A rows, then B, then C)
    org_results: Dict[str, Dict] = {}
    bounds = np.cumsum([0] + sizes)
    for k, org in enumerate(gs.ORG_IDS):
        lo, hi = int(bounds[k]), int(bounds[k + 1])
        sel = np.zeros(n_pooled, dtype=bool)
        sel[lo:hi] = True
        sel &= test_mask
        org_results[org] = _metrics(y[sel], preds[sel], probs[sel])

    def macro(m: str):
        vals = [r[m] for r in org_results.values() if r.get(m) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    results = {
        "experiment": "centralized_upper_bound",
        "role": "upper_bound",
        "dataset": cfg.name,
        "model": "HeteroGATv2 (to_hetero, 2 layers), pooled global-normalized graph",
        "pooled_graph": str(graph_file),
        "hyperparams": {
            "epochs": args.epochs, "patience": args.patience, "hidden": args.hidden,
            "heads": args.heads, "dropout": args.dropout, "lr": args.lr,
            "weight_decay": args.weight_decay, "seed": args.seed, "device": args.device,
            "loss": "pooled class-weighted cross-entropy",
        },
        "best_epoch": best_epoch,
        "seconds": seconds,
        "subsample_frac": args.subsample_frac,
        "pooled_flow_nodes": n_pooled,
        "org_flow_sizes": {o: s for o, s in zip(gs.ORG_IDS, sizes)},
        "orgs": org_results,
        "pooled": pooled,
        "macro_avg": {k: macro(k) for k in METRIC_KEYS},
        "note": (
            "Centralized (data-pooled, globally normalized) upper bound: one model on all 3 "
            "orgs' flows. Per-org rows are slices of the pooled test mask by flow node range. "
            "Compare via full_comparison.py against local-only and federated."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n  per-org test F1: " + ", ".join(f"{o}={org_results[o]['f1']:.4f}" for o in gs.ORG_IDS))
    print(f"  pooled test F1 : {pooled['f1']:.4f}  (macro {results['macro_avg']['f1']})")
    print(f"  Wrote {args.out}")


if __name__ == "__main__":
    main()
