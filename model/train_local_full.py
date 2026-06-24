"""
model/train_local_full.py
FedShield-CTI  —  Day 5: Full Local Training (single org, no federation)
Owner: M2 (AI/ML)

Purpose
-------
Answers: "If Org X trained completely alone, to convergence, what F1/AUC
does the R-GAT architecture reach?"

This gives:
  1. Local-only baseline numbers for Table 1 Row 1 ("Local GAT, no federation").
  2. A sanity check that model.py can learn on real data before Flower wiring.
  3. The inductive-generalization result: train on 80% of flow nodes,
     evaluate on unseen 20%.

Loss / stability (D8):
  The current model.py has no BatchNorm (input_proj is Linear+ELU), so the old
  reset_bn_stats() warmup dance is gone — lazy init just needs one warmup forward
  before the optimizer is built. The loss is per-org class-weighted cross-entropy
  (matches M1's baseline/federated eval), computed from this org's fit-split
  labels; the focal/adaptive-alpha path was removed.

  NeighborLoader needs a compiled sampler (pyg-lib/torch-sparse). When neither is
  installed (the current CPU env), train_to_convergence() auto-falls back to
  FULL-BATCH training (_train_full_batch) — identical approach to M1's full-batch
  baseline_eval.py. Install pyg-lib/torch-sparse to use the mini-batch path.

Contract refs
-------------
Contract 2 : HeteroData schema (4 node types; 3 relations + 3 reverse; no maps_to)
Contract 4 : model.forward(data) -> logits[N_flow, 2]; model.predict(data)
Contract 10: writes baseline_results.json-compatible output
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

# Make imports work regardless of how this script is launched (python
# model/train_local_full.py, python -m model.train_local_full, or from repo root):
# put the repo root on the path so the `model` package resolves consistently.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import FedShieldRGAT
from model.local_train import _class_weight_vector


# ---------------------------------------------------------------------------
# NeighborLoader compatibility: strip non-tensor node attrs
# ---------------------------------------------------------------------------

def strip_non_tensor_node_attrs(data: HeteroData) -> HeteroData:
    """
    Remove known non-Tensor metadata fields so NeighborLoader can slice
    node stores without crashing.

    Fields removed: mitre_technique.technique_id (list[str]),
                    mitre_technique.technique_name (list[str])
    These are Contract 2 metadata fields — flagged to M1 for upstream fix.
    The full graph object on disk is never modified (shallow copy only).
    """
    KNOWN_NON_TENSOR = {
        ("mitre_technique", "technique_id"),
        ("mitre_technique", "technique_name"),
    }
    data = copy.copy(data)
    for ntype in data.node_types:
        store = data[ntype]
        for key in list(store.keys()):
            if isinstance(store[key], torch.Tensor):
                continue
            if (ntype, key) in KNOWN_NON_TENSOR:
                del store[key]
            else:
                raise ValueError(
                    f"Unexpected non-tensor attribute '{ntype}.{key}' "
                    f"(type={type(store[key])}). Update KNOWN_NON_TENSOR "
                    f"in strip_non_tensor_node_attrs() after confirming "
                    f"with M1 it is safe to drop for sampling."
                )
    return data


# ---------------------------------------------------------------------------
# Collapse detector
# ---------------------------------------------------------------------------

def detect_collapse(recall: float, precision: float,
                    thr_recall: float = 0.995,
                    thr_precision: float = 0.85) -> bool:
    """
    Detect degenerate all-attack prediction.
    On Org A (79.6% attack): predicting everything attack gives
    recall=1.0, precision=0.796, f1=0.886 — looks good but AUC=0.5.
    """
    return recall > thr_recall and precision < thr_precision


# ---------------------------------------------------------------------------
# Inductive split
# ---------------------------------------------------------------------------

def make_inductive_split(
    data: HeteroData,
    test_frac: float = 0.2,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Stratified 80/20 split on flow_session node indices.
    Returns train_mask, test_mask as bool Tensors[N_flow].
    """
    y = data[FedShieldRGAT.TARGET_NODE].y.cpu().numpy()
    n = len(y)
    rng = np.random.default_rng(seed)

    train_idx, test_idx = [], []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_test = max(1, int(round(len(cls_idx) * test_frac)))
        test_idx.append(cls_idx[:n_test])
        train_idx.append(cls_idx[n_test:])

    train_idx = np.concatenate(train_idx)
    test_idx  = np.concatenate(test_idx)

    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[test_idx]   = True

    assert not (train_mask & test_mask).any(), "masks must not overlap"
    assert (train_mask | test_mask).all(),     "every flow must be in train or test"
    return train_mask, test_mask


# ---------------------------------------------------------------------------
# NeighborLoader factory
# ---------------------------------------------------------------------------

def build_loader(
    data: HeteroData,
    input_mask: torch.Tensor,
    batch_size: int,
    num_neighbors: list[int],
    shuffle: bool,
) -> NeighborLoader:
    """
    Build a NeighborLoader seeded on flow_session nodes selected by input_mask.
    num_neighbors=[10, 5] applies uniformly across all edge types (2 GAT layers).
    """
    return NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        input_nodes=(FedShieldRGAT.TARGET_NODE, input_mask),
        batch_size=batch_size,
        shuffle=shuffle,
    )


# ---------------------------------------------------------------------------
# Warmup: trigger lazy build + reset BN stats
# ---------------------------------------------------------------------------

def initialize_model_weights(
    model: FedShieldRGAT,
    fit_loader: NeighborLoader,
    device: torch.device,
) -> None:
    """
    Trigger the model's lazy parameter build before the optimizer is created.

    FedShieldRGAT builds its sub-modules (input projections, HeteroConv layers,
    residual projection, classifier) on the first forward() call. We run one
    no_grad forward on a real batch so the optimizer constructed afterwards sees
    the complete parameter list. The current model has no BatchNorm, so the old
    reset_bn_stats() step is no longer needed (or defined).
    """
    model.eval()
    warmup_batch = next(iter(fit_loader)).to(device)
    with torch.no_grad():
        model(warmup_batch)
    print(f"  [init] lazy parameter build done  "
          f"num_params={sum(p.numel() for p in model.parameters()):,}")


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def run_train_epoch(
    model: FedShieldRGAT,
    loader: NeighborLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
    scheduler=None,
) -> float:
    """One full pass over fit_loader mini-batches."""
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch)

        # NeighborLoader: seed nodes are the FIRST batch_size rows of .y
        # Remaining rows are sampled neighbors for message passing only.
        seed_n      = batch[FedShieldRGAT.TARGET_NODE].batch_size
        seed_logits = logits[:seed_n]
        seed_labels = batch[FedShieldRGAT.TARGET_NODE].y[:seed_n]

        loss = loss_fn(seed_logits, seed_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_loss    += loss.item() * seed_n
        total_examples += seed_n

    if scheduler is not None:
        scheduler.step()

    return total_loss / max(total_examples, 1)


# ---------------------------------------------------------------------------
# Evaluation epoch
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_eval_epoch(
    model: FedShieldRGAT,
    loader: NeighborLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate over mini-batches; return metrics dict."""
    model.eval()
    all_preds, all_labels, all_scores = [], [], []
    total_loss     = 0.0
    total_examples = 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)

        seed_n      = batch[FedShieldRGAT.TARGET_NODE].batch_size
        seed_logits = logits[:seed_n]
        seed_labels = batch[FedShieldRGAT.TARGET_NODE].y[:seed_n]

        loss = loss_fn(seed_logits, seed_labels)
        total_loss    += loss.item() * seed_n
        total_examples += seed_n

        probs = F.softmax(seed_logits, dim=-1)
        preds = seed_logits.argmax(dim=-1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(seed_labels.cpu().numpy())
        all_scores.append(probs[:, 1].cpu().numpy())

    y_pred  = np.concatenate(all_preds)
    y_true  = np.concatenate(all_labels)
    y_score = np.concatenate(all_scores)

    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auc = 0.0

    f1   = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec  = float(recall_score(y_true, y_pred, zero_division=0))

    if detect_collapse(rec, prec):
        print(f"  ⚠️  COLLAPSE: recall={rec:.4f} precision={prec:.4f} "
              f"AUC={auc:.4f} — model predicting everything as attack.")

    return {
        "loss":         total_loss / max(total_examples, 1),
        "f1":           f1,
        "precision":    prec,
        "recall":       rec,
        "auc_roc":      auc,
        "num_examples": int(total_examples),
    }


# ---------------------------------------------------------------------------
# Full-batch fallback (used when NeighborLoader's compiled sampler is missing)
# ---------------------------------------------------------------------------

def _sampler_available() -> bool:
    """True if NeighborLoader can sample (needs pyg-lib OR torch-sparse)."""
    for mod in ("pyg_lib", "torch_sparse"):
        try:
            __import__(mod)
            return True
        except Exception:
            continue
    return False


def _eval_full(model, data, mask, loss_fn) -> dict:
    """Full-graph forward, metrics on `mask` only."""
    model.eval()
    with torch.no_grad():
        logits = model(data)[mask]
        y = data[FedShieldRGAT.TARGET_NODE].y[mask]
        loss = loss_fn(logits, y)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
    y_true, y_pred = y.cpu().numpy(), preds.cpu().numpy()
    y_score = probs[:, 1].cpu().numpy()
    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auc = 0.0
    return {
        "loss":         float(loss.item()),
        "f1":           float(f1_score(y_true, y_pred, zero_division=0)),
        "precision":    float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":       float(recall_score(y_true, y_pred, zero_division=0)),
        "auc_roc":      auc,
        "num_examples": int(mask.sum().item()),
    }


def _train_full_batch(data, fit_mask, val_mask, test_mask, weight, *,
                      max_epochs, patience, lr, weight_decay, device, verbose) -> dict:
    """Full-batch training of FedShieldRGAT (no NeighborLoader).

    Used when pyg-lib/torch-sparse are unavailable — the same full-batch approach
    M1 uses in eval/m1_cyber/baseline_eval.py. The full graph (275k flow nodes)
    fits in memory, so this is exact, not an approximation. Trains on fit_mask,
    early-stops on val AUC, reports held-out test_mask.
    """
    data = data.to(device)
    y = data[FedShieldRGAT.TARGET_NODE].y
    fit_mask, val_mask, test_mask = fit_mask.to(device), val_mask.to(device), test_mask.to(device)

    model = FedShieldRGAT().to(device)
    with torch.no_grad():            # trigger lazy parameter build
        model(data)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_auc, best_state, best_epoch, no_improve = -1.0, None, -1, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()
        logits = model(data)
        loss = loss_fn(logits[fit_mask], y[fit_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        val = _eval_full(model, data, val_mask, loss_fn)
        history.append({
            "epoch": epoch, "train_loss": float(loss.item()),
            "val_loss": val["loss"], "val_f1": val["f1"], "val_auc_roc": val["auc_roc"],
            "val_recall": val["recall"], "val_precision": val["precision"],
            "epoch_time_s": time.time() - t0,
        })
        if verbose:
            print(f"[epoch {epoch:02d}/{max_epochs}] train_loss={loss.item():.4f}  "
                  f"val_f1={val['f1']:.4f}  val_auc={val['auc_roc']:.4f}  "
                  f"val_prec={val['precision']:.4f}  val_rec={val['recall']:.4f}")
        if val["auc_roc"] > best_val_auc:
            best_val_auc, best_epoch = val["auc_roc"], epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"[early stop] no val_auc improvement for {patience} epochs "
                          f"(best_auc={best_val_auc:.4f} @ epoch {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = _eval_full(model, data, test_mask, loss_fn)
    if verbose:
        print(f"\n[inductive test — held-out test_mask]")
        print(f"  f1={test['f1']:.4f}  precision={test['precision']:.4f}  "
              f"recall={test['recall']:.4f}  auc_roc={test['auc_roc']:.4f}")
        print("  ✅ No collapse detected — model is genuinely discriminating."
              if not detect_collapse(test["recall"], test["precision"])
              else "  ⚠️  WARNING: test metrics show collapse.")

    return {
        "org":            None,
        "f1":             test["f1"],
        "precision":      test["precision"],
        "recall":         test["recall"],
        "auc_roc":        test["auc_roc"],
        "loss":           test["loss"],
        "num_examples":   test["num_examples"],
        "best_epoch":     best_epoch,
        "best_val_auc":   best_val_auc,
        "class_weights":  [round(w, 4) for w in weight.tolist()],
        "stopped_epoch":  history[-1]["epoch"] if history else 0,
        "training_mode":  "full_batch",
        "history":        history,
        "model_state_dict": model.state_dict(),
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_to_convergence(
    data: HeteroData,
    max_epochs: int = 20,
    patience: int = 5,
    batch_size: int = 512,
    num_neighbors: list[int] | None = None,
    lr: float = 0.001,
    weight_decay: float = 5e-4,
    val_frac_of_train: float = 0.1,
    seed: int = 42,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict:
    """
    Full local training loop for a single org's graph.

    Split:
      80% train  -> further split 90/10 -> fit / early-stop validation
      20% test   -> held-out inductive test (never seen during training)

    Early stopping monitors AUC-ROC (not F1):
      F1 can be gamed by all-attack collapse (recall=1, precision=base_rate).
      AUC=0.5 for the degenerate solution — cannot be gamed.

    Returns a dict matching Contract 10 baseline_results.json shape.
    """
    if num_neighbors is None:
        num_neighbors = [10, 5]

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Strip non-tensor metadata so NeighborLoader can slice node stores
    data = strip_non_tensor_node_attrs(data)

    # ---- Inductive split: 80% trainval / 20% held-out test -------------
    trainval_mask, test_mask = make_inductive_split(data, test_frac=0.2, seed=seed)

    trainval_idx  = trainval_mask.nonzero(as_tuple=True)[0].cpu().numpy()
    y_trainval    = data[FedShieldRGAT.TARGET_NODE].y[trainval_idx].cpu().numpy()
    rng           = np.random.default_rng(seed)

    val_idx_list, fit_idx_list = [], []
    for cls in np.unique(y_trainval):
        cls_pos = trainval_idx[y_trainval == cls]
        rng.shuffle(cls_pos)
        n_val = max(1, int(round(len(cls_pos) * val_frac_of_train)))
        val_idx_list.append(cls_pos[:n_val])
        fit_idx_list.append(cls_pos[n_val:])

    fit_idx = np.concatenate(fit_idx_list)
    val_idx = np.concatenate(val_idx_list)

    n_flow   = data[FedShieldRGAT.TARGET_NODE].num_nodes
    fit_mask = torch.zeros(n_flow, dtype=torch.bool)
    val_mask = torch.zeros(n_flow, dtype=torch.bool)
    fit_mask[fit_idx] = True
    val_mask[val_idx] = True

    # Per-org class weights from fit-split labels (weighted CE — matches M1).
    fit_labels = data[FedShieldRGAT.TARGET_NODE].y[fit_idx]
    y_fit    = fit_labels.cpu().numpy()
    n_attack = int((y_fit == 1).sum())
    n_benign = int((y_fit == 0).sum())
    weight   = _class_weight_vector(fit_labels).to(device)

    if verbose:
        print(f"[split] fit={fit_mask.sum().item()}  "
              f"val={val_mask.sum().item()}  "
              f"test(held-out)={test_mask.sum().item()}")
        print(f"[class] fit: benign={n_benign}  attack={n_attack}  "
              f"attack_ratio={n_attack/(n_attack+n_benign):.3f}")
        print(f"[loss] per-org class-weighted CE  weights={[round(w, 4) for w in weight.tolist()]}")

    # NeighborLoader needs a compiled sampler (pyg-lib or torch-sparse). When
    # neither is installed (as in this CPU env), fall back to FULL-BATCH training
    # — the same approach M1 uses in baseline_eval.py. The full graph fits in
    # memory, so this is exact, not an approximation.
    if not _sampler_available():
        if verbose:
            print("[loader] pyg-lib/torch-sparse unavailable -> full-batch training "
                  "(NeighborLoader path skipped; matches M1's full-batch eval).")
        return _train_full_batch(
            data, fit_mask, val_mask, test_mask, weight,
            max_epochs=max_epochs, patience=patience, lr=lr,
            weight_decay=weight_decay, device=device, verbose=verbose,
        )

    # ---- Loaders -------------------------------------------------------
    fit_loader  = build_loader(data, fit_mask,  batch_size, num_neighbors, shuffle=True)
    val_loader  = build_loader(data, val_mask,  batch_size, num_neighbors, shuffle=False)
    test_loader = build_loader(data, test_mask, batch_size, num_neighbors, shuffle=False)

    # ---- Model + loss --------------------------------------------------
    model   = FedShieldRGAT().to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    # Warmup: trigger lazy parameter build before optimizer is created
    if verbose:
        print("[init] Running warmup forward to trigger lazy weight init...")
    initialize_model_weights(model, fit_loader, device)

    # Build optimizer AFTER _build() so parameter list is complete
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    # Linear LR warmup for epoch 1 (reduces loss spike from random init)
    def lr_lambda(epoch):
        return 0.1 if epoch == 0 else 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # ---- Training loop with AUC-based early stopping -------------------
    best_val_auc    = -1.0
    best_state      = None
    best_epoch      = -1
    epochs_no_improve = 0
    history         = []

    for epoch in range(1, max_epochs + 1):
        t0         = time.time()
        train_loss = run_train_epoch(model, fit_loader, optimizer, loss_fn,
                                     device, scheduler=scheduler)
        val_metrics = run_eval_epoch(model, val_loader, loss_fn, device)
        epoch_time  = time.time() - t0

        history.append({
            "epoch":       epoch,
            "train_loss":  train_loss,
            "val_loss":    val_metrics["loss"],
            "val_f1":      val_metrics["f1"],
            "val_auc_roc": val_metrics["auc_roc"],
            "val_recall":  val_metrics["recall"],
            "val_precision": val_metrics["precision"],
            "epoch_time_s": epoch_time,
        })

        if verbose:
            print(
                f"[epoch {epoch:02d}/{max_epochs}] "
                f"train_loss={train_loss:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  "
                f"val_f1={val_metrics['f1']:.4f}  "
                f"val_auc={val_metrics['auc_roc']:.4f}  "
                f"val_prec={val_metrics['precision']:.4f}  "
                f"val_rec={val_metrics['recall']:.4f}  "
                f"({epoch_time:.1f}s)"
            )

        # AUC-based early stopping
        if val_metrics["auc_roc"] > best_val_auc:
            best_val_auc      = val_metrics["auc_roc"]
            best_epoch        = epoch
            best_state        = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                if verbose:
                    print(f"[early stop] no val_auc improvement for {patience} epochs "
                          f"(best_auc={best_val_auc:.4f} @ epoch {best_epoch})")
                break

    # ---- Restore best checkpoint and evaluate on held-out test ---------
    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = run_eval_epoch(model, test_loader, loss_fn, device)

    if verbose:
        print(f"\n[inductive test — unseen 20% of flow nodes]")
        print(f"  f1={test_metrics['f1']:.4f}  "
              f"precision={test_metrics['precision']:.4f}  "
              f"recall={test_metrics['recall']:.4f}  "
              f"auc_roc={test_metrics['auc_roc']:.4f}")
        if detect_collapse(test_metrics["recall"], test_metrics["precision"]):
            print("  ⚠️  WARNING: test metrics show collapse.")
        else:
            print("  ✅ No collapse detected — model is genuinely discriminating.")

    return {
        "org":            None,   # filled by caller
        "f1":             test_metrics["f1"],
        "precision":      test_metrics["precision"],
        "recall":         test_metrics["recall"],
        "auc_roc":        test_metrics["auc_roc"],
        "loss":           test_metrics["loss"],
        "num_examples":   test_metrics["num_examples"],
        "best_epoch":     best_epoch,
        "best_val_auc":   best_val_auc,
        "class_weights":  [round(w, 4) for w in weight.tolist()],
        "stopped_epoch":  history[-1]["epoch"],
        "history":        history,
        "model_state_dict": model.state_dict(),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Day 5: full local training on one org (no federation)"
    )
    parser.add_argument("--graph",        type=str,   default="data/graphs/NF-ToN-IoT-v3/org_a.pt")
    parser.add_argument("--org",          type=str,   default="A", choices=["A", "B", "C"])
    parser.add_argument("--max-epochs",   type=int,   default=20)
    parser.add_argument("--patience",     type=int,   default=5)
    parser.add_argument("--batch-size",   type=int,   default=512,
                        help="Reduce first (not num-neighbors) if NeighborLoader OOMs")
    parser.add_argument("--num-neighbors",type=int,   nargs="+", default=[10, 5])
    parser.add_argument("--lr",           type=float, default=0.001)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument("--out",          type=str,   default="results/day5_local_org_a.json")
    parser.add_argument("--save-model",   type=str,   default=None)
    args = parser.parse_args()

    print(f"Loading graph: {args.graph}")
    data: HeteroData = torch.load(args.graph, weights_only=False)
    print(data)

    result = train_to_convergence(
        data,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        num_neighbors=args.num_neighbors,
        lr=args.lr,
        seed=args.seed,
    )
    result["org"] = args.org

    model_state = result.pop("model_state_dict")
    if args.save_model:
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model_state, args.save_model)
        print(f"Saved best model -> {args.save_model}")

    # Read dataset name from graph metadata (v3 = primary)
    result["dataset"]   = getattr(data, "dataset_name", "NF-ToN-IoT-v3")
    result["model"]     = "local_only_no_federation_day5"
    result["timestamp"] = datetime.now(timezone.utc).isoformat()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults written -> {out_path}")


if __name__ == "__main__":
    main()