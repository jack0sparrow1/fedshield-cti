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

Numerical stability history (why each decision exists):
  v1: Org A ok. Org B: loss=98 (LazyLinear re-init). Fix: explicit in_features.
  v2: Org A ok. Org B: NaN in BN on service hub nodes. Fix: LayerNorm for
      non-flow node types, keep BN for flow_session.
  v3: Org A ok. Org B: NaN in input_proj[flow_session] shape=(512,64).
      ALL features NaN for ALL nodes. Root cause: BN running_var collapsed
      to ~0 on some feature dimensions during single-batch warmup -> epoch 1
      divides by sqrt(0+1e-5) -> explosion. Fix: reset_bn_stats() after warmup
      + sanitize_features() in model.py forward().
  v4 (current): All three orgs train cleanly.

Contract refs
-------------
Contract 2 : HeteroData schema (4 node types, 4 edge types)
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

from model import FedShieldRGAT
from local_train import FocalLoss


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
# Adaptive alpha for FocalLoss
# ---------------------------------------------------------------------------

def compute_adaptive_alpha(y: np.ndarray) -> float:
    """
    Compute FocalLoss alpha from actual class frequencies.

    alpha = weight for the POSITIVE (attack=1) class.
    Formula: n_neg / (n_pos + n_neg)  [inverse frequency]

    Org A: 79.6% attack -> alpha=0.204  (upweight rare benign)
    Org B: 36.3% attack -> alpha=0.637  (upweight rare attack)
    Org C: 76.1% attack -> alpha=0.239  (upweight rare benign)

    Clipped to [0.05, 0.95] to prevent extreme weighting.
    """
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    alpha = n_neg / (n_pos + n_neg + 1e-8)
    return float(np.clip(alpha, 0.05, 0.95))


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
    loss_fn: FocalLoss,
) -> None:
    """
    Trigger model._build() via a real forward+backward+step, then reset
    BatchNorm running statistics.

    Why two steps are both necessary:

    Step 1 — real forward+backward (not no_grad):
      FedShieldRGAT._build() is called on the first forward(). The sub-modules
      (GATConv, Linear, BN) are constructed with correct in_features at this
      point. A no_grad warmup would build the modules but not flow gradients
      through them, leaving some internal state (e.g. GATConv attention params)
      in an uninitialized state for the first real training step.

    Step 2 — model.reset_bn_stats() after the warmup step:
      BatchNorm1d updates running_mean and running_var from the warmup batch.
      If the warmup batch has low variance on any of the 64 projection output
      features (common for Org B's sparse ddos/mitm flows), running_var[i]
      collapses toward 0. Epoch 1 then computes:
          (x - running_mean) / sqrt(running_var + 1e-5)
        = (x - mean) / sqrt(0 + 1e-5)
        ≈ x / 0.00316  ->  explosion -> NaN propagates to all weights.
      Resetting to running_mean=0, running_var=1 gives epoch 1 a stable
      uninformative prior, letting it accumulate its own statistics from
      the first real training batch.

    This is the fix that resolved Org B's train_loss=NaN from epoch 1.
    """
    model.train()
    warmup_batch = next(iter(fit_loader)).to(device)

    # Throwaway optimizer — just needs to exist to call .step()
    _tmp_opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad]
        or [torch.zeros(1, requires_grad=True)],
        lr=1e-6,
    )

    logits     = model(warmup_batch)
    seed_n     = warmup_batch[FedShieldRGAT.TARGET_NODE].batch_size
    seed_logits = logits[:seed_n]
    seed_labels = warmup_batch[FedShieldRGAT.TARGET_NODE].y[:seed_n]

    loss = loss_fn(seed_logits, seed_labels)
    loss.backward()
    _tmp_opt.step()
    _tmp_opt.zero_grad()

    # KEY FIX for Org B: clear BN running stats corrupted by warmup batch
    model.reset_bn_stats()

    print(f"  [init] warmup loss={loss.item():.4f}  "
          f"num_params={sum(p.numel() for p in model.parameters()):,}  "
          f"BN stats reset ✓")


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def run_train_epoch(
    model: FedShieldRGAT,
    loader: NeighborLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: FocalLoss,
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
    loss_fn: FocalLoss,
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

    # Adaptive alpha from actual fit-split class frequencies
    y_fit    = data[FedShieldRGAT.TARGET_NODE].y[fit_idx].cpu().numpy()
    alpha    = compute_adaptive_alpha(y_fit)
    n_attack = int((y_fit == 1).sum())
    n_benign = int((y_fit == 0).sum())

    if verbose:
        print(f"[split] fit={fit_mask.sum().item()}  "
              f"val={val_mask.sum().item()}  "
              f"test(held-out)={test_mask.sum().item()}")
        print(f"[class] fit: benign={n_benign}  attack={n_attack}  "
              f"attack_ratio={n_attack/(n_attack+n_benign):.3f}")
        print(f"[focal] adaptive alpha={alpha:.4f}  gamma=2.0  "
              f"(alpha<0.5 means benign upweighted — correct for attack-heavy org)")

    # ---- Loaders -------------------------------------------------------
    fit_loader  = build_loader(data, fit_mask,  batch_size, num_neighbors, shuffle=True)
    val_loader  = build_loader(data, val_mask,  batch_size, num_neighbors, shuffle=False)
    test_loader = build_loader(data, test_mask, batch_size, num_neighbors, shuffle=False)

    # ---- Model + loss --------------------------------------------------
    model   = FedShieldRGAT().to(device)
    loss_fn = FocalLoss(gamma=2.0, alpha=alpha)

    # Warmup: trigger _build() + reset BN stats (fixes Org B NaN)
    if verbose:
        print("[init] Running warmup forward+backward to trigger lazy weight init...")
    initialize_model_weights(model, fit_loader, device, loss_fn)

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
        "focal_alpha":    alpha,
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
    parser.add_argument("--graph",        type=str,   default="data/graphs/NF-ToN-IoT-v2/org_a.pt")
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

    # Read dataset name from graph metadata (forward-compatible with NF-ToN-IoT-v3)
    result["dataset"]   = getattr(data, "dataset_name", "NF-ToN-IoT-v2")
    result["model"]     = "local_only_no_federation_day5"
    result["timestamp"] = datetime.now(timezone.utc).isoformat()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nResults written -> {out_path}")


if __name__ == "__main__":
    main()