"""
model/local_train.py
FedShield-CTI  —  Local Training Loop (FedProx + Focal Loss)
Owner: M2 (AI/ML)

This module owns:
  - Focal loss implementation (γ=2, α=0.25)
  - train_one_round()  — called by M4/M5 Flower clients each federated round
  - evaluate_one_org() — called by M1/M4 eval scripts

Contract refs
-------------
Contract 5 : train_one_round() return keys {loss, f1, num_examples}
Contract 5 : evaluate_one_org() return keys {f1, precision, recall, auc_roc, loss, num_examples}
Contract 5 : num_examples = len(data["flow_session"].y)
Contract 5 : FedProx proximal term formula (µ/2 * Σ ||p - p_global||²)

Loss choice
-----------
Focal loss (Lin et al., 2017, arXiv:1708.02002) is used instead of cross-entropy
because the dataset has 63.99% attack / 36.01% benign imbalance.  The γ=2 term
down-weights easy examples so the model focuses on hard-to-classify samples.
α=0.25 further down-weights the dominant attack class at the loss level.

> Better alternative considered: class-balanced focal loss (CB-Focal, Cui et al.
> 2019, arXiv:1901.05555) — uses effective number of samples instead of fixed α.
> Recommendation: use plain focal loss for now (matches the plan); add CB-Focal
> as an ablation in the paper if reviewers question the α choice.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import numpy as np

from model import FedShieldRGAT


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Focal loss for binary / multi-class classification.
    Lin et al. (2017) — arXiv:1708.02002

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Args:
        gamma : focusing parameter (default 2.0)
        alpha : class weight for the positive (malicious) class.
                Scalar → applied to class-1.  None → uniform weights.
        reduction : 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = 0.25,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Args:
            logits  : Tensor[N, C]  raw class scores (NOT softmaxed)
            targets : Tensor[N]     int64 class indices
        """
        # Cross-entropy gives -log(p_t)
        ce_loss = F.cross_entropy(logits, targets, reduction="none")   # [N]

        # p_t = exp(-ce_loss)  (probability of the true class)
        p_t = torch.exp(-ce_loss)

        # Focal factor (1 - p_t)^gamma
        focal_factor = (1.0 - p_t) ** self.gamma

        # α weighting
        if self.alpha is not None:
            # Build per-sample weight: α for class 1, (1-α) for class 0
            alpha_t = torch.where(
                targets == 1,
                torch.full_like(ce_loss, self.alpha),
                torch.full_like(ce_loss, 1.0 - self.alpha),
            )
        else:
            alpha_t = torch.ones_like(ce_loss)

        focal_loss = alpha_t * focal_factor * ce_loss   # [N]

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# ---------------------------------------------------------------------------
# Train one federated round
# ---------------------------------------------------------------------------

def train_one_round(
    model: FedShieldRGAT,
    data: HeteroData,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    mu: float,
    device: torch.device | None = None,
) -> dict:
    """
    Run `epochs` local training steps with FedProx regularization.

    Called by M4's org_client.py and M5's flower_client.py inside fit().

    Args:
        model     : FedShieldRGAT (should already have global params loaded)
        data      : HeteroData for this org (M1 Contract 2 schema)
        optimizer : torch.optim.Optimizer (Adam recommended, lr=0.001)
        epochs    : number of local epochs per round (default 5 per plan)
        mu        : FedProx proximal coefficient µ ∈ {0.001, 0.01, 0.1, 1}
        device    : if None, inferred from data["flow_session"].x

    Returns:
        {
            "loss":         float  — final epoch average focal + proximal loss
            "f1":           float  — macro F1 on this org's training set
            "num_examples": int    — len(data["flow_session"].y)
        }
    """
    if device is None:
        device = data[FedShieldRGAT.TARGET_NODE].x.device

    model = model.to(device)
    data  = _move_data(data, device)

    model.train()
    loss_fn = FocalLoss(gamma=2.0, alpha=0.25)

    # Snapshot global parameters for FedProx proximal term
    # (capture BEFORE any local update)
    global_params = [p.detach().clone() for p in model.parameters()]

    labels = data[FedShieldRGAT.TARGET_NODE].y   # Tensor[N_flow]

    final_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        logits = model(data)   # Tensor[N_flow, 2]

        # ---- Focal loss ---------------------------------------------------
        focal_loss_val = loss_fn(logits, labels)

        # ---- FedProx proximal term ----------------------------------------
        # (µ/2) * Σ_l ||w_l - w_l^global||²
        # This pulls local weights toward the global model, stabilizing
        # training under non-IID data distributions.
        proximal_term = torch.tensor(0.0, device=device)
        for p_local, p_global in zip(model.parameters(), global_params):
            proximal_term = proximal_term + torch.norm(p_local - p_global.to(device)) ** 2
        proximal_term = (mu / 2.0) * proximal_term

        total_loss = focal_loss_val + proximal_term
        total_loss.backward()

        # Gradient clipping — prevents exploding gradients in deep GAT stacks
        # (Better practice than in the plan, no accuracy cost)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        final_loss = total_loss.item()

        # Track predictions for last epoch F1
        if epoch == epochs - 1:
            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

    # Compute F1 on training set (informational — not used for aggregation weight)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    train_f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "loss":         final_loss,
        "f1":           train_f1,
        "num_examples": int(len(labels)),
    }


# ---------------------------------------------------------------------------
# Evaluate one org
# ---------------------------------------------------------------------------

def evaluate_one_org(
    model: FedShieldRGAT,
    data: HeteroData,
    device: torch.device | None = None,
) -> dict:
    """
    Evaluate the model on one org's full graph (no mini-batching).

    Called by M1's baseline eval and M4's full_comparison.py.

    Returns:
        {
            "f1":           float
            "precision":    float
            "recall":       float
            "auc_roc":      float
            "loss":         float
            "num_examples": int
        }
    """
    if device is None:
        device = data[FedShieldRGAT.TARGET_NODE].x.device

    model = model.to(device)
    data  = _move_data(data, device)

    model.eval()
    loss_fn = FocalLoss(gamma=2.0, alpha=0.25)

    labels = data[FedShieldRGAT.TARGET_NODE].y

    with torch.no_grad():
        logits = model(data)
        loss   = loss_fn(logits, labels).item()
        probs  = F.softmax(logits, dim=-1)
        preds  = logits.argmax(dim=-1)

    y_true  = labels.cpu().numpy()
    y_pred  = preds.cpu().numpy()
    y_score = probs[:, 1].cpu().numpy()   # probability of malicious class

    f1        = float(f1_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall    = float(recall_score(y_true, y_pred, zero_division=0))

    # AUC-ROC: guard against single-class edge case
    try:
        auc_roc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auc_roc = 0.0   # only one class present in this org slice

    return {
        "f1":           f1,
        "precision":    precision,
        "recall":       recall,
        "auc_roc":      auc_roc,
        "loss":         loss,
        "num_examples": int(len(labels)),
    }


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _move_data(data: HeteroData, device: torch.device) -> HeteroData:
    """Move all tensors in a HeteroData object to the given device."""
    return data.to(device)