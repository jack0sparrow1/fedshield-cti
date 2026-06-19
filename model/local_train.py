"""
model/local_train.py
FedShield-CTI — FedProx Local Training Loop
Owner: M2 (AI/ML)

Provides:
  FocalLoss   — numerically stable focal loss with adaptive alpha
  train_one_round()   — Contract 5 federated-round entry point
  evaluate_one_org()  — Contract 5 evaluation helper

Contract 5 interface is FIXED — do not change return key names without
notifying M4 and M5 (see Breaking Change Rules in interface_contracts.md).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from sklearn.metrics import f1_score
from torch_geometric.data import HeteroData

from model import FedShieldRGAT


# ---------------------------------------------------------------------------
# Numerically stable Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Binary Focal Loss (Lin et al. 2017, RetinaNet).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is the model's estimated probability for the TRUE class.

    Key fix vs. naive implementation:
      Using F.cross_entropy with reduction='none' instead of computing
      log-softmax manually avoids the log(softmax(logit)) numerical issue
      that produces NaN/Inf when logits are large (e.g. 443 as seen in
      the broken training run). F.cross_entropy uses the log-sum-exp trick
      internally and is always numerically stable.

    Args:
        gamma: focusing parameter. 0 = standard cross-entropy.
               2.0 is the value from the RetinaNet paper.
        alpha: weight for the POSITIVE (attack=1) class.
               Use compute_adaptive_alpha() from train_local_full.py,
               not a hardcoded value. For Org A: ~0.20, Org B: ~0.64.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0,1], got {alpha}")
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Args:
            logits:  Tensor[N, 2]  raw class scores (NOT softmax)
            targets: Tensor[N]     int64, values in {0, 1}
        Returns:
            scalar mean focal loss
        """
        # Numerically stable CE per sample: uses log-sum-exp internally
        ce_loss = F.cross_entropy(logits, targets, reduction="none")  # [N]

        # p_t: probability assigned to the TRUE class
        # Clamp to avoid log(0) in the rare case of extreme logits
        with torch.no_grad():
            p_t = torch.exp(-ce_loss).clamp(min=1e-7, max=1.0 - 1e-7)

        # Alpha weighting: alpha for attack (1), (1-alpha) for benign (0)
        alpha_t = torch.where(
            targets == 1,
            torch.full_like(ce_loss, self.alpha),
            torch.full_like(ce_loss, 1.0 - self.alpha),
        )

        focal_weight = alpha_t * (1.0 - p_t) ** self.gamma
        focal_loss   = focal_weight * ce_loss

        return focal_loss.mean()

    def extra_repr(self) -> str:
        return f"gamma={self.gamma}, alpha={self.alpha:.4f}"


# ---------------------------------------------------------------------------
# Contract 5: train_one_round()
# ---------------------------------------------------------------------------

def train_one_round(
    model: FedShieldRGAT,
    data: HeteroData,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    mu: float,
    loss_fn: FocalLoss | None = None,
) -> dict:
    """
    FedProx-regularized local training for one federated round.

    Called by org_client.py / flower_client.py inside fit() per Contract 5.
    Trains for exactly `epochs` local epochs on the full org graph (no
    mini-batching here — batching is handled by the caller via NeighborLoader
    if needed; this function receives an already-loaded batch or full graph).

    FedProx proximal term (Li et al. 2018, arXiv:1812.06127):
        L_total = L_focal + (mu/2) * ||w - w_global||^2

    The global params are captured at the START of this function (before any
    gradient steps) and held fixed — this is the correct FedProx formulation.

    Args:
        model:     FedShieldRGAT instance (already loaded with global weights)
        data:      HeteroData for this org
        optimizer: Adam optimizer (already constructed by caller)
        epochs:    number of local epochs for this round
        mu:        FedProx proximal coefficient (swept: 0.001, 0.01, 0.1, 1)
        loss_fn:   FocalLoss instance (constructed by caller with correct alpha)

    Returns (Contract 5 fixed keys — DO NOT rename without notifying M4/M5):
        {
            "loss":         float,   weighted-average focal loss across epochs
            "f1":           float,   F1 on the full org graph (malicious class)
            "num_examples": int,     len(data["flow_session"].y)
        }
    """
    if loss_fn is None:
        loss_fn = FocalLoss(gamma=2.0, alpha=0.25)

    # Capture global model weights for FedProx proximal term
    global_params = [p.detach().clone() for p in model.parameters()]

    model.train()
    device = next(model.parameters()).device
    data   = data.to(device)

    total_loss     = 0.0
    total_examples = 0

    for epoch in range(epochs):
        optimizer.zero_grad()

        logits = model(data)                              # [N_flow, 2]
        labels = data[FedShieldRGAT.TARGET_NODE].y       # [N_flow]

        focal_loss = loss_fn(logits, labels)

        # FedProx proximal regularization (Contract 5)
        proximal_term = (mu / 2.0) * sum(
            torch.norm(p - p_global) ** 2
            for p, p_global in zip(model.parameters(), global_params)
        )
        total_loss_epoch = focal_loss + proximal_term

        total_loss_epoch.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        n = len(labels)
        total_loss     += focal_loss.item() * n
        total_examples += n

    # ---- Evaluation on full graph (no grad) ----------------------------
    model.eval()
    with torch.no_grad():
        logits = model(data)
        preds  = logits.argmax(dim=-1).cpu().numpy()
        labels = data[FedShieldRGAT.TARGET_NODE].y.cpu().numpy()

    f1 = float(f1_score(labels, preds, zero_division=0))

    return {
        "loss":         total_loss / max(total_examples, 1),
        "f1":           f1,
        "num_examples": int(len(data[FedShieldRGAT.TARGET_NODE].y)),
    }


# ---------------------------------------------------------------------------
# Contract 5: evaluate_one_org()
# ---------------------------------------------------------------------------

def evaluate_one_org(
    model: FedShieldRGAT,
    data: HeteroData,
    loss_fn: FocalLoss | None = None,
) -> dict:
    """
    Full-graph evaluation on one org's HeteroData.

    Returns (Contract 5 fixed keys — DO NOT rename without notifying M4/M5):
        {
            "f1":           float,
            "precision":    float,
            "recall":       float,
            "auc_roc":      float,
            "loss":         float,
            "num_examples": int,
        }
    """
    from sklearn.metrics import (
        precision_score, recall_score, roc_auc_score
    )

    if loss_fn is None:
        loss_fn = FocalLoss(gamma=2.0, alpha=0.25)

    model.eval()
    device = next(model.parameters()).device
    data   = data.to(device)

    with torch.no_grad():
        logits = model(data)
        labels_t = data[FedShieldRGAT.TARGET_NODE].y
        loss     = loss_fn(logits, labels_t).item()
        probs    = F.softmax(logits, dim=-1)
        preds    = logits.argmax(dim=-1).cpu().numpy()
        labels   = labels_t.cpu().numpy()
        scores   = probs[:, 1].cpu().numpy()

    try:
        auc = float(roc_auc_score(labels, scores))
    except ValueError:
        auc = 0.0

    return {
        "f1":           float(f1_score(labels, preds, zero_division=0)),
        "precision":    float(precision_score(labels, preds, zero_division=0)),
        "recall":       float(recall_score(labels, preds, zero_division=0)),
        "auc_roc":      auc,
        "loss":         loss,
        "num_examples": int(len(labels)),
    }