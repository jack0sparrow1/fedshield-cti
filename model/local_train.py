"""
model/local_train.py
FedShield-CTI — FedProx Local Training Loop
Owner: M2 (AI/ML)

Provides:
  FocalLoss            — numerically stable focal loss with adaptive alpha
  train_one_round()    — Contract 5 federated-round entry point
  evaluate_one_org()   — Contract 5 evaluation helper

Contract 5 interface is FIXED — train_one_round(model, data, optimizer,
epochs, mu) -> dict and evaluate_one_org(model, data) -> dict. Do not add
or rename parameters/return keys without notifying M4 and M5 (see Breaking
Change Rules in interface_contracts.md). round_id/org context for the
monitor is passed via the `monitor` object's own constructor, NOT as new
function params on train_one_round() — this keeps the public signature
byte-for-byte stable even though monitoring is now wired in.

Node/edge types (4 each — fixed, per NF-ToN-IoT-v2_graph_handoff.md):
  Nodes : ip, flow_session, service, mitre_technique
  Edges : communicates_with, generates, uses, maps_to
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch_geometric.data import HeteroData

from model import FedShieldRGAT
from model.training_monitor import LocalTrainingMonitor

logger = logging.getLogger("fedshield.local_train")


# ---------------------------------------------------------------------------
# Lazy-init helper — exported for callers (smoke tests, org_client.py, etc.)
# ---------------------------------------------------------------------------

def ensure_initialized(model: FedShieldRGAT, data: HeteroData) -> FedShieldRGAT:
    """
    Force FedShieldRGAT's lazy initialization to run, if it hasn't already.

    WHY THIS EXISTS: FedShieldRGAT defers building its layers (input
    projections, GATConv layers, classifier) until the first forward()
    call, because layer dimensions depend on the input graph's feature
    shapes (see model.py's _lazy_init). Before that first forward() call,
    model.parameters() returns an EMPTY iterator.

    Any code that does `torch.optim.Adam(model.parameters(), ...)` BEFORE
    a forward pass will fail with:
        ValueError: optimizer got an empty parameter list

    This is not a bug in Adam, FedShieldRGAT, or train_one_round() — it's
    a real ordering requirement of lazy-init models. train_one_round()
    itself handles this correctly internally (it forces lazy-init before
    snapshotting FedProx's global_params), but the OPTIMIZER is
    constructed by the CALLER, before train_one_round() is ever invoked —
    so the caller must also ensure lazy-init has happened first.

    Call this once, immediately after constructing the model and BEFORE
    constructing the optimizer:

        model = FedShieldRGAT()
        ensure_initialized(model, data)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    Returns the same model instance (for chaining), already initialized.
    """
    if not model._built:
        with torch.no_grad():
            model(data)

    return model


# ---------------------------------------------------------------------------
# Numerically stable Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Binary Focal Loss (Lin et al. 2017, RetinaNet).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where p_t is the model's estimated probability for the TRUE class.

    Key correctness properties (do not simplify away — see history):
      1. Uses F.cross_entropy with reduction='none' instead of computing
         log-softmax manually. F.cross_entropy uses the log-sum-exp trick
         internally and is numerically stable even with large logits.
      2. p_t is clamped to [1e-7, 1-1e-7] to avoid degenerate gradients at
         the extremes.
      3. alpha is CLASS-CONDITIONAL: alpha for the positive (attack=1)
         class, (1-alpha) for the negative (benign=0) class — this is the
         actual Lin et al. formula and is what gives focal loss its
         imbalance-handling property. A flat alpha applied to every sample
         regardless of class is NOT focal loss — it degenerates to a
         constant rescaling of cross-entropy and loses the imbalance
         correction, which matters given Org A's ~79.6% attack rate.

    Args:
        gamma: focusing parameter. 0 = standard cross-entropy.
               2.0 is the value from the RetinaNet paper.
        alpha: weight for the POSITIVE (attack=1) class.
               Use compute_adaptive_alpha(), not a hardcoded value.
               For Org A: ~0.20, Org B: ~0.64.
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
        ce_loss = F.cross_entropy(logits, targets, reduction="none")  # [N]

        with torch.no_grad():
            p_t = torch.exp(-ce_loss).clamp(min=1e-7, max=1.0 - 1e-7)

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
    monitor: Optional[LocalTrainingMonitor] = None,
) -> dict:
    """
    FedProx-regularized local training for one federated round.

    Called by org_client.py / flower_client.py inside fit() per Contract 5.

    FedProx proximal term (Li et al. 2018, arXiv:1812.06127):
        L_total = L_focal + (mu/2) * ||w - w_global||^2

    The global params are captured at the START of this function — AFTER
    ensuring the model has been lazy-initialized at least once. If this is
    the model's first-ever forward pass (fresh model, round 1),
    model.parameters() is empty until FedShieldRGAT._lazy_init() runs
    inside forward(). Snapshotting before that point makes the proximal
    term silently zero for the entire round (zip() over an empty list),
    defeating FedProx on round 1 with no error or warning. We force
    lazy-init with a throwaway forward pass first if needed.

    Args:
        model:     FedShieldRGAT instance (already loaded with global weights)
        data:      HeteroData for this org
        optimizer: Adam optimizer (already constructed by caller)
        epochs:    number of local epochs for this round
        mu:        FedProx proximal coefficient (swept: 0.001, 0.01, 0.1, 1)
        loss_fn:   FocalLoss instance (constructed by caller with correct alpha)
        monitor:   LocalTrainingMonitor instance. If None, a default one is
                   created (org="?", round_id=0) — pass an explicit instance
                   from the caller for meaningful logging context.

    Returns (Contract 5 fixed keys — DO NOT rename without notifying M4/M5):
        {
            "loss":         float,   weighted-average focal loss across epochs
            "f1":           float,   F1 on the full org graph (malicious class)
            "num_examples": int,     len(data["flow_session"].y)
        }
    """
    if loss_fn is None:
        loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
    if monitor is None:
        monitor = LocalTrainingMonitor(org="?", round_id=0)

    device = next(model.parameters()).device if model._built else (
        data[FedShieldRGAT.TARGET_NODE].x.device
    )
    data = data.to(device)

    # Ensure lazy-init has happened BEFORE snapshotting global_params (see
    # docstring above for why this ordering matters).
    if not model._built:
        with torch.no_grad():
            model(data)  # triggers _lazy_init(); throwaway forward pass

    global_params = [p.detach().clone() for p in model.parameters()]

    model.train()

    total_loss     = 0.0
    total_examples = 0

    for epoch in range(epochs):
        optimizer.zero_grad()

        logits = model(data)                              # [N_flow, 2]
        labels = data[FedShieldRGAT.TARGET_NODE].y         # [N_flow]

        focal_loss = loss_fn(logits, labels)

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

        # Epoch-level monitoring: NaN/Inf + explosion + stagnation
        abort = monitor.step(epoch, total_loss_epoch.item())
        if abort:
            logger.error(
                "[Org %s | Round %d] Aborting training after epoch %d due to divergence.",
                monitor.org, monitor.round_id, epoch,
            )
            break

    # Structural oversmoothing check using Contract 4's _last_embeddings,
    # populated by the forward() call(s) above.
    monitor.check_oversmoothing(model._last_embeddings)

    # ---- Evaluation on full graph (no grad) ----------------------------
    model.eval()
    with torch.no_grad():
        logits = model(data)
        preds  = logits.argmax(dim=-1).cpu().numpy()
        labels = data[FedShieldRGAT.TARGET_NODE].y.cpu().numpy()

    f1 = float(f1_score(labels, preds, zero_division=0))

    logger.info(
        "[Org %s | Round %d] Training done — Loss=%.6f  F1=%.4f",
        monitor.org, monitor.round_id,
        total_loss / max(total_examples, 1), f1,
    )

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