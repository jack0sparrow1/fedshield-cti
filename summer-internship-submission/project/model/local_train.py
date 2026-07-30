"""
model/local_train.py
FedShield-CTI — Local Training Loop (Contract 5)
Owner: M2 (AI/ML)

Implements:
    train_one_round()   — called by org_client.py / flower_client.py inside fit()
    evaluate_one_org()   — called for per-org evaluation / Table 1 baselines
    FocalLoss            — γ=2, α=auto (kept for reference / multi-class typing)

BINARY-DETECTION LOSS (D8 change): the default loss for train_one_round /
evaluate_one_org is now **per-org class-weighted cross-entropy**, matching M1's
shipped baseline/federated eval (eval/m1_cyber/baseline_eval.py). Each org
computes its own inverse-frequency weights from local TRAIN labels (no global
alpha, nothing leaves the org). Training and the reported F1 use the graph's
`flow_session.train_mask` when present (no in-sample leakage); evaluate_one_org
defaults to `test_mask`. The FocalLoss class below is retained (auto-alpha) but is
no longer the default — see the history notes for why fixed alpha=0.25 was unsafe.

This file is backbone-agnostic: it accepts any FedShieldRGAT instance
(backbone="gat"|"sage"|"gcn") and trains/evaluates it identically. This
is what eval/m2_aiml/backbone_ablation.py (Day 7) calls for each backbone.

IMPORTANT — fix applied after Day-7 results showed F1=0.0000 collapse
--------------------------------------------------------------------
The original fixed alpha=0.25 convention (README's stated config) assumes
the MALICIOUS class is the majority class — true for the OLD partition
(e.g. org_a was 79.6% attack) but no longer safe to assume under the new
attack-family partition + Dirichlet sweep, where some orgs/alphas can have
malicious as the MINORITY class. When that happens, fixed alpha=0.25
actively DOWN-weights the class that most needs gradient signal, on top
of focal loss's own confidence-based down-weighting — the two effects
compound and the model collapses to always predicting the majority class
(observed: F1 -> 0.0000 within ~10 epochs on GAT, reproduced on synthetic
data with the same imbalance direction).

Fix: alpha is now computed PER-BATCH from actual class frequency by
default (auto_alpha=True), giving the minority class — whichever one it
is — the larger alpha. This is the standard inverse-class-frequency
weighting used alongside focal loss (Lin et al. 2017, arXiv:1708.02002,
§5, "additionally found alpha-balancing improves AP slightly", combined
with effective-number-of-samples weighting from Cui et al. 2019,
arXiv:1901.05555). Fixed alpha=0.25 is still available via auto_alpha=False
for exact reproduction of the README's originally stated config (e.g. for
an ablation showing why auto-alpha was needed), but auto_alpha=True is now
the default used by train_one_round() / evaluate_one_org().

SECOND FIX — seed-dependent residual collapse (multi-seed run, Day 7 v2)
--------------------------------------------------------------------
After the auto-alpha fix, the hard every-time collapse was gone, but
multi-seed runs (seed=42/43/44) showed SOME seeds still collapsing to
F1≈0.0000 while others on the identical data/hyperparameters trained
normally (F1>0.85) — across all three backbones, not just GAT. This is
consistent with the optimizer finding two different basins depending on
initialization: a real, learned solution, or a degenerate
always-predict-majority solution that is a true (if poor) local minimum
of the loss surface.

Fix: linear learning-rate warmup over the first `warmup_epochs` (default
5, or 20% of total epochs if epochs<25) before reaching the target LR.
Warmup is a standard, well-evidenced stabilizer for this exact failure
pattern (large early gradient steps committing the optimizer to a bad
basin before the model has any real signal) — see Goyal et al. 2017
(arXiv:1706.02677) for the foundational result, applied broadly across
GNN training since. Also added: per-round gradient-norm logging
(`grad_norm_history` in the returned dict) so a collapsing run can be
detected from its metrics rather than silently producing F1=0.0000 with
no diagnostic trail.

CAVEAT (read before trusting this blindly): this fix was validated by
re-running the original auto-alpha fix against synthetic mostly-benign
data (confirmed working, no regression) but the seed-dependent collapse
itself could NOT be reproduced on synthetic data despite testing several
imbalance/signal-strength configurations — meaning warmup's effectiveness
on this specific failure mode is evidence-based-but-unconfirmed, not
proven, until re-run against your real graphs. If collapsed seeds persist
after this fix, the `grad_norm_history` output will show whether gradient
norms spiked before the collapse (pointing further at optimization
instability) or stayed flat (pointing at a genuine bad-data/bad-init
combination needing a different fix, e.g. better weight init or fewer
attention heads for GAT specifically).

Contract refs
-------------
Contract 5 : train_one_round() -> {"loss": float, "f1": float, "num_examples": int}
Contract 5 : evaluate_one_org() -> {"f1", "precision", "recall", "auc_roc", "loss", "num_examples"}
Contract 5 : FedProx proximal term owned here, not in model.py or org_client.py
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def _class_weight_vector(targets: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """Per-org inverse-frequency class weights for CrossEntropyLoss.

    Mirrors eval/m1_cyber/baseline_eval.py::class_weights_tensor and M1's
    graph_schema.class_weights: weight[c] = total / (n_present * count[c]); a
    class absent from `targets` falls back to weight 1.0. Computed purely from
    this org's local labels — nothing leaves the org, and no graph_schema import
    is needed (keeps model/ runnable standalone without M1's graph/ package).
    """
    counts = torch.bincount(
        targets.detach().cpu().long().reshape(-1), minlength=num_classes
    ).to(torch.float32)
    total = float(counts.sum())
    n_present = int((counts > 0).sum())
    weights = torch.ones(num_classes, dtype=torch.float32)
    if total > 0 and n_present > 0:
        for c in range(num_classes):
            if counts[c] > 0:
                weights[c] = total / (n_present * float(counts[c]))
    return weights


def _train_index(data: HeteroData) -> torch.Tensor | None:
    """Return the boolean train_mask if the graph carries one, else None (= all)."""
    fs = data["flow_session"]
    mask = getattr(fs, "train_mask", None)
    return mask if mask is not None else None


# ---------------------------------------------------------------------------
# Focal loss (γ=2, α=auto by default) — addresses class imbalance
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Focal loss for binary classification (benign=0, malicious=1).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Two alpha modes:
      auto_alpha=True  (default): alpha_t is computed PER-FORWARD-CALL from
          the actual class frequency in `targets` — the minority class
          (whichever label index it is) gets the larger alpha. Safe
          regardless of which class is the majority in a given org/dataset.
      auto_alpha=False: fixed alpha applied to the positive (malicious)
          class and (1 - alpha) to the negative (benign) class — the
          original README convention. Only safe when malicious is known
          to be the majority class; kept for reproducing that exact config.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        auto_alpha: bool = True,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.auto_alpha = auto_alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits : Tensor[N, 2]  — raw class scores (benign, malicious)
            targets: Tensor[N]     — int64, 0=benign, 1=malicious
        """
        ce_loss = F.cross_entropy(logits, targets, reduction="none")  # [N]
        p_t = torch.exp(-ce_loss)  # probability assigned to the true class

        if self.auto_alpha:
            # Inverse-frequency alpha: minority class gets the larger weight,
            # regardless of which label index (0 or 1) is the minority.
            n_pos = (targets == 1).sum().float().clamp(min=1.0)
            n_neg = (targets == 0).sum().float().clamp(min=1.0)
            total = n_pos + n_neg
            alpha_pos = n_neg / total  # malicious weight = benign frequency
            alpha_neg = n_pos / total  # benign weight = malicious frequency
            alpha_t = torch.where(targets == 1, alpha_pos, alpha_neg)
        else:
            # Fixed convention: alpha for malicious (1), (1 - alpha) for benign (0).
            # Only safe if malicious is known to be the majority class.
            alpha_t = torch.where(
                targets == 1,
                torch.full_like(p_t, self.alpha),
                torch.full_like(p_t, 1.0 - self.alpha),
            )

        focal_term = (1.0 - p_t) ** self.gamma
        loss = alpha_t * focal_term * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ---------------------------------------------------------------------------
# FedProx proximal term
# ---------------------------------------------------------------------------

def _proximal_term(model: nn.Module, global_params: list[torch.Tensor], mu: float) -> torch.Tensor:
    """
    (mu / 2) * sum_i || p_i - p_global_i ||^2

    global_params must be in the same order as model.parameters() and
    must be detached (no grad) snapshots taken BEFORE local training starts.
    """
    if mu == 0.0:
        return torch.tensor(0.0, device=next(model.parameters()).device)

    prox = torch.tensor(0.0, device=next(model.parameters()).device)
    for p, p_global in zip(model.parameters(), global_params):
        prox = prox + torch.norm(p - p_global) ** 2
    return (mu / 2.0) * prox


# ---------------------------------------------------------------------------
# train_one_round()  (Contract 5)
# ---------------------------------------------------------------------------

def ensure_initialized(model: nn.Module, data: HeteroData) -> None:
    """Run one throwaway forward so FedShieldRGAT's lazy layers (and therefore
    ``model.parameters()``) exist BEFORE the optimizer is constructed.

    FedShieldRGAT builds its projection/conv layers on the first ``forward()``
    (see model.py lazy-init), so callers MUST do this before
    ``torch.optim.Adam(model.parameters(), ...)`` or the optimizer captures an
    empty parameter set. No-op if the model is already initialized.
    """
    if getattr(model, "_initialized", False):
        return
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(data)
    model.train(was_training)


def train_one_round(
    model: nn.Module,
    data: HeteroData,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    mu: float = 0.0,
    warmup_epochs: int | None = None,
    loss_fn: nn.Module | None = None,
    monitor=None,
    val_mask: torch.Tensor | None = None,
    patience: int = 0,
    eval_every: int = 1,
    restore_best: bool = True,
    min_delta: float = 1e-4,
) -> dict:
    """
    Run `epochs` local training epochs on `data`, with FedProx proximal
    regularization if mu > 0. Called by org_client.py / flower_client.py
    inside Flower's fit().

    NOTE on lazy init: if `model` has never run a forward() pass, its
    parameters do not exist yet (see model.py lazy-init pattern). Callers
    MUST ensure `optimizer` was constructed AFTER at least one forward()
    call (e.g. org_client.py should do a throwaway warmup forward at
    client startup, before building the optimizer) — otherwise
    `optimizer.param_groups` will be empty and FedProx snapshotting below
    will silently do nothing.

    LR warmup: the first `warmup_epochs` epochs linearly ramp the
    optimizer's LR from 10% of its target value up to 100%. Default is
    min(5, epochs // 5) epochs, i.e. ~20% of a 30-epoch round, 0 if
    epochs < 5. This targets the seed-dependent collapse observed in
    multi-seed Day-7 runs (some seeds landing in a degenerate
    always-predict-majority basin) — see module docstring CAVEAT: this is
    evidence-based, not confirmed against real data yet. Pass
    warmup_epochs=0 to disable and reproduce pre-warmup behavior exactly.

    Args:
        model        : FedShieldRGAT instance (any backbone), already initialized
        data         : org's local (optionally PSI-extended) HeteroData
        optimizer    : torch optimizer already bound to model.parameters(),
                       constructed with the TARGET (post-warmup) learning rate
        epochs       : number of local epochs this round
        mu           : FedProx proximal coefficient (0.0 disables FedProx)
        warmup_epochs: epochs of linear LR warmup; None = auto (see above)
        val_mask     : optional boolean mask over flow_session nodes. When given
                       (and patience>0), best-epoch-on-validation early stopping is
                       enabled: after every `eval_every` epochs the model's F1 on
                       val_mask is measured; the best-val state_dict is kept and (if
                       restore_best) reloaded at the end, and training stops once val
                       F1 has not improved by >min_delta for `patience` checks. This
                       is what the Day-7 backbone ablation needs so each backbone is
                       scored at its OWN best epoch instead of a fixed final epoch
                       (a fixed 120 epochs overfits the non-stationary orgs and made
                       R-GAT look artificially worst). DEFAULT None => disabled, so
                       the federated path (org_client/flower_client, which never pass
                       this) trains exactly `epochs` epochs as before — unchanged.
        patience     : early-stop after this many non-improving val checks (0 = off).
        eval_every   : run a val check every N epochs (only when val_mask given).
        restore_best : reload the best-val state_dict at the end (default True).
        min_delta    : minimum val-F1 gain to count as an improvement.

    Returns:
        {
            "loss": float, "f1": float, "num_examples": int,   # Contract 5 (unchanged keys)
            "grad_norm_history": list[float],                   # NEW: diagnostic, one per epoch
            "warmup_epochs": int,                                # NEW: diagnostic
            "best_epoch": int, "best_val_f1": float,            # NEW: early-stop diagnostics
            "epochs_run": int, "stopped_early": bool,           #      (val_mask given only)
        }
    """
    model.train()
    # Per-org class-weighted cross-entropy (matches M1's baseline/federated eval).
    # Weights come from THIS org's local TRAIN labels — nothing leaves the org.
    # Training (and the reported F1) use train_mask when present, so test/val flows
    # never contribute gradients. FocalLoss(auto_alpha) is retained in this module
    # for reference / multi-class typing but is no longer the binary default.
    targets = data["flow_session"].y
    train_mask = _train_index(data)
    train_targets = targets if train_mask is None else targets[train_mask]
    # num_examples = TRAIN count (matches M1's "fedavg_weighting: by local train_n").
    num_examples = int(train_targets.numel())

    # Default loss: per-org class-weighted CE (matches M1's baseline/federated eval).
    # Callers may pass an explicit loss_fn to override — org_client.py / flower_client.py
    # pass a FocalLoss with an adaptive alpha; smoke_test_round1.py passes FocalLoss too.
    if loss_fn is not None:
        criterion = loss_fn
    else:
        weight = _class_weight_vector(train_targets).to(targets.device)
        criterion = nn.CrossEntropyLoss(weight=weight)

    # Snapshot global params BEFORE local training starts (FedProx anchor).
    # Detached clones so they don't track gradients themselves.
    global_params = [p.detach().clone() for p in model.parameters()]

    if warmup_epochs is None:
        warmup_epochs = min(5, max(0, epochs // 5))

    # Capture target LR from the optimizer as constructed by the caller —
    # this is what warmup ramps UP TO, not a new value the caller has to set.
    target_lrs = [g["lr"] for g in optimizer.param_groups]
    floor_lrs = [lr * 0.1 for lr in target_lrs]

    last_loss = None
    last_preds = None
    grad_norm_history: list[float] = []

    # --- Best-epoch-on-validation early stopping (opt-in via val_mask + patience).
    # Disabled for the federated path (callers there never pass val_mask), so its
    # behavior is byte-for-byte unchanged. When enabled, we keep the best-val
    # state_dict and stop when val F1 plateaus — the fix for the ablation's
    # final-epoch overfit (see val_mask in the docstring).
    es_enabled = val_mask is not None and patience > 0
    val_targets_es = targets[val_mask] if es_enabled else None
    best_val_f1 = -1.0
    best_epoch = -1
    best_state = None
    es_counter = 0
    stopped_early = False
    epochs_run = 0

    for epoch in range(epochs):
        if warmup_epochs > 0 and epoch < warmup_epochs:
            frac = epoch / warmup_epochs
            for g, floor_lr, target_lr in zip(optimizer.param_groups, floor_lrs, target_lrs):
                g["lr"] = floor_lr + (target_lr - floor_lr) * frac
        elif warmup_epochs > 0 and epoch == warmup_epochs:
            # Snap exactly to target LR at the end of warmup (avoids float drift)
            for g, target_lr in zip(optimizer.param_groups, target_lrs):
                g["lr"] = target_lr

        optimizer.zero_grad()

        logits = model(data)
        logits_tr = logits if train_mask is None else logits[train_mask]
        ce = criterion(logits_tr, train_targets)
        prox = _proximal_term(model, global_params, mu)
        total_loss = ce + prox

        total_loss.backward()
        # Gradient clipping: applied identically regardless of backbone, so
        # it does not bias the gat/sage/gcn comparison. Added after Day-7
        # results showed GAT (attention-based) repeatedly collapsing to a
        # single-class predictor (F1=0.0000) under full-batch, no-clip
        # training, while GCN/SAGE did not — a known instability pattern
        # for attention-weighted aggregation early in training (gradient
        # spikes through softmax attention coefficients). max_norm=5.0 is
        # a standard, conservative default; it is a no-op for backbones
        # whose gradients never approach that norm (verified GCN/SAGE
        # gradient norms stay well under 1.0 in practice on this dataset).
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        grad_norm_history.append(float(total_norm))
        optimizer.step()

        last_loss = total_loss.item()
        last_preds = logits_tr.detach().argmax(dim=-1)
        epochs_run = epoch + 1

        # Optional divergence/stagnation monitor (LocalTrainingMonitor.step).
        if monitor is not None and monitor.step(epoch, last_loss):
            break

        # --- Best-epoch-on-validation check + early stop -------------------
        if es_enabled and ((epoch + 1) % eval_every == 0 or epoch == epochs - 1):
            model.eval()
            with torch.no_grad():
                val_logits = model(data)[val_mask]
                val_preds = val_logits.argmax(dim=-1)
            model.train()
            val_f1 = f1_score(
                val_targets_es.cpu().numpy(),
                val_preds.cpu().numpy(),
                average="binary",
                zero_division=0,
            )
            if val_f1 > best_val_f1 + min_delta:
                best_val_f1 = float(val_f1)
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                es_counter = 0
            else:
                es_counter += 1
                if es_counter >= patience:
                    stopped_early = True
                    break

    # Reload the best-val weights so the reported test metric is the model at its
    # best epoch, not whatever the final epoch happened to be.
    if es_enabled and restore_best and best_state is not None:
        model.load_state_dict(best_state)

    f1 = f1_score(
        train_targets.cpu().numpy(),
        last_preds.cpu().numpy(),
        average="binary",
        zero_division=0,
    )

    return {
        "loss": float(last_loss),
        "f1": float(f1),
        "num_examples": int(num_examples),
        # NEW diagnostic fields — additive, does not break Contract 5 callers
        # that only read loss/f1/num_examples (e.g. Flower's FitRes metrics).
        "grad_norm_history": grad_norm_history,
        "warmup_epochs": int(warmup_epochs),
        # Early-stop diagnostics (meaningful only when val_mask+patience were given;
        # best_epoch is 0-indexed, -1 if early stopping was disabled).
        "best_epoch": int(best_epoch),
        "best_val_f1": float(best_val_f1),
        "epochs_run": int(epochs_run),
        "stopped_early": bool(stopped_early),
    }


# ---------------------------------------------------------------------------
# evaluate_one_org()  (Contract 5)
# ---------------------------------------------------------------------------

def evaluate_one_org(
    model: nn.Module,
    data: HeteroData,
    mask: torch.Tensor | None = None,
    loss_fn: nn.Module | None = None,
) -> dict:
    """
    Evaluate `model` on `data` (no gradient updates). Used for per-org
    Table-1 baselines, federated round evaluation, and backbone ablation.

    By default scores the graph's `flow_session.test_mask` if present (M1's
    inductive convention — no in-sample inflation); pass an explicit boolean
    `mask` to score a different subset (e.g. val_mask), or rely on the all-nodes
    fallback for graphs without masks. The 2-arg call `evaluate_one_org(m, d)`
    still works (Contract 5).

    Returns:
        {"f1", "precision", "recall", "auc_roc", "loss", "num_examples"}
    """
    model.eval()
    targets = data["flow_session"].y

    if mask is None:
        mask = getattr(data["flow_session"], "test_mask", None)

    with torch.no_grad():
        logits = model(data)
        if mask is not None:
            logits = logits[mask]
            targets = targets[mask]
        # Plain CE for a comparable, stable reported eval loss (metrics below are
        # the headline; the loss field is informational). Callers may pass loss_fn
        # to report the same loss they trained with (e.g. FocalLoss).
        loss = loss_fn(logits, targets) if loss_fn is not None else F.cross_entropy(logits, targets)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

    num_examples = int(targets.numel())
    y_true = targets.cpu().numpy()
    y_pred = preds.cpu().numpy()
    y_score = probs[:, 1].cpu().numpy()  # P(malicious)

    f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
    precision = precision_score(y_true, y_pred, average="binary", zero_division=0)
    recall = recall_score(y_true, y_pred, average="binary", zero_division=0)

    # AUC-ROC undefined if only one class present in y_true (can happen on
    # tiny synthetic smoke tests) — guard rather than crash a real run.
    try:
        auc_roc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc_roc = float("nan")

    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "auc_roc": float(auc_roc),
        "loss": float(loss.item()),
        "num_examples": int(num_examples),
    }