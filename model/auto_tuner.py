"""
model/auto_tuner.py
FedShield-CTI — Model Auto-Tuner
==================================
Adjusts dropout and learning rate when F1 falls below the local baseline.

WHY THIS DOESN'T USE torch.optim.lr_scheduler.ReduceLROnPlateau:
  ReduceLROnPlateau keeps its plateau-tracking state (num_bad_epochs,
  cooldown_counter) on the SCHEDULER object, which is tied to the
  OPTIMIZER's lifetime. As of writing, org_client.py / flower_client.py
  do not exist yet, and whether they construct a fresh optimizer every
  federated round or reuse one across all 20 rounds has not been decided.
  If a fresh optimizer is constructed each round (a common Flower pattern
  — NumPyClient.fit() often rebuilds local state from received global
  params each call), a ReduceLROnPlateau attached to it would silently
  reset its plateau counter every round and never fire, with no error.
  That's worse than not having LR scheduling at all, since it would look
  like it's working.

  Instead, plateau tracking lives on THIS class (ModelAutoTuner), which is
  documented to be constructed ONCE per client process and persists across
  rounds regardless of optimizer lifetime. The actual LR mutation
  (`optimizer.param_groups[0]["lr"] = ...`) works correctly whether the
  optimizer is fresh or persistent each round, since it just sets a value
  on whatever optimizer is passed to step().

  If/when org_client.py confirms the optimizer is reused across rounds,
  swapping in a real ReduceLROnPlateau is a reasonable follow-up — flag it
  to M2 at that point.

Dropout direction logic:
  - F1 collapsed from a high peak → likely oversmoothing → increase dropout.
  - F1 was always low (never had a peak above baseline) → underfitting →
    decrease dropout.
  Note: the F1-collapse signal here is the same PROXY discussed in
  training_monitor.py — it is not a confirmed oversmoothing diagnosis. If
  FederatedTrainingMonitor's structural check (embedding variance) is
  available, prefer trusting that over this heuristic when they disagree.

Usage in org_client.py (once per client process, NOT per round):
    tuner = ModelAutoTuner(baseline_f1=0.82, model=model)
    ...
    # each round, after building/obtaining this round's optimizer:
    actions = tuner.step(round_id=round_id, global_f1=global_f1, optimizer=optimizer)
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger("fedshield.tuner")


class ModelAutoTuner:
    """
    Watches global F1 and fires tuning actions when needed.

    Parameters
    ----------
    baseline_f1 : float
        Local-only F1 (from baseline_results.json). Fed F1 must exceed this.
    model       : nn.Module
        The local FedShieldRGAT model (to adjust dropout).
    check_round : int
        Round after which we compare fed F1 vs baseline (default 10).
    lr_factor   : float
        Multiplicative factor for LR reduction when triggered.
    lr_plateau_patience : int
        Rounds with no F1 improvement before LR is reduced (self-tracked,
        not delegated to ReduceLROnPlateau — see module docstring).
    min_lr      : float
        Floor for LR — don't go below this.
    dropout_step : float
        Step size for dropout adjustment.
    dropout_min  : float
        Minimum allowable dropout.
    dropout_max  : float
        Maximum allowable dropout.
    """

    def __init__(
        self,
        baseline_f1: float,
        model: nn.Module,
        check_round: int = 10,
        lr_factor: float = 0.5,
        lr_plateau_patience: int = 3,
        min_lr: float = 1e-5,
        min_delta: float = 1e-3,
        dropout_step: float = 0.05,
        dropout_min: float = 0.1,
        dropout_max: float = 0.6,
    ):
        self.baseline_f1 = baseline_f1
        self.model = model
        self.check_round = check_round
        self.lr_factor = lr_factor
        self.lr_plateau_patience = lr_plateau_patience
        self.min_lr = min_lr
        self.min_delta = min_delta
        self.dropout_step = dropout_step
        self.dropout_min = dropout_min
        self.dropout_max = dropout_max

        self._f1_history: list[float] = []
        self._tuned_this_run: bool = False
        self._current_dropout: float = self._get_current_dropout()

        # Self-contained plateau tracking for LR (see module docstring for why)
        self._best_f1_for_lr: float = float("-inf")
        self._lr_bad_rounds: int = 0

    # ------------------------------------------------------------------
    def step(self, round_id: int, global_f1: float, optimizer: torch.optim.Optimizer) -> dict:
        """
        Call once per federated round (client side, after evaluate).

        `optimizer` is passed in fresh each call rather than stored at
        construction — this works correctly whether org_client.py reuses
        one optimizer across rounds or rebuilds it each round.

        Returns a dict describing what actions (if any) were taken.
        """
        self._f1_history.append(global_f1)
        actions: dict = {"round_id": round_id, "global_f1": global_f1, "actions": []}

        # ---- Self-tracked LR plateau reduction --------------------------
        if global_f1 > self._best_f1_for_lr + self.min_delta:
            self._best_f1_for_lr = global_f1
            self._lr_bad_rounds = 0
        else:
            self._lr_bad_rounds += 1
            if self._lr_bad_rounds >= self.lr_plateau_patience:
                prev_lr = self._get_lr(optimizer)
                new_lr = max(prev_lr * self.lr_factor, self.min_lr)
                if new_lr < prev_lr - 1e-12:
                    self._set_lr(optimizer, new_lr)
                    msg = f"LR reduced: {prev_lr:.2e} → {new_lr:.2e} (F1 plateau, self-tracked)"
                    logger.warning("[Round %d] %s", round_id, msg)
                    actions["actions"].append(msg)
                self._lr_bad_rounds = 0  # reset after acting, like ReduceLROnPlateau's cooldown

        # ---- Round-check gate: compare fed F1 vs baseline ---------------
        if round_id >= self.check_round and not self._tuned_this_run:
            if global_f1 < self.baseline_f1:
                logger.warning(
                    "[Round %d] Fed F1=%.4f < Baseline=%.4f — triggering tuning.",
                    round_id, global_f1, self.baseline_f1,
                )
                acted = self._tune_dropout(global_f1)
                if acted:
                    actions["actions"].append(acted)
                self._tuned_this_run = True
            else:
                logger.info(
                    "[Round %d] Fed F1=%.4f ≥ Baseline=%.4f — no tuning needed.",
                    round_id, global_f1, self.baseline_f1,
                )

        actions["current_lr"] = self._get_lr(optimizer)
        actions["current_dropout"] = self._current_dropout
        return actions

    # ------------------------------------------------------------------
    def _tune_dropout(self, global_f1: float) -> Optional[str]:
        """
        Decide direction of dropout adjustment:
          - F1 collapsed from a high peak → oversmoothing proxy → increase dropout
          - F1 was always low → underfitting → decrease dropout
        """
        if len(self._f1_history) >= 3:
            peak = max(self._f1_history)
            drop_from_peak = peak - global_f1
        else:
            drop_from_peak = 0.0

        OVERSMOOTH_THRESHOLD = 0.05

        if drop_from_peak >= OVERSMOOTH_THRESHOLD:
            new_dropout = min(self._current_dropout + self.dropout_step, self.dropout_max)
            direction = "increased (F1 dropped from peak — oversmoothing proxy)"
        else:
            new_dropout = max(self._current_dropout - self.dropout_step, self.dropout_min)
            direction = "decreased (underfitting / low F1 from start)"

        if abs(new_dropout - self._current_dropout) < 1e-6:
            logger.info("Dropout already at boundary (%.2f), no change.", self._current_dropout)
            return None

        self._set_dropout(new_dropout)
        msg = f"Dropout {direction}: {self._current_dropout:.2f} → {new_dropout:.2f}"
        logger.warning(msg)
        self._current_dropout = new_dropout
        return msg

    # ------------------------------------------------------------------
    def _get_lr(self, optimizer: torch.optim.Optimizer) -> float:
        return optimizer.param_groups[0]["lr"]

    def _set_lr(self, optimizer: torch.optim.Optimizer, lr: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = lr

    def _get_current_dropout(self) -> float:
        # Prefer the model's own self.dropout (read at GATConv construction
        # time in model.py's _lazy_init) over scanning nn.Dropout modules,
        # since self.drop (the inter-layer nn.Dropout) and the GATConv
        # internal attention dropout are both set from this single value
        # at init. See _set_dropout() for the limitation on changing them
        # post-init.
        if hasattr(self.model, "dropout"):
            return float(self.model.dropout)
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                return module.p
        return 0.3   # default from model.py

    def _set_dropout(self, p: float) -> None:
        # IMPORTANT LIMITATION: model.py's GATConv layers read self.dropout
        # ONCE at _lazy_init() time to set their internal attention dropout.
        # Mutating model.dropout after init does NOT change already-built
        # GATConv layers' attention dropout — only the inter-layer
        # nn.Dropout module (model.drop) responds to a post-init change,
        # since we set its .p attribute directly below. This is a partial
        # dropout adjustment, not a full one. A full adjustment requires
        # rebuilding conv1/conv2 (re-running _lazy_init), which resets
        # their learned weights — only do that if this partial adjustment
        # doesn't help within a few rounds.
        if hasattr(self.model, "dropout"):
            self.model.dropout = p
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                module.p = p