"""
model/training_monitor.py
FedShield-CTI — Training Monitor
=================================
Monitors per-epoch and per-round training metrics to detect:
  - Loss divergence (loss not decreasing, or NaN/Inf)
  - Oversmoothing: TWO independent signals, not one
      (a) F1 collapsing after a peak           -- cheap, round-level proxy
      (b) flow_session embedding variance       -- direct structural signal,
          using model._last_embeddings (Contract 4, populated free by every
          forward() call)
    Signal (a) alone is a proxy: F1 can drop after a peak for reasons that
    have nothing to do with oversmoothing (LR too high, FedProx mu too low
    causing client drift, etc). Signal (b) is the actual oversmoothed-
    representations check (Li et al. 2018, arXiv:1801.07606 — node
    embeddings collapsing toward each other as variance -> 0). We keep both:
    (a) as a free early warning, (b) to actually confirm or rule out
    oversmoothing as the cause before recommending "increase dropout /
    reduce layers", which is the wrong fix if the real cause is LR or mu.
  - Plateau (no F1 improvement for N rounds — consumed by EarlyStopping)

Used by:
  - local_train.py  (per-epoch loss check inside one round, via LocalTrainingMonitor)
  - server.py       (global F1 across all rounds, via FederatedTrainingMonitor)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("fedshield.monitor")


# ---------------------------------------------------------------------------
# Data class: one round snapshot
# ---------------------------------------------------------------------------

@dataclass
class RoundMetrics:
    round_id: int
    loss: float
    f1: float
    precision: float = 0.0
    recall: float = 0.0
    auc_roc: float = 0.0
    org: Optional[str] = None          # "A" | "B" | "C" | None (global)
    embedding_variance: Optional[float] = None


# ---------------------------------------------------------------------------
# Per-org local training monitor (used inside local_train.py)
# ---------------------------------------------------------------------------

class LocalTrainingMonitor:
    """
    Tracks epoch-level loss inside a single federated round for one org.

    Usage in local_train.py:
        monitor = LocalTrainingMonitor(org="A", round_id=round_num)
        for epoch in range(epochs):
            loss = ...
            if monitor.step(epoch, loss):
                break   # divergence detected, abort this round
    """

    def __init__(
        self,
        org: str,
        round_id: int,
        patience: int = 3,
        min_delta: float = 1e-4,
        max_loss: float = 10.0,
    ):
        self.org = org
        self.round_id = round_id
        self.patience = patience        # epochs with no improvement before warning
        self.min_delta = min_delta
        self.max_loss = max_loss

        self._losses: list[float] = []
        self._no_improve_count: int = 0
        self._best_loss: float = math.inf
        self.diverged: bool = False
        self.oversmoothed: bool = False

    # ------------------------------------------------------------------
    def step(self, epoch: int, loss: float) -> bool:
        """
        Call after each training epoch.
        Returns True if training should be aborted (divergence detected).
        """
        self._losses.append(loss)

        # --- NaN / Inf check ---
        if not math.isfinite(loss):
            logger.error(
                "[Org %s | Round %d | Epoch %d] Loss is %s — DIVERGED. Aborting round.",
                self.org, self.round_id, epoch, loss,
            )
            self.diverged = True
            return True

        # --- Explosion check ---
        if loss > self.max_loss:
            logger.warning(
                "[Org %s | Round %d | Epoch %d] Loss=%.4f exceeds ceiling %.1f. Possible divergence.",
                self.org, self.round_id, epoch, loss, self.max_loss,
            )
            self.diverged = True
            return True

        # --- Improvement check ---
        if loss < self._best_loss - self.min_delta:
            self._best_loss = loss
            self._no_improve_count = 0
            logger.debug(
                "[Org %s | Round %d | Epoch %d] Loss improved → %.6f",
                self.org, self.round_id, epoch, loss,
            )
        else:
            self._no_improve_count += 1
            if self._no_improve_count >= self.patience:
                logger.warning(
                    "[Org %s | Round %d | Epoch %d] Loss stagnant for %d epochs "
                    "(best=%.6f, current=%.6f). Consider adjusting LR.",
                    self.org, self.round_id, epoch,
                    self._no_improve_count, self._best_loss, loss,
                )

        return False   # continue training

    # ------------------------------------------------------------------
    def check_oversmoothing(self, embeddings: dict, var_threshold: float = 1e-4) -> bool:
        """
        Direct structural oversmoothing check using model._last_embeddings
        (Contract 4). Call after the final epoch of a round, once `model`
        has run at least one forward pass.

        embeddings: model._last_embeddings, dict[str, Tensor]
        Returns True if flow_session embeddings show collapsed variance.
        """
        emb = embeddings.get("flow_session")
        if emb is None or emb.numel() == 0:
            return False
        mean_var = emb.var(dim=0, unbiased=False).mean().item()
        if mean_var < var_threshold:
            self.oversmoothed = True
            logger.warning(
                "[Org %s | Round %d] OVERSMOOTHING (structural): flow_session "
                "embedding mean variance %.2e < threshold %.0e — representations "
                "may be collapsing.",
                self.org, self.round_id, mean_var, var_threshold,
            )
            return True
        return False

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        if not self._losses:
            return {}
        return {
            "org": self.org,
            "round_id": self.round_id,
            "epochs_ran": len(self._losses),
            "first_loss": self._losses[0],
            "final_loss": self._losses[-1],
            "best_loss": self._best_loss,
            "loss_reduced": self._losses[-1] < self._losses[0],
            "diverged": self.diverged,
            "oversmoothed": self.oversmoothed,
        }


# ---------------------------------------------------------------------------
# Global federated monitor (used inside server.py)
# ---------------------------------------------------------------------------

class FederatedTrainingMonitor:
    """
    Tracks round-level global F1 and loss across all federated rounds.

    Detects:
      - Oversmoothing proxy: global F1 drops sharply after peaking. This is
        a CHEAP EARLY WARNING ONLY — it has many possible causes besides
        oversmoothing (LR, FedProx mu, client drift). Treat a fire here as
        "investigate", not "confirmed oversmoothing". For the structural
        signal, aggregate per-org LocalTrainingMonitor.check_oversmoothing()
        results via record(any_org_structurally_oversmoothed=...).
      - Divergence: global loss trends upward over last N rounds.

    Used by EarlyStopping and for logging / alerting.

    Usage in server.py:
        fed_monitor = FederatedTrainingMonitor(total_rounds=20)
        # after each round aggregation:
        fed_monitor.record(round_id, global_f1, global_loss)
        fed_monitor.report()
    """

    OVERSMOOTH_DROP_THRESHOLD = 0.05   # F1 drop by this amount from peak → warning
    DIVERGENCE_WINDOW = 3              # rounds to check for loss uptrend

    def __init__(self, total_rounds: int = 20):
        self.total_rounds = total_rounds
        self.history: list[RoundMetrics] = []

    # ------------------------------------------------------------------
    def record(
        self,
        round_id: int,
        global_f1: float,
        global_loss: float,
        per_org: Optional[dict[str, float]] = None,
        any_org_structurally_oversmoothed: bool = False,
    ) -> None:
        """
        Call once per federated round after aggregation.

        any_org_structurally_oversmoothed: pass True if ANY org's
        LocalTrainingMonitor.check_oversmoothing() fired this round. This
        is the confirming signal alongside the F1-drop proxy below.
        """
        rm = RoundMetrics(round_id=round_id, loss=global_loss, f1=global_f1)
        self.history.append(rm)

        # Per-org breakdown logging
        if per_org:
            for org, f1 in per_org.items():
                logger.info("[Round %d] Org %s F1=%.4f", round_id, org, f1)

        logger.info(
            "[Round %d/%d] Global F1=%.4f  Loss=%.6f",
            round_id, self.total_rounds, global_f1, global_loss,
        )

        f1_drop_flagged = self._check_oversmoothing_proxy(round_id, global_f1)
        self._check_loss_divergence(round_id)

        if f1_drop_flagged and any_org_structurally_oversmoothed:
            logger.error(
                "[Round %d] OVERSMOOTHING CONFIRMED: F1 dropped from peak AND "
                "embedding variance collapsed on at least one org. "
                "Recommend reducing num_layers or increasing dropout.",
                round_id,
            )
        elif f1_drop_flagged and not any_org_structurally_oversmoothed:
            logger.warning(
                "[Round %d] F1 dropped from peak but NO org showed embedding "
                "variance collapse — likely NOT oversmoothing. Check LR, "
                "FedProx mu, or client drift instead.",
                round_id,
            )

    # ------------------------------------------------------------------
    def _check_oversmoothing_proxy(self, round_id: int, current_f1: float) -> bool:
        """Cheap F1-drop early warning. Returns True if it fired."""
        if len(self.history) < 3:
            return False
        peak_f1 = max(rm.f1 for rm in self.history)
        drop = peak_f1 - current_f1
        if drop >= self.OVERSMOOTH_DROP_THRESHOLD:
            logger.warning(
                "[Round %d] F1 dropped %.4f from peak %.4f → %.4f (oversmoothing PROXY, "
                "unconfirmed — see structural check).",
                round_id, drop, peak_f1, current_f1,
            )
            return True
        return False

    # ------------------------------------------------------------------
    def _check_loss_divergence(self, round_id: int) -> None:
        w = self.DIVERGENCE_WINDOW
        if len(self.history) < w + 1:
            return
        recent = [rm.loss for rm in self.history[-(w + 1):]]
        # Check if loss is monotonically increasing over last w rounds
        if all(recent[i] < recent[i + 1] for i in range(w)):
            logger.error(
                "[Round %d] DIVERGENCE ALERT: Global loss increased for %d consecutive rounds "
                "(%s). Check LR, FedProx mu, or data pipeline.",
                round_id, w,
                " → ".join(f"{l:.4f}" for l in recent),
            )

    # ------------------------------------------------------------------
    def report(self) -> None:
        """Print a concise round-by-round table to the log."""
        if not self.history:
            return
        logger.info("=" * 60)
        logger.info("  Round |   F1   |   Loss   ")
        logger.info("-" * 60)
        for rm in self.history:
            logger.info("  %5d | %.4f | %.6f", rm.round_id, rm.f1, rm.loss)
        logger.info("=" * 60)

    # ------------------------------------------------------------------
    @property
    def best_f1(self) -> float:
        if not self.history:
            return 0.0
        return max(rm.f1 for rm in self.history)

    @property
    def latest_f1(self) -> float:
        return self.history[-1].f1 if self.history else 0.0

    @property
    def latest_loss(self) -> float:
        return self.history[-1].loss if self.history else math.inf