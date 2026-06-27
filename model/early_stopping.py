"""
FedShield-CTI — Early Stopping
================================
Stops federated training when global F1 plateaus for `patience` rounds.

Design choices:
  - Metric: global F1 (not loss) — matches the paper's primary metric.
  - min_delta: tiny improvements below this threshold are NOT counted as
    improvement, preventing noise from resetting the patience counter.
  - restore_best: server can optionally re-load the best round's parameters
    before evaluation (saves the best checkpoint path).

Usage in server.py:
    early_stop = EarlyStopping(patience=5, min_delta=1e-3)

    # inside the Flower strategy's aggregate_fit / aggregate_evaluate:
    should_stop = early_stop.step(round_id=server_round, global_f1=global_f1)
    if should_stop:
        # Signal Flower to stop: raise StopIteration or return None from configure_fit
        ...

Day-8 additions (minimal, backward-compatible):
  - `dataset` parameter on __init__() (default "NF-ToN-IoT-v3").
  - _save_checkpoint() writes best_model_round{N}_{dataset}_{timestamp}.pt
    (was best_model_round{N}.pt) so checkpoints across datasets/runs don't clobber.
  - `last_checkpoint_path` property exposes the most recent checkpoint path.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger("fedshield.early_stopping")


class EarlyStopping:
    """
    Federated early stopping on global F1.

    Parameters
    ----------
    patience  : int   Rounds without improvement before stopping (default 5).
    min_delta : float Minimum change to count as improvement (default 1e-3).
    verbose   : bool  Log every round's status.
    checkpoint_dir : str | None  If set, save best model params here.
    dataset   : str   Dataset name embedded in the checkpoint filename
                      (default "NF-ToN-IoT-v3"). Added Day-8.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-3,
        verbose: bool = True,
        checkpoint_dir: Optional[str] = None,
        dataset: str = "NF-ToN-IoT-v3",        # ← Day-8 addition
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.dataset = dataset                   # ← Day-8 addition

        self._best_f1: float = -math.inf
        self._best_round: int = -1
        self._counter: int = 0
        self._stopped: bool = False
        self._best_params: Optional[dict] = None   # in-memory best state_dict
        self._last_ckpt_path: Optional[Path] = None   # ← Day-8 addition

    # ------------------------------------------------------------------
    def step(
        self,
        round_id: int,
        global_f1: float,
        model_params: Optional[dict] = None,
    ) -> bool:
        """
        Call after each federated round.

        Parameters
        ----------
        round_id     : Current federated round number.
        global_f1    : Aggregated global F1 this round.
        model_params : state_dict to checkpoint if this round is the best.

        Returns True if training should stop.
        """
        if self._stopped:
            return True

        improved = global_f1 > self._best_f1 + self.min_delta

        if improved:
            prev_best = self._best_f1
            self._best_f1 = global_f1
            self._best_round = round_id
            self._counter = 0
            if model_params is not None:
                self._best_params = {k: v.cpu().clone() for k, v in model_params.items()}
                self._save_checkpoint(round_id, model_params)
            if self.verbose:
                logger.info(
                    "[EarlyStopping | Round %d] F1 improved: %.4f → %.4f  (counter reset)",
                    round_id, prev_best, global_f1,
                )
        else:
            self._counter += 1
            if self.verbose:
                logger.info(
                    "[EarlyStopping | Round %d] No improvement (F1=%.4f, best=%.4f). "
                    "Patience: %d/%d",
                    round_id, global_f1, self._best_f1, self._counter, self.patience,
                )
            if self._counter >= self.patience:
                self._stopped = True
                logger.warning(
                    "[EarlyStopping] STOPPING at round %d — F1 plateaued for %d rounds. "
                    "Best F1=%.4f at round %d.",
                    round_id, self.patience, self._best_f1, self._best_round,
                )
                return True

        return False

    # ------------------------------------------------------------------
    def _save_checkpoint(self, round_id: int, params: dict) -> None:
        if self.checkpoint_dir is None:
            return
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Day-8 fix: include dataset + timestamp in filename
        # Before: best_model_round1.pt
        # After:  best_model_round1_NF-ToN-IoT-v3_20260625_143021.pt
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.checkpoint_dir / f"best_model_round{round_id}_{self.dataset}_{timestamp}.pt"

        torch.save(params, path)
        self._last_ckpt_path = path              # ← Day-8 addition
        logger.info("[EarlyStopping] Best model saved → %s", path)

    # ------------------------------------------------------------------
    def restore_best(self, model: torch.nn.Module) -> bool:
        """
        Load the best checkpoint into `model` in-place.
        Returns True if a checkpoint was available, False otherwise.
        """
        if self._best_params is None:
            logger.warning("[EarlyStopping] No best params stored — cannot restore.")
            return False
        model.load_state_dict(self._best_params, strict=True)
        logger.info(
            "[EarlyStopping] Restored best model from round %d (F1=%.4f).",
            self._best_round, self._best_f1,
        )
        return True

    # ------------------------------------------------------------------
    @property
    def best_f1(self) -> float:
        return self._best_f1

    @property
    def best_round(self) -> int:
        return self._best_round

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def counter(self) -> int:
        return self._counter

    @property
    def last_checkpoint_path(self) -> Optional[Path]:
        """Path of the most recently saved checkpoint. Added Day-8."""
        return self._last_ckpt_path