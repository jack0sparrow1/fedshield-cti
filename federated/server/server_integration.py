"""
federated/server/server_integration.py
FedShield-CTI — Server Integration Snippet (M2 → M4 handoff)
=============================================================
Shows M4 how to integrate:
  - FederatedTrainingMonitor (from model/training_monitor.py)
  - EarlyStopping            (from model/early_stopping.py)
  - ModelAutoTuner           (from model/auto_tuner.py)

This file is NOT a standalone server. It is a snippet for M4 to
embed into federated/server/server.py.

fed_monitor and early_stopping are created ONCE at server start and
called inside the Flower strategy's aggregate_evaluate hook.

ModelAutoTuner runs on the CLIENT side (org_client.py), not here — it
needs the optimizer and model, which only exist client-side. See the
bottom of this file for that usage.

OPEN QUESTION FOR M4/M5 (unresolved as of this handoff):
  Will org_client.py construct a fresh optimizer every federated round,
  or reuse one optimizer instance across all 20 rounds? ModelAutoTuner is
  designed to work correctly either way (see model/auto_tuner.py
  docstring for why) by self-tracking plateau state rather than relying
  on the optimizer/scheduler's lifetime — but the answer still affects
  whether momentum-based optimizer state (e.g. Adam's running averages)
  persists across rounds, which is a separate consideration from LR
  scheduling. Flag this back to M2 once decided.
"""

from __future__ import annotations

# ── imports M4 needs to add to server.py ────────────────────────────────────
from model.training_monitor import FederatedTrainingMonitor
from model.early_stopping import EarlyStopping

# ModelAutoTuner runs on the CLIENT side (needs model + per-round optimizer).
# M4's server only needs monitor + early_stopping.


# ── Create once at server start ──────────────────────────────────────────────

fed_monitor = FederatedTrainingMonitor(total_rounds=20)

early_stopping = EarlyStopping(
    patience=5,          # stop if global F1 plateaus for 5 rounds
    min_delta=1e-3,      # ignore improvements smaller than 0.001
    verbose=True,
    checkpoint_dir="results/checkpoints",   # best model saved here
)


# ── Flower strategy hook (pseudo-code for M4) ────────────────────────────────
#
# class FedShieldStrategy(FedProx):
#
#     def aggregate_evaluate(self, server_round, results, failures):
#         aggregated_loss, metrics = super().aggregate_evaluate(...)
#
#         global_f1   = metrics.get("f1", 0.0)
#         global_loss = aggregated_loss
#         per_org_f1  = {
#             "A": metrics.get("org_a_f1", 0.0),
#             "B": metrics.get("org_b_f1", 0.0),
#             "C": metrics.get("org_c_f1", 0.0),
#         }
#         # Each org's fit_res / eval_res should include whether
#         # LocalTrainingMonitor.check_oversmoothing() fired this round
#         # (a bool per org) — M4: add "oversmoothed" to client metrics dict
#         # alongside org_X_f1 so this can be aggregated here.
#         any_oversmoothed = any(
#             metrics.get(f"org_{o}_oversmoothed", False) for o in ("a", "b", "c")
#         )
#
#         # 1. Record + detect divergence / oversmoothing
#         fed_monitor.record(
#             round_id=server_round,
#             global_f1=global_f1,
#             global_loss=global_loss,
#             per_org=per_org_f1,
#             any_org_structurally_oversmoothed=any_oversmoothed,
#         )
#
#         # 2. Early stopping — pass current model state_dict if available
#         should_stop = early_stopping.step(
#             round_id=server_round,
#             global_f1=global_f1,
#             model_params=self.current_global_params,   # M4 supplies this
#         )
#         if should_stop:
#             fed_monitor.report()   # print final round table
#             # Flower: return None from configure_fit to stop training
#             return None
#
#         return aggregated_loss, metrics


# ── ModelAutoTuner is used on client side (in org_client.py) ─────────────────
#
# Inside org_client.py:
#
#   from model.auto_tuner import ModelAutoTuner
#
#   # Create ONCE per client process (not per round), since plateau state
#   # is self-tracked on the tuner instance, not the optimizer:
#   tuner = ModelAutoTuner(
#       baseline_f1=BASELINE_F1,    # load from results/baseline_results.json
#       model=model,
#       check_round=10,
#   )
#
#   # Call inside fit(), after building/obtaining this round's optimizer
#   # (works whether optimizer is fresh or reused each round — see
#   # model/auto_tuner.py docstring):
#   actions = tuner.step(round_id=config["round"], global_f1=global_f1, optimizer=optimizer)
#   if actions["actions"]:
#       print(f"[Tuner] Actions taken: {actions['actions']}")