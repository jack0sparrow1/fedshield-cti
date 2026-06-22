"""
scripts/smoke_test_20rounds.py
FedShield-CTI — Day 6 multi-round loop test (Org A, single-org, no Flower yet)

Exercises train_one_round() + evaluate_one_org() + ModelAutoTuner +
EarlyStopping together across up to 20 rounds, using your Day 5 baseline
F1 JSON as the comparison point for the round-10 tuning check.

Run from the repo root:
    python scripts/smoke_test_20rounds.py
"""
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import torch
import json
from model.model import FedShieldRGAT
from model.local_train import train_one_round, evaluate_one_org, FocalLoss, ensure_initialized
from model.training_monitor import LocalTrainingMonitor
from model.auto_tuner import ModelAutoTuner
from model.early_stopping import EarlyStopping

data = torch.load("data/graphs/NF-ToN-IoT-v2/org_a.pt", weights_only=False)

# Using your Day 5 JSON in place of results/baseline_results.json
with open("results/day5_local_org_a.json") as f:
    baseline_f1 = json.load(f)["f1"]

print("Baseline F1 =", baseline_f1)

model = FedShieldRGAT()

# REQUIRED before the loop: same reason as the single-round test. Without
# this, round 1's `torch.optim.Adam(model.parameters(), ...)` below fails
# with "optimizer got an empty parameter list", because FedShieldRGAT
# hasn't built its layers yet (lazy-init only runs on first forward()).
ensure_initialized(model, data)

loss_fn = FocalLoss(gamma=2.0, alpha=0.20)
tuner = ModelAutoTuner(
    baseline_f1=baseline_f1,
    model=model,
    check_round=10,
)
stopper = EarlyStopping(
    patience=5,
    min_delta=1e-3,
    checkpoint_dir="results/checkpoints",
)

for round_id in range(1, 21):

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=5e-4,
    )

    monitor = LocalTrainingMonitor(
        org="A",
        round_id=round_id,
    )

    result = train_one_round(
        model,
        data,
        optimizer,
        epochs=5,
        mu=0.01,
        loss_fn=loss_fn,
        monitor=monitor,
    )

    eval_result = evaluate_one_org(
        model,
        data,
        loss_fn=loss_fn,
    )

    tuner_actions = tuner.step(
        round_id=round_id,
        global_f1=eval_result["f1"],
        optimizer=optimizer,
    )

    if tuner_actions["actions"]:
        print(f"[Round {round_id}] Tuner actions: {tuner_actions['actions']}")

    should_stop = stopper.step(
        round_id=round_id,
        global_f1=eval_result["f1"],
        model_params=model.state_dict(),
    )

    print(
        f"Round {round_id}: "
        f"loss={result['loss']:.4f} "
        f"f1={eval_result['f1']:.4f} "
        f"best_f1={stopper.best_f1:.4f} "
        f"patience_counter={stopper.counter}"
    )

    if should_stop:
        print(
            f"Early stopped at round {round_id}. "
            f"Best F1={stopper.best_f1:.4f} "
            f"at round {stopper.best_round}."
        )
        break