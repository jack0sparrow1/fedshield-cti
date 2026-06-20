"""
scripts/smoke_test_round1.py  (or wherever you keep one-off test scripts)
FedShield-CTI — Day 6 single-round smoke test (Org A)

Run from the repo root:
    python scripts/smoke_test_round1.py
or paste the body into a PowerShell here-string piped to `python`
(see chat for the PowerShell version).
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import torch
from model.model import FedShieldRGAT
from model.local_train import train_one_round, evaluate_one_org, FocalLoss, ensure_initialized
from model.training_monitor import LocalTrainingMonitor

data = torch.load("data/graphs/NF-ToN-IoT-v2/org_a.pt", weights_only=False)

model = FedShieldRGAT()

# REQUIRED before constructing the optimizer: FedShieldRGAT lazily builds
# its layers on the first forward() call, so model.parameters() is empty
# until this runs. See model/local_train.py's ensure_initialized() docstring.
ensure_initialized(model, data)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
loss_fn = FocalLoss(gamma=2.0, alpha=0.20)   # Org A adaptive alpha per README
monitor = LocalTrainingMonitor(org="A", round_id=1)

result = train_one_round(
    model,
    data,
    optimizer,
    epochs=5,
    mu=0.01,
    loss_fn=loss_fn,
    monitor=monitor,
)

print("train_one_round result:", result)
print("monitor summary:", monitor.summary())

eval_result = evaluate_one_org(model, data, loss_fn=loss_fn)
print("evaluate_one_org result:", eval_result)