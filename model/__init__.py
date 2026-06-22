"""
model/
FedShield-CTI — Model Package (M2 — AI/ML Member)

Exports:
  FedShieldRGAT     : 2-layer edge-typed relational GAT
  FocalLoss         : Focal loss for class imbalance
  train_one_round   : FedProx-regularized local training
  evaluate_one_org  : Evaluation on org's full graph
"""

from .model import FedShieldRGAT
from .local_train import FocalLoss, train_one_round, evaluate_one_org

__all__ = [
    "FedShieldRGAT",
    "FocalLoss",
    "train_one_round",
    "evaluate_one_org",
]

__version__ = "0.1.0"