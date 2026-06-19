"""FedShield-CTI Org Client — Flower client wrapping local R-GAT trainer"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model import FedShieldRGAT, evaluate_one_org, train_one_round


ORG_ID = os.environ.get("ORG_ID", "A").strip().upper()
SERVER_ADDRESS = os.environ.get("FEDSHIELD_SERVER_ADDRESS", "127.0.0.1:8080")
LOCAL_EPOCHS = int(os.environ.get("FEDSHIELD_LOCAL_EPOCHS", "5"))


def _candidate_data_paths(org_id: str) -> list[Path]:
    suffix = org_id.lower()
    return [
        ROOT_DIR / "data" / "graphs" / "NF-ToN-IoT-v2" / f"org_{suffix}.pt",
        ROOT_DIR / "data" / "graphs" / "NF-ToN-IoT-v3" / f"org_{suffix}.pt",
        ROOT_DIR / "data" / "partitions" / f"org_{suffix}.pt",
        ROOT_DIR / "data" / f"org_{suffix}.pt",
    ]


def _resolve_data_path(org_id: str) -> Path:
    for candidate in _candidate_data_paths(org_id):
        if candidate.exists():
            return candidate
    searched = "\n".join(f"  - {path}" for path in _candidate_data_paths(org_id))
    raise FileNotFoundError(
        f"Could not find graph data for Org {org_id}. Searched:\n{searched}"
    )


class OrgClient(fl.client.NumPyClient):
    def __init__(self):
        self.org_id = ORG_ID
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data_path = _resolve_data_path(self.org_id)

        self.data = torch.load(self.data_path, weights_only=False, map_location=self.device)
        self.data = self.data.to(self.device)

        if "flow_session" not in self.data.node_types:
            raise ValueError("Loaded graph does not contain required 'flow_session' node type")

        self.model = FedShieldRGAT().to(self.device)
        self._ensure_model_initialized()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001, weight_decay=5e-4)

        print(f"[Org {self.org_id}] Device: {self.device}")
        print(f"[Org {self.org_id}] Data loaded: {self.data_path}")
        print(f"[Org {self.org_id}] Flow sessions: {self.data['flow_session'].x.shape[0]}")
        print(f"[Org {self.org_id}] Client initialised")

    def _ensure_model_initialized(self) -> None:
        if getattr(self.model, "_initialized", False):
            return
        with torch.no_grad():
            _ = self.model(self.data)
        self.model.train()

    def get_parameters(self, config) -> List[np.ndarray]:
        self._ensure_model_initialized()
        return [value.detach().cpu().numpy() for value in self.model.state_dict().values()]

    def set_parameters(self, parameters: List[np.ndarray]):
        self._ensure_model_initialized()
        expected_keys = list(self.model.state_dict().keys())
        if len(parameters) != len(expected_keys):
            raise ValueError(
                f"Parameter count mismatch for Org {self.org_id}: "
                f"expected {len(expected_keys)}, got {len(parameters)}"
            )

        state_dict = {
            key: torch.tensor(value, device=self.device)
            for key, value in zip(expected_keys, parameters)
        }
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)

        mu = float(config.get("proximal_mu", 0.01))
        print(f"[Org {self.org_id}] Starting local training — µ={mu}")

        metrics = train_one_round(
            model=self.model,
            data=self.data,
            optimizer=self.optimizer,
            epochs=LOCAL_EPOCHS,
            mu=mu,
            device=self.device,
        )

        print(
            f"[Org {self.org_id}] Round complete — F1: {metrics['f1']:.4f} "
            f"Loss: {metrics['loss']:.4f}"
        )

        return (
            self.get_parameters(config),
            metrics["num_examples"],
            {"f1": metrics["f1"], "loss": metrics["loss"]},
        )

    def evaluate(self, parameters, config) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        metrics = evaluate_one_org(self.model, self.data, device=self.device)
        return (
            metrics["loss"],
            metrics["num_examples"],
            {"f1": metrics["f1"], "auc_roc": metrics["auc_roc"]},
        )


if __name__ == "__main__":
    start_client = getattr(fl.client, "start_client", None)
    if start_client is None:
        fl.client.start_numpy_client(server_address=SERVER_ADDRESS, client=OrgClient())
    else:
        start_client(
            server_address=SERVER_ADDRESS,
            client=OrgClient().to_client(),
        )