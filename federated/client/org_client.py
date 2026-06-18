"""FedShield-CTI Org Client — Flower client wrapping local R-GAT trainer"""

import flwr as fl
import torch
import numpy as np
import os
from typing import Dict, List, Tuple

# Will be available once M2 delivers
# from model.local_train import train_one_round
# from model.model import FedShieldModel

ORG_ID = os.environ.get("ORG_ID", "A")
DATA_PATH = f"data/partitions/org_{ORG_ID.lower()}.pt"

class OrgClient(fl.client.NumPyClient):

    def __init__(self):
        self.org_id = ORG_ID
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load graph data — M1 contract: torch.load with weights_only=False
        self.data = torch.load(DATA_PATH, weights_only=False)
        self.data = self.data.to(self.device)

        # Initialise model — M2 contract: FedShieldModel()
        # self.model = FedShieldModel().to(self.device)
        # self.optimizer = torch.optim.Adam(
        #     self.model.parameters(), lr=0.001, weight_decay=5e-4
        # )
        # Line 30 — after initialising model
        print(f"[Org {self.org_id}] Device: {self.device}")
        print(f"[Org {self.org_id}] Data loaded: {DATA_PATH}")
        print(f"[Org {self.org_id}] Client initialised")
        print(f"[Org {self.org_id}] Flow sessions: {self.data['flow_session'].x.shape[0]}")

    def get_parameters(self, config) -> List[np.ndarray]:
        # M2 contract: serialise state_dict values to numpy
        return [val.cpu().numpy() for val in self.model.state_dict().values()]

    def set_parameters(self, parameters: List[np.ndarray]):
        # M2 contract: load numpy arrays back into state_dict
        state_dict = dict(
            zip(
                self.model.state_dict().keys(),
                [torch.tensor(p) for p in parameters]
            )
        )
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config) -> Tuple[List[np.ndarray], int, Dict]:
        # Load global weights from server
        self.set_parameters(parameters)

        # Read proximal_mu sent by server
        mu = config.get("proximal_mu", 0.01)

        print(f"[Org {self.org_id}] Starting local training — µ={mu}")

        # M2 contract: train_one_round returns {loss, f1, num_examples}
        # metrics = train_one_round(
        #     model=self.model,
        #     data=self.data,
        #     optimizer=self.optimizer,
        #     epochs=5,
        #     mu=mu
        # )

        # Placeholder until M2 is ready
        metrics = {"loss": 0.0, "f1": 0.0, "num_examples": 0}

        print(f"[Org {self.org_id}] Round complete — F1: {metrics['f1']:.4f} Loss: {metrics['loss']:.4f}")

        return (
            self.get_parameters(config),
            metrics["num_examples"],
            {"f1": metrics["f1"], "loss": metrics["loss"]}
        )

    def evaluate(self, parameters, config) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)

        # Placeholder until M2 is ready
        # metrics = evaluate_model(self.model, self.data)

        return 0.0, int(self.data["flow_session"].y.shape[0]), {"f1": 0.0, "auc": 0.0}


if __name__ == "__main__":
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=OrgClient().to_client()
    )