"""Temporary test client for server testing"""
import flwr as fl
import numpy as np
import os

class TestClient(fl.client.NumPyClient):
    org_id = os.environ.get("ORG_ID", "UNKNOWN")

    def fit(self, parameters, config):
        print(f"[Org {org_id}] Training round completed")
        return self.get_parameters(config), 100, {"loss": 0.5, "f1": 0.7}
    
    def get_parameters(self, config):
        return [np.zeros((10, 10))]
    
    def fit(self, parameters, config):
        print(f"Training round completed")
        return self.get_parameters(config), 100, {"loss": 0.5, "f1": 0.7}
    
    def evaluate(self, parameters, config):
        return 0.5, 100, {"accuracy": 0.7}

if __name__ == "__main__":
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=TestClient().to_client()
    )