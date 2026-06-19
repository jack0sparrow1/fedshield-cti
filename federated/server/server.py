"""FedShield-CTI Federated Server with FedProx Strategy"""

from __future__ import annotations

import argparse
import json
import logging
import os
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union

import flwr as fl
from flwr.server.strategy import FedProx

warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('federated_training.log'),
        logging.StreamHandler()
    ]
)

class FedShieldLogger:
    """Logs per-round metrics to file and console"""
    def __init__(self, log_file="eval/m4_server/training_log.json"):
        import os
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        self.log_file = log_file
        self.history = []
    
    def log_round(self, round_num: int, metrics: Dict):
        entry = {
            "round": round_num,
            "timestamp": datetime.now().isoformat(),
            **metrics
        }
        self.history.append(entry)
        with open(self.log_file, 'w') as f:
            json.dump(self.history, f, indent=2)
        logging.info(f"Round {round_num} complete: {metrics}")
    
    def get_history(self):
        return self.history


logger = FedShieldLogger()


class FedShieldStrategy(FedProx):
    """FedProx strategy with per-round audit hook for M3"""

    def __init__(self, proximal_mu: float = 0.01, **kwargs):
        super().__init__(proximal_mu=proximal_mu, **kwargs)
        self.proximal_mu = proximal_mu

    def aggregate_fit(
        self,
        server_round: int,
        results,
        failures,
    ):
        # Standard FedProx aggregation
        aggregated = super().aggregate_fit(server_round, results, failures)

        if aggregated is not None:
            parameters, metrics = aggregated

            # Log per-org and global metrics
            logger.log_round(server_round, metrics)

            # Hook for M3 — dormant until contract_wrapper.py exists
            try:
                from audit.backend import contract_wrapper as audit
                audit.commit_round(
                    round_id=server_round,
                    aggregated_model=parameters
                )
                logging.info(f"Round {server_round} committed to audit layer")
            except ImportError:
                pass  # M3 not ready yet, skip silently

        return aggregated


def get_fit_metrics_aggregation_fn(proximal_mu: float):
    def fit_metrics_aggregation_fn(metrics):
        per_org = {}
        if not metrics:
            return {"global_f1": 0.0, "avg_loss": 0.0}
        for i, (_, m) in enumerate(metrics):
            per_org[f"org_{i}_f1"] = m.get("f1", 0)
            per_org[f"org_{i}_loss"] = m.get("loss", 0)

        per_org["global_f1"] = sum(
            per_org[f"org_{i}_f1"] for i in range(len(metrics))
        ) / len(metrics)
        per_org["avg_loss"] = sum(
            per_org[f"org_{i}_loss"] for i in range(len(metrics))
        ) / len(metrics)
        return per_org
    return fit_metrics_aggregation_fn


def build_strategy(proximal_mu: float = 0.01, min_clients: int = 1) -> FedShieldStrategy:
    """Build FedShieldStrategy with FedProx + audit hook"""
    return FedShieldStrategy(
        proximal_mu=proximal_mu,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        on_fit_config_fn=lambda r: {"proximal_mu": proximal_mu},
        fit_metrics_aggregation_fn=get_fit_metrics_aggregation_fn(proximal_mu),
    )


def start_server(
    server_address: str = "127.0.0.1:8080",
    num_rounds: int = 20,
    proximal_mu: float = 0.01,
    min_clients: int = 1,
):
    """Start the Flower server with FedShieldStrategy"""
    strategy = build_strategy(proximal_mu, min_clients=min_clients)

    try:
        from flwr.server import ServerConfig, start_server as flwr_start
        flwr_start(
            server_address=server_address,
            config=ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
        )
    except Exception:
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
        )

    return logger.get_history()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedShield-CTI Flower server")
    parser.add_argument("--server-address", default=os.environ.get("FEDSHIELD_SERVER_ADDRESS", "127.0.0.1:8080"))
    parser.add_argument("--num-rounds", type=int, default=int(os.environ.get("FEDSHIELD_NUM_ROUNDS", "20")))
    parser.add_argument("--proximal-mu", type=float, default=float(os.environ.get("FEDSHIELD_PROXIMAL_MU", "0.01")))
    parser.add_argument("--min-clients", type=int, default=int(os.environ.get("FEDSHIELD_MIN_CLIENTS", "1")))
    args = parser.parse_args()

    print("=" * 50)
    print("FedShield-CTI Server Starting...")
    print(f"Server Address: {args.server_address}")
    print(f"FedProx µ = {args.proximal_mu}")
    print("Waiting for 1+ client(s) to connect...")
    print("=" * 50)
    print("\n💡 TIP: Open new terminals and run python org_client.py")
    print("   Start 3 clients to simulate 3 organizations when ready\n")

    history = start_server(
        server_address=args.server_address,
        num_rounds=args.num_rounds,
        proximal_mu=args.proximal_mu,
        min_clients=args.min_clients,
    )
    print("Training complete. Results saved to eval/m4_server/training_log.json")