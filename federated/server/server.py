"""FedShield-CTI Federated Server with FedProx Strategy"""

import flwr as fl
from flwr.server.strategy import FedProx
from flwr.common import Parameters
from typing import Dict, List, Tuple, Optional, Union
import logging
import json
from datetime import datetime
import warnings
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
    def __init__(self, log_file="training_log.json"):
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


def build_strategy(proximal_mu: float = 0.01) -> FedShieldStrategy:
    """Build FedShieldStrategy with FedProx + audit hook"""
    return FedShieldStrategy(
        proximal_mu=proximal_mu,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=3,
        on_fit_config_fn=lambda r: {"proximal_mu": proximal_mu},
        fit_metrics_aggregation_fn=get_fit_metrics_aggregation_fn(proximal_mu),
    )


def start_server(
    server_address: str = "127.0.0.1:8080",
    num_rounds: int = 20,
    proximal_mu: float = 0.01
):
    """Start the Flower server with FedShieldStrategy"""
    strategy = build_strategy(proximal_mu)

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
    print("=" * 50)
    print("FedShield-CTI Server Starting...")
    print("Server Address: 127.0.0.1:8080")
    print("FedProx µ = 0.01")
    print("Waiting for 3 clients to connect...")
    print("=" * 50)
    print("\n💡 TIP: Open new terminals and run python test_client.py")
    print("   Start 3 clients to simulate 3 organizations\n")

    history = start_server()
    print("Training complete. Results saved to training_log.json")