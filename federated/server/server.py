"""FedShield-CTI Federated Server with FedProx Strategy"""

import flwr as fl
from flwr.server.strategy import FedProx
from flwr.common import Parameters, Scalar
from typing import Dict
import logging
import json
from datetime import datetime

# Suppress deprecation warnings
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

def get_fedprox_strategy(proximal_mu: float = 0.01) -> FedProx:
    """Create FedProx strategy with specified proximal mu"""
    
    def fit_metrics_aggregation_fn(metrics):
        per_org = {}
        for i, (_, m) in enumerate(metrics):
            per_org[f"org_{i}_f1"] = m.get("f1", 0)
            per_org[f"org_{i}_loss"] = m.get("loss", 0)
        
        per_org["global_f1"] = sum(per_org[f"org_{i}_f1"] for i in range(len(metrics))) / len(metrics)
        per_org["avg_loss"] = sum(per_org[f"org_{i}_loss"] for i in range(len(metrics))) / len(metrics)
        return per_org
        
    strategy = FedProx(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=3,
        proximal_mu=proximal_mu,
        on_fit_config_fn=lambda r: {"proximal_mu": proximal_mu},
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
    )
    
    return strategy

def start_server(server_address: str = "127.0.0.1:8080", 
                 num_rounds: int = 20,
                 proximal_mu: float = 0.01):
    """Start the Flower server with FedProx"""
    
    strategy = get_fedprox_strategy(proximal_mu)
    
    # New API to avoid deprecation (if flower version >= 1.8)
    try:
        # Try new API first
        from flwr.server import ServerConfig, start_server
        config = ServerConfig(num_rounds=num_rounds)
        start_server(
            server_address=server_address,
            config=config,
            strategy=strategy
        )
    except:
        # Fallback to old API
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy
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
    print(f"Training complete. Results saved to training_log.json")