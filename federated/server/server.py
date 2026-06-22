"""FedShield-CTI Federated Server with FedProx Strategy"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

# Make the repo root importable regardless of launch method (`python
# federated/server/server.py`, `python -m federated.server.server`, or via the
# orchestrator) so `from audit.backend import contract_wrapper` (M3) resolves.
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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
    """Logs per-round metrics to file and console, preserving historical runs with timestamped filenames"""
    def __init__(self, log_file="eval/m4_server/training_log.json"):
        import os
        from pathlib import Path
        
        self.base_log_file = log_file
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.mu = 0.01
        self.dataset = os.environ.get("DATASET_VERSION", "NF-ToN-IoT-v3").strip()
        
        self._update_timestamped_filename()
        os.makedirs(os.path.dirname(self.base_log_file), exist_ok=True)
        self.history = []
        
    def _update_timestamped_filename(self):
        from pathlib import Path
        path = Path(self.base_log_file)
        self.timestamped_log_file = str(path.with_name(f"{path.stem}_{self.dataset}_mu_{self.mu}_{self.timestamp}{path.suffix}"))
        
    def configure(self, dataset: str, mu: float):
        self.dataset = dataset
        self.mu = mu
        self._update_timestamped_filename()
    
    def log_round(self, round_num: int, metrics: Dict):
        dataset_version = metrics.get("dataset_version", self.dataset).strip()
        
        # If dataset version changed dynamically during training, rename/update files
        if dataset_version != self.dataset:
            import os
            old_timestamped_file = self.timestamped_log_file
            self.dataset = dataset_version
            self._update_timestamped_filename()
            
            if os.path.exists(old_timestamped_file):
                try:
                    os.rename(old_timestamped_file, self.timestamped_log_file)
                except Exception:
                    pass
                    
        entry = {
            "round": round_num,
            "timestamp": datetime.now().isoformat(),
            "dataset_version": self.dataset,
            **metrics
        }
        self.history.append(entry)
        
        # Save to both standard and timestamped filenames
        for file_path in [self.base_log_file, self.timestamped_log_file]:
            with open(file_path, 'w') as f:
                json.dump(self.history, f, indent=2)
                
        logging.info(f"Round {round_num} complete [{self.dataset}]: {metrics}")
    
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

            # Hook for M3 (Contract 7). The audit layer always writes a signed-log
            # entry and additionally commits on-chain when configured. Any failure
            # here (module missing, RPC down, ABI absent) must NOT kill aggregation,
            # so we degrade gracefully on every exception, not just ImportError.
            try:
                from audit.backend import contract_wrapper as audit
                audit.commit_round(
                    round_id=server_round,
                    aggregated_model=parameters
                )
                logging.info(f"Round {server_round} committed to audit layer")
            except Exception as exc:  # noqa: BLE001 — audit must never break training
                logging.warning(f"Round {server_round} audit commit skipped: {exc}")

        return aggregated


def get_fit_metrics_aggregation_fn(proximal_mu: float):
    def fit_metrics_aggregation_fn(metrics):
        per_org = {}
        if not metrics:
            return {"global_f1": 0.0, "avg_loss": 0.0}
        
        f1_scores = []
        loss_scores = []
        dataset_versions = set()
        
        for _, m in metrics:
            org_id = m.get("org_id", "unknown")
            f1 = m.get("f1", 0)
            loss = m.get("loss", 0)
            ds = m.get("dataset_version")
            if ds:
                dataset_versions.add(ds)
            
            per_org[f"org_{org_id}_f1"] = f1
            per_org[f"org_{org_id}_loss"] = loss
            
            f1_scores.append(f1)
            loss_scores.append(loss)

        per_org["global_f1"] = sum(f1_scores) / len(f1_scores)
        per_org["avg_loss"] = sum(loss_scores) / len(loss_scores)
        
        if dataset_versions:
            per_org["dataset_version"] = list(dataset_versions)[0]
            
        return per_org
    return fit_metrics_aggregation_fn


def get_evaluate_metrics_aggregation_fn():
    """Weighted aggregation of per-org evaluation metrics (F1, AUC-ROC)."""
    def evaluate_metrics_aggregation_fn(metrics):
        if not metrics:
            return {"f1": 0.0, "auc": 0.0}
        total_examples = sum(n for n, _ in metrics)
        if total_examples == 0:
            return {"f1": 0.0, "auc": 0.0}
        weighted_f1 = sum(n * m.get("f1", 0.0) for n, m in metrics) / total_examples
        # clients may send either 'auc' or 'auc_roc'
        weighted_auc = sum(
            n * m.get("auc_roc", m.get("auc", 0.0)) for n, m in metrics
        ) / total_examples
        return {"f1": weighted_f1, "auc": weighted_auc}
    return evaluate_metrics_aggregation_fn


def build_strategy(proximal_mu: float = 0.01, min_clients: int = 1, local_epochs: int = 5) -> FedShieldStrategy:
    """Build FedShieldStrategy with FedProx + audit hook"""
    return FedShieldStrategy(
        proximal_mu=proximal_mu,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        on_fit_config_fn=lambda r: {
            "proximal_mu": proximal_mu,
            "round": r,
            "local_epochs": local_epochs,
        },
        fit_metrics_aggregation_fn=get_fit_metrics_aggregation_fn(proximal_mu),
        evaluate_metrics_aggregation_fn=get_evaluate_metrics_aggregation_fn(),
    )


def start_server(
    server_address: str = "127.0.0.1:8080",
    num_rounds: int = 20,
    proximal_mu: float = 0.01,
    min_clients: int = 1,
    local_epochs: int = 5,
    dataset: str = "NF-ToN-IoT-v3",
):
    """Start the Flower server with FedShieldStrategy"""
    logger.configure(dataset, proximal_mu)
    strategy = build_strategy(proximal_mu, min_clients=min_clients, local_epochs=local_epochs)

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
    parser.add_argument("--min-clients", type=int, default=int(os.environ.get("FEDSHIELD_MIN_CLIENTS", "3")))
    parser.add_argument("--local-epochs", type=int, default=int(os.environ.get("FEDSHIELD_LOCAL_EPOCHS", "5")))
    parser.add_argument("--dataset", default=os.environ.get("DATASET_VERSION", "NF-ToN-IoT-v3"), help="Dataset name/version")
    args = parser.parse_args()

    os.environ["DATASET_VERSION"] = args.dataset.strip()

    print("=" * 50)
    print("FedShield-CTI Server Starting...")
    print(f"Server Address:  {args.server_address}")
    print(f"FedProx µ      = {args.proximal_mu}")
    print(f"Rounds         = {args.num_rounds}")
    print(f"Local epochs   = {args.local_epochs}")
    print(f"Min clients    = {args.min_clients}")
    print(f"Dataset        = {args.dataset}")
    print("Waiting for clients to connect...")
    print("=" * 50)
    print("\n💡 TIP: In 3 separate terminals run:")
    print(f"   python federated/client/org_client.py --org A --dataset {args.dataset}")
    print(f"   python federated/client/org_client.py --org B --dataset {args.dataset}")
    print(f"   python federated/client/org_client.py --org C --dataset {args.dataset}\n")

    history = start_server(
        server_address=args.server_address,
        num_rounds=args.num_rounds,
        proximal_mu=args.proximal_mu,
        min_clients=args.min_clients,
        local_epochs=args.local_epochs,
        dataset=args.dataset,
    )
    print("Training complete. Results saved to eval/m4_server/training_log.json")