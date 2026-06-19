"""FedShield-CTI Flower client with PSI pre-round graph extension."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import flwr as fl
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from federated.client.org_client import OrgClient
from privacy.psi import BLOOM_PARAMS, ROUND_SALT, compute_intersection, extend_subgraph, hash_nodes


class FlowerClient(OrgClient):
    """Org client that runs PSI before each federated fit round."""

    def __init__(self):
        super().__init__()

        self.psi_enabled = os.environ.get("PSI_ENABLED", "1").strip().lower() not in {
            "0",
            "false",
            "no",
        }
        self.psi_max_hops = int(os.environ.get("PSI_MAX_HOPS", "1"))
        self.psi_bloom_dir = Path(os.environ.get("PSI_BLOOM_DIR", "privacy/blooms"))

        self.psi_seed_nodes: Set[str] = set()
        self.psi_expanded_nodes: Set[str] = set()
        self.psi_round_stats: Dict[str, int] = {}

    def _has_trainable_model(self) -> bool:
        return hasattr(self, "model") and self.model is not None

    def _node_ids(self) -> List[str]:
        node_ids: List[str] = []

        node_types = getattr(self.data, "node_types", [])
        for node_type in node_types:
            num_nodes = int(getattr(self.data[node_type], "num_nodes", 0) or 0)
            for idx in range(num_nodes):
                node_ids.append(f"{node_type}:{idx}")

        return node_ids

    def _adjacency(self) -> Dict[str, List[str]]:
        adjacency: Dict[str, List[str]] = {}

        edge_index_dict = getattr(self.data, "edge_index_dict", {})
        for (src_type, _relation, dst_type), edge_index in edge_index_dict.items():
            if edge_index is None:
                continue

            edge_pairs = edge_index.t().tolist()
            for src_idx, dst_idx in edge_pairs:
                src_key = f"{src_type}:{src_idx}"
                dst_key = f"{dst_type}:{dst_idx}"
                adjacency.setdefault(src_key, []).append(dst_key)

        return adjacency

    def _peer_org_ids(self) -> List[str]:
        current = self.org_id.upper()
        return [org_id for org_id in ("A", "B", "C") if org_id != current]

    def _local_bloom_path(self) -> Path:
        return self.psi_bloom_dir / f"org_{self.org_id.lower()}.bin"

    def _peer_bloom_path_candidates(self, peer_org_id: str) -> List[Path]:
        base = f"org_{peer_org_id.lower()}"
        return [
            self.psi_bloom_dir / f"{base}.bin",
            self.psi_bloom_dir / f"{base}.bloom",
        ]

    def _publish_local_bloom(self, local_bloom: bytearray) -> None:
        self.psi_bloom_dir.mkdir(parents=True, exist_ok=True)
        self._local_bloom_path().write_bytes(bytes(local_bloom))

    def _load_peer_blooms(self) -> Dict[str, bytearray]:
        peer_blooms: Dict[str, bytearray] = {}

        if not self.psi_bloom_dir.exists():
            return peer_blooms

        for peer_org_id in self._peer_org_ids():
            for candidate in self._peer_bloom_path_candidates(peer_org_id):
                if candidate.exists():
                    peer_blooms[peer_org_id] = bytearray(candidate.read_bytes())
                    break

        return peer_blooms

    def _refresh_psi_context(self) -> Dict[str, int]:
        local_node_ids = self._node_ids()
        local_bloom = hash_nodes(local_node_ids, params=BLOOM_PARAMS, salt=ROUND_SALT)
        self._publish_local_bloom(local_bloom)

        if not self.psi_enabled:
            self.psi_seed_nodes = set()
            self.psi_expanded_nodes = set(local_node_ids)
            self.psi_round_stats = {
                "local_nodes": len(local_node_ids),
                "seed_nodes": 0,
                "expanded_nodes": len(self.psi_expanded_nodes),
                "peer_blooms": 0,
            }
            return self.psi_round_stats

        peer_blooms = self._load_peer_blooms()
        if not peer_blooms:
            self.psi_seed_nodes = set()
            self.psi_expanded_nodes = set(local_node_ids)
            self.psi_round_stats = {
                "local_nodes": len(local_node_ids),
                "seed_nodes": 0,
                "expanded_nodes": len(self.psi_expanded_nodes),
                "peer_blooms": 0,
            }
            return self.psi_round_stats

        adjacency = self._adjacency()
        shared_nodes: Set[str] = set()

        for _peer_org_id, peer_bloom in peer_blooms.items():
            shared_nodes |= compute_intersection(
                local_node_ids,
                peer_bloom,
                params=BLOOM_PARAMS,
                salt=ROUND_SALT,
            )

        expanded_nodes = set(local_node_ids)
        expanded_nodes |= extend_subgraph(
            shared_nodes,
            adjacency,
            max_hops=self.psi_max_hops,
        )

        self.psi_seed_nodes = shared_nodes
        self.psi_expanded_nodes = expanded_nodes
        self.psi_round_stats = {
            "local_nodes": len(local_node_ids),
            "seed_nodes": len(shared_nodes),
            "expanded_nodes": len(expanded_nodes),
            "peer_blooms": len(peer_blooms),
        }

        try:
            self.data.psi_seed_nodes = sorted(shared_nodes)
            self.data.psi_expanded_nodes = sorted(expanded_nodes)
            self.data.psi_round_stats = dict(self.psi_round_stats)
        except Exception:
            pass

        return self.psi_round_stats

    def get_parameters(self, config) -> List[np.ndarray]:
        if self._has_trainable_model():
            return super().get_parameters(config)

        return [np.zeros((1,), dtype=np.float32)]

    def set_parameters(self, parameters: List[np.ndarray]):
        if self._has_trainable_model():
            super().set_parameters(parameters)

    def fit(self, parameters, config) -> Tuple[List[np.ndarray], int, Dict]:
        psi_stats = self._refresh_psi_context()
        print(
            f"[Org {self.org_id}] PSI ready — "
            f"peer_blooms={psi_stats['peer_blooms']} "
            f"seeds={psi_stats['seed_nodes']} "
            f"expanded={psi_stats['expanded_nodes']}"
        )

        if self._has_trainable_model():
            return super().fit(parameters, config)

        mu = config.get("proximal_mu", 0.01)
        print(f"[Org {self.org_id}] No model yet — skipping training, µ={mu}")

        return (
            self.get_parameters(config),
            int(psi_stats["expanded_nodes"]),
            {"f1": 0.0, "loss": 0.0},
        )

    def evaluate(self, parameters, config) -> Tuple[float, int, Dict]:
        if self._has_trainable_model():
            return super().evaluate(parameters, config)

        return 0.0, int(len(self._node_ids())), {"f1": 0.0, "auc": 0.0}


if __name__ == "__main__":
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=FlowerClient().to_client(),
    )