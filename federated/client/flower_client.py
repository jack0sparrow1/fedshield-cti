"""FedShield-CTI Flower client with PSI pre-round graph augmentation.

PSI here uses REAL cross-org identity (IP strings via M1's ip_index sidecar), not
positional indices, so the intersection is meaningful. Each round, before local
training, the client flags its `ip` nodes that a peer org also has
(`corroborated_by_peer`) — the privacy-faithful signal (only PSI set-membership,
which PSI already reveals, crosses orgs). M4's OrgClient.fit() then trains on the
augmented graph, so PSI actually influences federated training.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import flwr as fl
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from federated.client.org_client import OrgClient
from privacy.psi import BLOOM_PARAMS, ROUND_SALT, compute_intersection, hash_nodes
from privacy.real_identity import (
    apply_corroboration_flag,
    ip_node_ids,
    shared_ips_from_node_ids,
)


class FlowerClient(OrgClient):
    """Org client that runs real-IP PSI before each federated fit round."""

    def __init__(self):
        super().__init__()

        self.psi_enabled = os.environ.get("PSI_ENABLED", "1").strip().lower() not in {
            "0", "false", "no",
        }
        self.psi_bloom_dir = Path(os.environ.get("PSI_BLOOM_DIR", "privacy/blooms"))
        self.psi_dataset = os.environ.get("DATASET_VERSION", "NF-ToN-IoT-v3").strip()

        self.psi_seed_ips: Set[str] = set()
        self.psi_round_stats: Dict[str, int] = {}

        # Add an all-zero `corroborated_by_peer` column up front so EVERY client's
        # model has the same input dim (federated aggregation requires identical
        # architectures); PSI only flips these bits to 1 each round. Then rebuild
        # the model so its lazy layers initialize to the augmented dim. If the IP
        # sidecar is unavailable, degrade gracefully to plain federated training.
        self._psi_ready = False
        try:
            apply_corroboration_flag(self.data, set(), self.org_id, dataset=self.psi_dataset)
            from model import FedShieldRGAT  # M2's model package
            import torch

            self.model = FedShieldRGAT()
            self._ensure_model_initialized()
            self.model = self.model.to(self.device)
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), lr=0.001, weight_decay=5e-4
            )
            self._psi_ready = True
            print(f"[Org {self.org_id}] PSI corroboration column added (ip feature dim +1)")
        except FileNotFoundError as exc:
            self.psi_enabled = False
            print(f"[Org {self.org_id}] PSI disabled — ip_index sidecar missing: {exc}")

    # ------------------------------------------------------------------
    # Real-IP node ids (only `ip` has cross-org identity)
    # ------------------------------------------------------------------

    def _node_ids(self) -> List[str]:
        try:
            return ip_node_ids(self.org_id, dataset=self.psi_dataset)
        except FileNotFoundError:
            return []

    def _peer_org_ids(self) -> List[str]:
        current = self.org_id.upper()
        return [o for o in ("A", "B", "C") if o != current]

    def _local_bloom_path(self) -> Path:
        return self.psi_bloom_dir / f"org_{self.org_id.lower()}.bin"

    def _peer_bloom_path_candidates(self, peer_org_id: str) -> List[Path]:
        base = f"org_{peer_org_id.lower()}"
        return [self.psi_bloom_dir / f"{base}.bin", self.psi_bloom_dir / f"{base}.bloom"]

    def _publish_local_bloom(self, local_bloom: bytearray) -> None:
        # Write atomically: all three org clients run concurrently and read each
        # other's bloom files every round. A plain truncate-then-write lets a peer
        # read a half-written (short) file → IndexError in compute_intersection.
        # Write to a temp file then os.replace (atomic on the same filesystem) so a
        # reader only ever sees the old or the new complete file.
        self.psi_bloom_dir.mkdir(parents=True, exist_ok=True)
        final = self._local_bloom_path()
        tmp = final.with_name(f"{final.name}.tmp.{os.getpid()}")
        tmp.write_bytes(bytes(local_bloom))
        for _ in range(10):
            try:
                os.replace(tmp, final)
                return
            except PermissionError:
                # Windows: a peer has the file open for reading right now. The
                # bloom is deterministic, so the existing file is already correct;
                # retry briefly, then drop our temp and keep the valid old file.
                time.sleep(0.05)
        try:
            tmp.unlink()
        except OSError:
            pass

    def _load_peer_blooms(self) -> Dict[str, bytearray]:
        expected = math.ceil(BLOOM_PARAMS.m / 8)
        peer_blooms: Dict[str, bytearray] = {}
        if not self.psi_bloom_dir.exists():
            return peer_blooms
        for peer in self._peer_org_ids():
            for cand in self._peer_bloom_path_candidates(peer):
                if not cand.exists():
                    continue
                # Read robustly: on Windows a reader can hit PermissionError
                # (sharing violation) exactly while the peer is doing os.replace
                # onto this file. Retry through that brief window, then skip the
                # peer this round if still unavailable (picked up next round).
                raw = None
                for _ in range(10):
                    try:
                        raw = cand.read_bytes()
                        break
                    except (PermissionError, OSError):
                        time.sleep(0.05)
                # Also guard against a truncated read: a bloom must be exactly
                # ceil(m/8) bytes.
                if raw is not None and len(raw) == expected:
                    peer_blooms[peer] = bytearray(raw)
                    break
        return peer_blooms

    # ------------------------------------------------------------------
    # PSI per round: publish bloom, intersect with peers, flag shared IPs
    # ------------------------------------------------------------------

    def _refresh_psi_context(self) -> Dict[str, int]:
        local_ids = self._node_ids()
        if local_ids:
            self._publish_local_bloom(hash_nodes(local_ids, params=BLOOM_PARAMS, salt=ROUND_SALT))

        shared_ips: Set[str] = set()
        peer_blooms = self._load_peer_blooms() if self.psi_enabled else {}
        if peer_blooms and local_ids:
            shared_nodes: Set[str] = set()
            for peer_bloom in peer_blooms.values():
                shared_nodes |= compute_intersection(
                    local_ids, peer_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT
                )
            shared_ips = shared_ips_from_node_ids(shared_nodes)

        # Flip the corroboration bits on self.data so super().fit() trains on it.
        if self._psi_ready:
            apply_corroboration_flag(self.data, shared_ips, self.org_id, dataset=self.psi_dataset)

        self.psi_seed_ips = shared_ips
        self.psi_round_stats = {
            "local_ips": len(local_ids),
            "shared_ips": len(shared_ips),
            "peer_blooms": len(peer_blooms),
        }
        return self.psi_round_stats

    # ------------------------------------------------------------------
    # Flower hooks
    # ------------------------------------------------------------------

    def _has_trainable_model(self) -> bool:
        return getattr(self, "model", None) is not None

    def fit(self, parameters, config) -> Tuple[List[np.ndarray], int, Dict]:
        stats = self._refresh_psi_context()
        print(f"[Org {self.org_id}] PSI ready — peer_blooms={stats['peer_blooms']} "
              f"shared_ips={stats['shared_ips']} (of {stats['local_ips']} local IPs)")

        if self._has_trainable_model():
            params, n, metrics = super().fit(parameters, config)
            metrics = {**metrics, "psi_shared_ips": stats["shared_ips"]}
            return params, n, metrics

        return self.get_parameters(config), int(stats["shared_ips"]), {
            "f1": 0.0, "loss": 0.0, "psi_shared_ips": stats["shared_ips"],
        }

    def evaluate(self, parameters, config) -> Tuple[float, int, Dict]:
        if self._has_trainable_model():
            return super().evaluate(parameters, config)
        return 0.0, int(len(self._node_ids())), {"f1": 0.0, "auc": 0.0}


if __name__ == "__main__":
    server_address = os.environ.get("FEDSHIELD_SERVER_ADDRESS", "127.0.0.1:8080")
    fl.client.start_client(
        server_address=server_address,
        client=FlowerClient().to_client(),
    )
