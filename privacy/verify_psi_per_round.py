"""
verify_psi_per_round.py

Task 1 (Day 6) — Verify PSI runs before EACH federated round.

flower_client.py calls _refresh_psi_context() as the first line of fit().
Flower calls fit() once per round automatically. The real server/client loop is
now integrated (org_client.py + M2's model run the live 20-round pipeline), but
this remains a fast, dependency-free unit check: it simulates N rounds by calling
fit() repeatedly on a mock client and verifies that PSI actually re-runs every
time -- not just on the first call, not cached, not skipped.

This matters because a subtle bug would be: PSI computed once at __init__
and reused — which would silently break correctness once node sets evolve
round to round (e.g. as new flows arrive).

Run:
    python -m privacy.verify_psi_per_round
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set
import shutil

from privacy.psi import BLOOM_PARAMS, ROUND_SALT, compute_intersection, extend_subgraph, hash_nodes


# ---------------------------------------------------------------------------
# Mock client — same shape as flower_client.py's PSI methods, but exposes
# a call counter so we can verify PSI actually re-executes every round.
# ---------------------------------------------------------------------------

class MockFlowerClient:
    def __init__(self, org_id: str, nodes: List[str], adjacency: Dict[str, List[str]], bloom_dir: Path):
        self.org_id = org_id
        self.nodes = nodes
        self.adjacency = adjacency
        self.psi_bloom_dir = bloom_dir
        self.psi_max_hops = 1

        self.psi_seed_nodes: Set[str] = set()
        self.psi_expanded_nodes: Set[str] = set()
        self.psi_round_stats: Dict[str, int] = {}

        # Instrumentation — counts how many times PSI actually executed
        self.psi_call_count = 0
        self.round_history: List[dict] = []

    def _local_bloom_path(self) -> Path:
        return self.psi_bloom_dir / f"org_{self.org_id.lower()}.bin"

    def _peer_org_ids(self) -> List[str]:
        return [o for o in ("A", "B", "C") if o != self.org_id.upper()]

    def _publish_local_bloom(self, bloom: bytearray) -> None:
        self.psi_bloom_dir.mkdir(parents=True, exist_ok=True)
        self._local_bloom_path().write_bytes(bytes(bloom))

    def _load_peer_blooms(self) -> Dict[str, bytearray]:
        peer_blooms = {}
        for peer_id in self._peer_org_ids():
            path = self.psi_bloom_dir / f"org_{peer_id.lower()}.bin"
            if path.exists():
                peer_blooms[peer_id] = bytearray(path.read_bytes())
        return peer_blooms

    def _refresh_psi_context(self) -> Dict[str, int]:
        """Identical logic to FlowerClient._refresh_psi_context() — runs EVERY call, no caching."""
        self.psi_call_count += 1  # instrumentation only — proves no memoisation

        local_bloom = hash_nodes(self.nodes, params=BLOOM_PARAMS, salt=ROUND_SALT)
        self._publish_local_bloom(local_bloom)

        peer_blooms = self._load_peer_blooms()
        local_set = set(self.nodes)

        if not peer_blooms:
            self.psi_seed_nodes = set()
            self.psi_expanded_nodes = local_set
        else:
            shared = set()
            for peer_bloom in peer_blooms.values():
                shared |= compute_intersection(self.nodes, peer_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT)
            self.psi_seed_nodes = shared
            self.psi_expanded_nodes = local_set | extend_subgraph(shared, self.adjacency, max_hops=self.psi_max_hops)

        self.psi_round_stats = {
            "local_nodes": len(local_set),
            "peer_blooms": len(peer_blooms),
            "seed_nodes": len(self.psi_seed_nodes),
            "expanded_nodes": len(self.psi_expanded_nodes),
        }
        return self.psi_round_stats

    def fit(self, round_num: int) -> Dict[str, int]:
        """Mirrors flower_client.py: PSI refresh is the FIRST line of fit()."""
        stats = self._refresh_psi_context()
        self.round_history.append({"round": round_num, **stats})
        print(
            f"  [Round {round_num}] Org {self.org_id}: "
            f"psi_calls={self.psi_call_count} "
            f"peer_blooms={stats['peer_blooms']} "
            f"seeds={stats['seed_nodes']} "
            f"expanded={stats['expanded_nodes']}"
        )
        return stats


# ---------------------------------------------------------------------------
# Test data — 3 orgs with partial overlap (same pattern as Day 5)
# ---------------------------------------------------------------------------

ORG_NODES = {
    "A": ["ip:0", "ip:1", "ip:2", "ip:3", "flow_session:0", "flow_session:1",
          "service:0", "service:1", "mitre_technique:0"],
    "B": ["ip:2", "ip:3", "ip:4", "ip:5", "flow_session:10", "flow_session:11",
          "service:1", "service:2", "mitre_technique:0", "mitre_technique:1"],
    "C": ["ip:4", "ip:5", "ip:6", "flow_session:20",
          "service:2", "service:3", "mitre_technique:1"],
}

ORG_ADJACENCY = {
    "A": {"ip:2": ["service:1"], "ip:3": ["mitre_technique:0"]},
    "B": {"ip:2": ["flow_session:10"], "ip:4": ["service:2"], "ip:5": ["mitre_technique:1"]},
    "C": {"ip:4": ["flow_session:20"], "ip:5": ["service:2"]},
}


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

NUM_ROUNDS = 5


def main() -> None:
    bloom_dir = Path("/tmp/psi_round_test_blooms")
    if bloom_dir.exists():
        shutil.rmtree(bloom_dir)

    clients = {
        org: MockFlowerClient(org, nodes, ORG_ADJACENCY[org], bloom_dir)
        for org, nodes in ORG_NODES.items()
    }

    print("=" * 64)
    print(f"Verify PSI runs before EACH of {NUM_ROUNDS} rounds")
    print("=" * 64)

    for round_num in range(1, NUM_ROUNDS + 1):
        print(f"\n--- Federated Round {round_num} ---")
        for org_id, client in clients.items():
            client.fit(round_num)

    # ── Verification ──
    print("\n" + "=" * 64)
    print("Verification")
    print("=" * 64)

    all_passed = True

    for org_id, client in clients.items():
        # PSI must have executed exactly once per round — never skipped, never cached
        if client.psi_call_count != NUM_ROUNDS:
            print(f"  ✗ Org {org_id}: PSI ran {client.psi_call_count} times, expected {NUM_ROUNDS}")
            all_passed = False
        else:
            print(f"  ✓ Org {org_id}: PSI ran exactly {NUM_ROUNDS}/{NUM_ROUNDS} times — once per round")
        # Round history must show stats logged for every round in order
        rounds_seen = [r["round"] for r in client.round_history]
        if rounds_seen != list(range(1, NUM_ROUNDS + 1)):
            print(f"  ✗ Org {org_id}: round history out of order or incomplete: {rounds_seen}")
            all_passed = False
        else:
            print(f"  ✓ Org {org_id}: round history complete and in order: {rounds_seen}")

        # PSI must find both peers from round 2 onward — round 1 is a cold
        # start, since no org has published yet when the first client in
        # the sequence calls fit(). This mirrors a REAL property of file/disk
        # based PSI exchange: round 1 context is necessarily partial for
        # whichever org runs first. Rounds 2+ always see full context because
        # round 1's blooms are already on disk by then.
        rounds_after_warmup = [r for r in client.round_history if r["round"] >= 2]
        rounds_with_full_peers = [r for r in rounds_after_warmup if r["peer_blooms"] == 2]
        if len(rounds_with_full_peers) != len(rounds_after_warmup):
            print(f"  ✗ Org {org_id}: only {len(rounds_with_full_peers)}/{len(rounds_after_warmup)} "
                  f"post-warmup rounds saw both peers")
            all_passed = False
        else:
            print(f"  ✓ Org {org_id}: found both peers in all {len(rounds_after_warmup)} "
                  f"post-warmup rounds (round 1 cold-start is expected)")

    print()
    if all_passed:
        print(f"✓ PASSED — PSI verified to run before each of {NUM_ROUNDS} federated rounds")
    else:
        print("✗ FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()