"""
simulate_psi_exchange.py

Task 3 — Simulate PSI exchange between 3 orgs in the SAME process.

No disk I/O, no Flower, no networking. All 3 orgs' Bloom filters are held
in memory in a single Python dict and exchanged directly by function calls.
This is the simplest possible proof that the PSI round-trip (hash → exchange
→ intersect → extend) works correctly across 3 parties before wiring it into
the real federated round (Flower client/server, separate processes).

Run:
    python privacy/simulate_psi_exchange.py
"""

from __future__ import annotations

from typing import Dict, List, Set

from privacy.psi import (
    BLOOM_PARAMS,
    ROUND_SALT,
    compute_intersection,
    extend_subgraph,
    hash_nodes,
)


# ---------------------------------------------------------------------------
# 3 org node sets + adjacency (same shape as real org graphs: ip / flow_session
# / service / mitre_technique, partial overlaps across orgs)
# ---------------------------------------------------------------------------

ORG_NODES: Dict[str, List[str]] = {
    "A": [
        "ip:0", "ip:1", "ip:2", "ip:3",
        "flow_session:0", "flow_session:1", "flow_session:2",
        "service:0", "service:1",
        "mitre_technique:0",
    ],
    "B": [
        "ip:2", "ip:3", "ip:4", "ip:5",          # shares ip:2, ip:3 with A
        "flow_session:10", "flow_session:11",
        "service:1", "service:2",                 # shares service:1 with A
        "mitre_technique:0", "mitre_technique:1",  # shares mitre:0 with A
    ],
    "C": [
        "ip:4", "ip:5", "ip:6",                   # shares ip:4, ip:5 with B
        "flow_session:20",
        "service:2", "service:3",                  # shares service:2 with B
        "mitre_technique:1",                        # shares mitre:1 with B
    ],
}

ORG_ADJACENCY: Dict[str, Dict[str, List[str]]] = {
    "A": {
        "ip:0": ["flow_session:0"],
        "ip:1": ["flow_session:1"],
        "ip:2": ["flow_session:2", "service:1"],
        "ip:3": ["service:0"],
        "flow_session:0": ["service:0"],
        "flow_session:1": ["service:1"],
        "flow_session:2": ["mitre_technique:0"],
    },
    "B": {
        "ip:2": ["flow_session:10"],
        "ip:3": ["flow_session:11"],
        "ip:4": ["service:2"],
        "ip:5": ["service:1"],
        "flow_session:10": ["service:1", "mitre_technique:0"],
        "flow_session:11": ["service:2", "mitre_technique:1"],
    },
    "C": {
        "ip:4": ["flow_session:20"],
        "ip:5": ["service:2"],
        "ip:6": ["service:3"],
        "flow_session:20": ["mitre_technique:1"],
    },
}


# ---------------------------------------------------------------------------
# In-memory "network" — a plain dict standing in for the real exchange
# ---------------------------------------------------------------------------

class InMemoryBloomExchange:
    """
    Minimal stand-in for the network/disk layer. In production this is
    replaced by Flower's client<->server message passing or the file-based
    publish/load used in flower_client.py. Here it's just a dict, because
    everything runs in one process.
    """

    def __init__(self):
        self._blooms: Dict[str, bytearray] = {}

    def publish(self, org_id: str, bloom: bytearray) -> None:
        self._blooms[org_id] = bloom

    def get(self, org_id: str) -> bytearray:
        return self._blooms[org_id]

    def peers_of(self, org_id: str) -> List[str]:
        return [o for o in self._blooms if o != org_id]


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_round(round_num: int = 1) -> Dict[str, dict]:
    print(f"\n{'='*64}")
    print(f"PSI Exchange Simulation — Round {round_num} (in-process, 3 orgs)")
    print(f"{'='*64}")

    exchange = InMemoryBloomExchange()

    # Step 1 — every org hashes its local nodes and publishes the Bloom filter
    print("\n[Step 1] Each org builds and publishes its Bloom filter")
    for org_id, nodes in ORG_NODES.items():
        bloom = hash_nodes(nodes, params=BLOOM_PARAMS, salt=ROUND_SALT)
        exchange.publish(org_id, bloom)
        print(f"  Org {org_id}: {len(nodes)} nodes → {len(bloom)}-byte filter published")

    # Step 2 — every org computes intersection against each peer's filter,
    # then extends its local subgraph from the union of all shared nodes
    print("\n[Step 2] Each org computes PSI against peers and extends locally")
    results: Dict[str, dict] = {}

    for org_id in ORG_NODES:
        local_nodes = ORG_NODES[org_id]
        local_set = set(local_nodes)
        peers = exchange.peers_of(org_id)

        shared_nodes: Set[str] = set()
        for peer_id in peers:
            peer_bloom = exchange.get(peer_id)
            shared_nodes |= compute_intersection(
                local_nodes, peer_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT
            )

        expanded = local_set | extend_subgraph(
            shared_nodes, ORG_ADJACENCY[org_id], max_hops=1
        )

        gained = expanded - local_set
        results[org_id] = {
            "local_count": len(local_set),
            "peers": peers,
            "shared_with_peers": sorted(shared_nodes),
            "expanded_count": len(expanded),
            "gained_nodes": sorted(gained),
        }

        print(f"\n  Org {org_id} (peers: {', '.join(peers)})")
        print(f"    local nodes      : {len(local_set)}")
        print(f"    shared candidates: {sorted(shared_nodes)}")
        print(f"    expanded nodes   : {len(expanded)}  (+{len(gained)} new)")
        if gained:
            print(f"    gained via PSI   : {sorted(gained)}")

    return results


def verify(results: Dict[str, dict]) -> bool:
    print(f"\n{'='*64}")
    print("Verification")
    print(f"{'='*64}")

    all_passed = True

    # Every org should see exactly 2 peers (the other 2 orgs)
    for org_id, r in results.items():
        if len(r["peers"]) != 2:
            print(f"  ✗ Org {org_id}: expected 2 peers, saw {len(r['peers'])}")
            all_passed = False
        else:
            print(f"  ✓ Org {org_id}: exchanged with both peers ({', '.join(r['peers'])})")

    # Known ground-truth overlaps must be found
    expected = {
        "A": {"ip:2", "ip:3", "service:1", "mitre_technique:0"},
        "B": {"ip:2", "ip:3", "ip:4", "ip:5", "service:1", "service:2", "mitre_technique:0", "mitre_technique:1"},
        "C": {"ip:4", "ip:5", "service:2", "mitre_technique:1"},
    }
    for org_id, expected_shared in expected.items():
        actual_shared = set(results[org_id]["shared_with_peers"])
        missing = expected_shared - actual_shared
        if missing:
            print(f"  ✗ Org {org_id}: missing expected overlaps {missing}")
            all_passed = False
        else:
            print(f"  ✓ Org {org_id}: all {len(expected_shared)} expected overlaps found")

    # No org should ever lose nodes (expanded >= local)
    for org_id, r in results.items():
        if r["expanded_count"] < r["local_count"]:
            print(f"  ✗ Org {org_id}: expanded ({r['expanded_count']}) < local ({r['local_count']})")
            all_passed = False
        else:
            print(f"  ✓ Org {org_id}: local graph preserved ({r['local_count']} → {r['expanded_count']})")

    return all_passed


def main() -> None:
    results = simulate_round(round_num=1)
    passed = verify(results)

    print(f"\n{'='*64}")
    if passed:
        print("✓ PASSED — PSI exchange simulated end-to-end in one process")
    else:
        print("✗ FAILED")
        raise SystemExit(1)
    print(f"{'='*64}")


if __name__ == "__main__":
    main()