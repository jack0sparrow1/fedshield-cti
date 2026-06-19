"""
psi.py

Bloom Filter-based Private Set Intersection (PSI) for FedShield-CTI.
Orgs share Bloom filters (not raw node IDs) to find shared CTI entities
without disclosing private graph topology.
"""

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set


@dataclass
class BloomParams:
    """
    Configuration parameters for Bloom Filter PSI.

    Attributes:
        m: Number of bits in the Bloom filter.
        k: Number of hash functions.
    """
    m: int
    k: int


# Agreed defaults (must match across all orgs — see config.py)
BLOOM_PARAMS = BloomParams(m=1 << 17, k=5)   # ~128 KB filter, 5 hash functions
ROUND_SALT   = b"fedshield-psi-v1"


def hash_nodes(
    nodes: Iterable[str],
    params: BloomParams,
    salt: bytes = b"",
) -> bytearray:
    """
    Convert a collection of node IDs into a Bloom filter representation.

    Each node ID is hashed k times using SHA-256 with different salted seeds.
    The resulting bit positions are set in the filter. Raw node IDs never
    leave the local process — only the bytearray is shared with remote orgs.

    Args:
        nodes: Iterable of node identifiers, e.g. "ip:0", "flow_session:142".
        params: Bloom filter parameters (m bits, k hash functions).
        salt: Shared salt — must be identical across all orgs (use ROUND_SALT).

    Returns:
        Bloom filter as a bytearray of length ceil(m / 8).
    """
    num_bytes = math.ceil(params.m / 8)
    bloom = bytearray(num_bytes)

    for node_id in nodes:
        node_bytes = node_id.encode("utf-8")

        for seed in range(params.k):
            # Build a unique input per hash function using seed + salt + node
            seed_bytes = seed.to_bytes(4, byteorder="big")
            digest = hashlib.sha256(seed_bytes + salt + node_bytes).digest()

            # Take first 8 bytes of digest as a 64-bit integer, map to bit position
            bit_position = int.from_bytes(digest[:8], byteorder="big") % params.m

            # Set the bit
            byte_index = bit_position // 8
            bit_offset = bit_position % 8
            bloom[byte_index] |= (1 << bit_offset)

    return bloom


def compute_intersection(
    local_nodes: Iterable[str],
    remote_bloom: bytearray,
    params: BloomParams,
    salt: bytes = b"",
) -> Set[str]:
    """
    Identify candidate intersection nodes using a remote Bloom filter.

    Args:
        local_nodes: Local node identifiers.
        remote_bloom: Bloom filter received from another organization.
        params: Bloom filter parameters.
        salt: Shared salt — must match the salt used to build remote_bloom.

    Returns:
        Set of nodes that potentially belong to the intersection.

    Note:
        Bloom filters may produce false positives (a node appears to be in the
        remote set but is not). This is acceptable — it adds extra context nodes
        without leaking private topology.
    """
    candidates: Set[str] = set()
 
    for node_id in local_nodes:
        node_bytes = node_id.encode("utf-8")
        in_filter = True
 
        for seed in range(params.k):
            # Reproduce the exact same hashing used in hash_nodes()
            seed_bytes = seed.to_bytes(4, byteorder="big")
            digest = hashlib.sha256(seed_bytes + salt + node_bytes).digest()
 
            bit_position = int.from_bytes(digest[:8], byteorder="big") % params.m
            byte_index   = bit_position // 8
            bit_offset   = bit_position % 8
 
            # If any of the k bits is 0, node is definitely NOT in remote set
            if not (remote_bloom[byte_index] & (1 << bit_offset)):
                in_filter = False
                break
 
        if in_filter:
            candidates.add(node_id)
 
    return candidates


def extend_subgraph(
    seed_nodes: Iterable[str],
    adjacency: Dict[str, List[str]],
    max_hops: int = 1,
    max_nodes: Optional[int] = None,
) -> Set[str]:
    """
    Expand a local CTI subgraph starting from the seed nodes.

    Args:
        seed_nodes: Nodes obtained from the PSI stage.
        adjacency: Graph represented as an adjacency list.
        max_hops: Maximum BFS expansion depth.
        max_nodes: Optional limit on the number of nodes returned.

    Returns:
        Expanded set of nodes forming the local subgraph.
        Includes seed nodes themselves plus all BFS-reachable neighbours
        within max_hops. Edges are never disclosed — only node IDs are returned.
    """
    seeds = list(seed_nodes)
    if not seeds:
        return set()
 
    visited: Set[str] = set()
    queue: List[tuple] = []
 
    for node in seeds:
        if node not in visited:
            visited.add(node)
            queue.append((node, 0))
            # Cap can be hit by seeds alone (e.g. max_nodes=1)
            if max_nodes is not None and len(visited) >= max_nodes:
                return visited
            
    head = 0  # pointer — avoids repeated list.pop(0) which is O(n)
 
    while head < len(queue):
        node, depth = queue[head]
        head += 1
 
        if depth >= max_hops:
            continue
 
        for neighbour in adjacency.get(node, []):
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, depth + 1))
 
                # Honour max_nodes cap
                if max_nodes is not None and len(visited) >= max_nodes:
                    return visited
 
    return visited


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    nodes = ["ip:0", "ip:1", "flow_session:10", "service:3"]
    bloom = hash_nodes(nodes, params=BLOOM_PARAMS, salt=ROUND_SALT)

    expected_bytes = math.ceil(BLOOM_PARAMS.m / 8)
    assert len(bloom) == expected_bytes, (
        f"Expected {expected_bytes} bytes, got {len(bloom)}"
    )

    # A node that was inserted must always be found (no false negatives)
    for node in nodes:
        node_bytes = node.encode("utf-8")
        for seed in range(BLOOM_PARAMS.k):
            seed_bytes = seed.to_bytes(4, byteorder="big")
            digest = hashlib.sha256(
                seed_bytes + ROUND_SALT + node_bytes
            ).digest()
            bit_position = int.from_bytes(digest[:8], byteorder="big") % BLOOM_PARAMS.m
            byte_index = bit_position // 8
            bit_offset = bit_position % 8
            assert bloom[byte_index] & (1 << bit_offset), (
                f"Node '{node}' not found in its own Bloom filter — hashing bug."
            )

    print(f"hash_nodes OK — filter size: {len(bloom)} bytes")
    print(f"Nodes inserted : {nodes}")
    print(f"Non-zero bytes : {sum(1 for b in bloom if b != 0)} / {len(bloom)}")

    # --- compute_intersection sanity check ---
    # Org B has a partial overlap with org A's nodes
    org_b_nodes = ["ip:0", "ip:99", "flow_session:999", "service:3"]  # ip:0 and service:3 overlap
 
    bloom_a = hash_nodes(nodes, params=BLOOM_PARAMS, salt=ROUND_SALT)
    intersection = compute_intersection(org_b_nodes, bloom_a, params=BLOOM_PARAMS, salt=ROUND_SALT)
 
    # ip:0 and service:3 must be in the intersection (they are in both sets)
    assert "ip:0"     in intersection, "ip:0 should be in intersection"
    assert "service:3" in intersection, "service:3 should be in intersection"
 
    # ip:1 is in org A but NOT in org B's local_nodes — so it won't appear
    # ip:99 and flow_session:999 are only in org B — they must NOT be in intersection
    # (they can't be candidates since bloom_a doesn't contain them)
    assert "ip:99"           not in intersection, "ip:99 should not be in intersection"
    assert "flow_session:999" not in intersection, "flow_session:999 should not be in intersection"
 
    print(f"\ncompute_intersection OK")
    print(f"Org A nodes     : {nodes}")
    print(f"Org B nodes     : {org_b_nodes}")
    print(f"Intersection    : {sorted(intersection)}")
    print(f"(false positives possible but rare with these params)")

    # --- extend_subgraph sanity check ---
    adjacency = {
        "ip:0":            ["flow_session:10", "service:7"],
        "flow_session:10": ["service:3"],
        "service:3":       ["mitre_technique:1"],
    }
 
    expanded_1 = extend_subgraph(["ip:0"], adjacency, max_hops=1)
    assert "ip:0"              in expanded_1
    assert "flow_session:10"   in expanded_1
    assert "service:7"         in expanded_1
    assert "service:3"         not in expanded_1, "service:3 is 2 hops away"
    assert "mitre_technique:1" not in expanded_1, "mitre_technique:1 is 3 hops away"

    expanded_2 = extend_subgraph(["ip:0"], adjacency, max_hops=2)
    assert "service:3"         in expanded_2
    assert "mitre_technique:1" not in expanded_2, "mitre_technique:1 is 3 hops away"
 
    expanded_cap = extend_subgraph(["ip:0"], adjacency, max_hops=2, max_nodes=2)
    assert len(expanded_cap) <= 2, f"max_nodes=2 exceeded: got {len(expanded_cap)}"
 
    assert extend_subgraph([], adjacency) == set()
 
    print(f"\nextend_subgraph OK")
    print(f"max_hops=1 from ip:0 : {sorted(expanded_1)}")
    print(f"max_hops=2 from ip:0 : {sorted(expanded_2)}")
    print(f"max_nodes=2 cap      : {sorted(expanded_cap)}")