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

    TODO:
        - Hash each local node.
        - Check corresponding Bloom filter positions.
        - Return candidate intersection nodes.
    """
    raise NotImplementedError("compute_intersection not implemented.")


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

    TODO:
        - Perform BFS-based neighborhood expansion.
        - Respect hop constraints.
        - Respect maximum node constraints if specified.
    """
    raise NotImplementedError("extend_subgraph not implemented.")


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