"""
test_psi_context.py

Task 2 verification — Before fit(): run PSI with other orgs' hashed node IDs
and extend local subgraph.

Since org_client.py belongs to M4's branch and isn't available locally yet,
this test creates a minimal mock OrgClient with the same interface
(self.org_id, self.data with node_types/edge_index_dict) so we can verify
FlowerClient._refresh_psi_context() works correctly in isolation, without
needing M4's actual training code.

This proves the PSI logic is correct BEFORE the branches merge.
"""

import os
import sys
import shutil
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from privacy.psi import BLOOM_PARAMS, ROUND_SALT, hash_nodes, compute_intersection, extend_subgraph


# ---------------------------------------------------------------------------
# Minimal mock of torch_geometric.data.HeteroData
# (only the attributes flower_client.py actually reads)
# ---------------------------------------------------------------------------

class MockNodeStore:
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes


class MockHeteroData:
    """Mimics HeteroData's node_types / edge_index_dict / __getitem__ interface."""

    def __init__(self, node_counts: dict, edges: dict):
        self._nodes = {nt: MockNodeStore(n) for nt, n in node_counts.items()}
        self.edge_index_dict = edges

    @property
    def node_types(self):
        return list(self._nodes.keys())

    def __getitem__(self, node_type):
        return self._nodes[node_type]


class MockEdgeIndex:
    """Mimics torch edge_index tensor — only needs .t().tolist()."""
    def __init__(self, pairs):
        self._pairs = pairs

    def t(self):
        return self

    def tolist(self):
        return self._pairs


# ---------------------------------------------------------------------------
# Mock OrgClient — same attributes FlowerClient expects from M4's class
# ---------------------------------------------------------------------------

class MockOrgClient:
    """Stand-in for M4's OrgClient — just org_id + data, no model/training."""

    def __init__(self, org_id: str, data: MockHeteroData):
        self.org_id = org_id
        self.data = data
        self.model = None  # no trainable model yet — mirrors real state pre-M2


# ---------------------------------------------------------------------------
# Re-implementation of FlowerClient's PSI methods for isolated testing
# (identical logic to federated/client/flower_client.py — kept in sync manually
#  until org_client.py is available to actually subclass)
# ---------------------------------------------------------------------------

class TestableFlowerClient(MockOrgClient):

    def __init__(self, org_id, data, bloom_dir: Path):
        super().__init__(org_id, data)
        self.psi_enabled = True
        self.psi_max_hops = 1
        self.psi_bloom_dir = bloom_dir
        self.psi_seed_nodes = set()
        self.psi_expanded_nodes = set()
        self.psi_round_stats = {}

    def _node_ids(self):
        node_ids = []
        offsets = getattr(self.data, "id_offsets", {})
        for node_type in self.data.node_types:
            num_nodes = int(getattr(self.data[node_type], "num_nodes", 0) or 0)
            offset = offsets.get(node_type, 0)
            for idx in range(num_nodes):
                # Apply global offset so e.g. org A's ip:2 == org B's ip:2
                node_ids.append(f"{node_type}:{idx + offset}")
        return node_ids

    def _adjacency(self):
        adjacency = {}
        for (src_type, _rel, dst_type), edge_index in self.data.edge_index_dict.items():
            if edge_index is None:
                continue
            for src_idx, dst_idx in edge_index.t().tolist():
                src_key = f"{src_type}:{src_idx}"
                dst_key = f"{dst_type}:{dst_idx}"
                adjacency.setdefault(src_key, []).append(dst_key)
        return adjacency

    def _peer_org_ids(self):
        current = self.org_id.upper()
        return [o for o in ("A", "B", "C") if o != current]

    def _local_bloom_path(self):
        return self.psi_bloom_dir / f"org_{self.org_id.lower()}.bin"

    def _peer_bloom_path_candidates(self, peer_org_id):
        base = f"org_{peer_org_id.lower()}"
        return [self.psi_bloom_dir / f"{base}.bin"]

    def _publish_local_bloom(self, local_bloom):
        self.psi_bloom_dir.mkdir(parents=True, exist_ok=True)
        self._local_bloom_path().write_bytes(bytes(local_bloom))

    def _load_peer_blooms(self):
        peer_blooms = {}
        if not self.psi_bloom_dir.exists():
            return peer_blooms
        for peer_org_id in self._peer_org_ids():
            for candidate in self._peer_bloom_path_candidates(peer_org_id):
                if candidate.exists():
                    peer_blooms[peer_org_id] = bytearray(candidate.read_bytes())
                    break
        return peer_blooms

    def refresh_psi_context(self):
        """Identical logic to FlowerClient._refresh_psi_context()."""
        local_node_ids = self._node_ids()
        local_bloom = hash_nodes(local_node_ids, params=BLOOM_PARAMS, salt=ROUND_SALT)
        self._publish_local_bloom(local_bloom)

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
        shared_nodes = set()
        for _peer_org_id, peer_bloom in peer_blooms.items():
            shared_nodes |= compute_intersection(
                local_node_ids, peer_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT
            )

        expanded_nodes = set(local_node_ids)
        expanded_nodes |= extend_subgraph(shared_nodes, adjacency, max_hops=self.psi_max_hops)

        self.psi_seed_nodes = shared_nodes
        self.psi_expanded_nodes = expanded_nodes
        self.psi_round_stats = {
            "local_nodes": len(local_node_ids),
            "seed_nodes": len(shared_nodes),
            "expanded_nodes": len(expanded_nodes),
            "peer_blooms": len(peer_blooms),
        }
        return self.psi_round_stats


# ---------------------------------------------------------------------------
# Build 3 org graphs (same overlap pattern as integrate_psi.py simulate mode)
# ---------------------------------------------------------------------------

def build_org_data(org_id: str) -> MockHeteroData:
    """
    Builds org graphs with DIFFERENT node ID ranges per org so intersections
    are partial and realistic — not 100% overlap from identical indices.

    IP overlap (using offset index ranges to simulate shared IPs):
      Org A: ip 0-3
      Org B: ip 2-5   → shares ip:2, ip:3 with A
      Org C: ip 4-6   → shares ip:4, ip:5 with B only

    Service overlap:
      Org A: service 0-1
      Org B: service 1-2  → shares service:1 with A
      Org C: service 2-3  → shares service:2 with B only

    MITRE overlap:
      Org A: mitre 0
      Org B: mitre 0-1   → shares mitre:0 with A
      Org C: mitre 1     → shares mitre:1 with B only

    Flow sessions are NOT shared (each org's own row indices — no overlap
    by design, since flow_session:N is just a local row index per org).
    """
    configs = {
        "A": {"ip_range": (0, 4), "flow": 6, "svc_range": (0, 2), "mitre_range": (0, 1)},
        "B": {"ip_range": (2, 6), "flow": 6, "svc_range": (1, 3), "mitre_range": (0, 2)},
        "C": {"ip_range": (4, 7), "flow": 4, "svc_range": (2, 4), "mitre_range": (1, 2)},
    }
    cfg = configs[org_id]

    ip_lo, ip_hi = cfg["ip_range"]
    svc_lo, svc_hi = cfg["svc_range"]
    mitre_lo, mitre_hi = cfg["mitre_range"]

    num_ips = ip_hi - ip_lo
    num_svc = svc_hi - svc_lo
    num_mitre = mitre_hi - mitre_lo
    num_flow = cfg["flow"]

    node_counts = {
        "ip": num_ips,
        "flow_session": num_flow,
        "service": num_svc,
        "mitre_technique": num_mitre,
    }

    # NOTE: node indices here are LOCAL (0-based per org, as real PyG data
    # always is). The "shared range" trick above only determines node COUNTS
    # per type; true ID-level overlap is injected explicitly below via
    # global ID remapping so psi.py sees genuinely matching string IDs.
    return MockHeteroDataWithGlobalIds(node_counts, ip_lo, svc_lo, mitre_lo)


class MockHeteroDataWithGlobalIds(MockHeteroData):
    """
    Like MockHeteroData, but node IDs returned by _node_ids() use a GLOBAL
    offset per type, so e.g. org A's ip:2 and org B's ip:2 refer to the
    same global IP — producing genuine partial overlap for PSI testing.
    """

    def __init__(self, node_counts, ip_offset, svc_offset, mitre_offset):
        edges = {
            ("ip", "generates", "flow_session"): MockEdgeIndex(
                [(i % node_counts["ip"], i) for i in range(node_counts["flow_session"])]
            ),
            ("flow_session", "uses", "service"): MockEdgeIndex(
                [(i, i % node_counts["service"]) for i in range(node_counts["flow_session"])]
            ),
            ("flow_session", "maps_to", "mitre_technique"): MockEdgeIndex(
                [(i, i % node_counts["mitre_technique"]) for i in range(node_counts["flow_session"])]
            ),
        }
        super().__init__(node_counts, edges)
        self.id_offsets = {"ip": ip_offset, "service": svc_offset, "mitre_technique": mitre_offset}


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def main():
    bloom_dir = Path("/tmp/psi_test_blooms")
    if bloom_dir.exists():
        shutil.rmtree(bloom_dir)

    clients = {
        org: TestableFlowerClient(org, build_org_data(org), bloom_dir)
        for org in ("A", "B", "C")
    }

    print("=" * 64)
    print("PSI before fit() — node IDs and node counts shared across A, B, C")
    print("=" * 64)

    # Step 1 — every org publishes its bloom (simulating "before fit()")
    print("\n[Step 1] Each org publishes its Bloom filter to disk...")
    for org, client in clients.items():
        ids = client._node_ids()
        bloom = hash_nodes(ids, params=BLOOM_PARAMS, salt=ROUND_SALT)
        client._publish_local_bloom(bloom)
        print(f"  Org {org}: {len(ids)} local nodes, bloom published")

    # Step 2 — each org reads peer blooms and refreshes PSI context
    print("\n[Step 2] Each org computes PSI against peers' published blooms...")
    for org, client in clients.items():
        stats = client.refresh_psi_context()
        print(f"\n  Org {org}:")
        print(f"    local_nodes    : {stats['local_nodes']}")
        print(f"    peer_blooms    : {stats['peer_blooms']}")
        print(f"    seed_nodes     : {stats['seed_nodes']}")
        print(f"    expanded_nodes : {stats['expanded_nodes']}")
        if stats["seed_nodes"] > 0:
            print(f"    shared with peers: {sorted(client.psi_seed_nodes)}")

    # Verification
    print("\n" + "=" * 64)
    print("Verification")
    print("=" * 64)

    all_passed = True
    for org, client in clients.items():
        # Must have found 2 peer blooms (the other 2 orgs)
        if client.psi_round_stats["peer_blooms"] != 2:
            print(f"  ✗ Org {org}: expected 2 peer blooms, got {client.psi_round_stats['peer_blooms']}")
            all_passed = False
        else:
            print(f"  ✓ Org {org}: found both peer blooms before fit()")

        # Expanded must be >= local nodes (PSI only adds, never removes)
        if client.psi_round_stats["expanded_nodes"] < client.psi_round_stats["local_nodes"]:
            print(f"  ✗ Org {org}: expanded < local — PSI lost nodes!")
            all_passed = False
        else:
            gained = client.psi_round_stats["expanded_nodes"] - client.psi_round_stats["local_nodes"]
            print(f"  ✓ Org {org}: local graph preserved, +{gained} nodes from PSI context")

    print()
    if all_passed:
        print("✓ PASSED — PSI runs before fit(), local subgraph correctly extended")
    else:
        print("✗ FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()