"""
test_psi.py

Unit tests for psi.py — Bloom Filter PSI pipeline.

Simulates 3 organisations (org_a, org_b, org_c) with realistic
CTI node sets and verifies:
    - hash_nodes()         : correct filter size, no false negatives
    - compute_intersection : known overlaps found, non-overlaps excluded
    - extend_subgraph      : BFS hop limits, max_nodes cap, empty seed
    - Cross-org PSI        : all 3 pairwise intersections are correct
"""

import unittest

from privacy.psi import (
    BLOOM_PARAMS,
    ROUND_SALT,
    BloomParams,
    compute_intersection,
    extend_subgraph,
    hash_nodes,
)


# ---------------------------------------------------------------------------
# Simulated org node sets (realistic CTI graph node IDs)
# ---------------------------------------------------------------------------

# Org A — large enterprise, many IPs and flow sessions
ORG_A_NODES = [
    "ip:0", "ip:1", "ip:2", "ip:3",
    "flow_session:0", "flow_session:1", "flow_session:2",
    "service:0", "service:1",
    "mitre_technique:0", "mitre_technique:1",
]

# Org B — mid-size org, shares some IPs and a MITRE technique with A
ORG_B_NODES = [
    "ip:1", "ip:2", "ip:10", "ip:11",           # ip:1 and ip:2 overlap with A
    "flow_session:10", "flow_session:11",
    "service:0", "service:5",                    # service:0 overlaps with A
    "mitre_technique:1", "mitre_technique:2",    # mitre_technique:1 overlaps with A
]

# Org C — small org, shares one IP with A and one MITRE technique with B
ORG_C_NODES = [
    "ip:2", "ip:20",                             # ip:2 overlaps with A and B
    "flow_session:20",
    "service:9",
    "mitre_technique:2",                         # mitre_technique:2 overlaps with B
]

# Known ground-truth intersections (no false positives at these params)
A_AND_B = {"ip:1", "ip:2", "service:0", "mitre_technique:1"}
A_AND_C = {"ip:2"}
B_AND_C = {"ip:2", "mitre_technique:2"}

# Shared adjacency for extend_subgraph tests (org_a's local graph)
ORG_A_ADJACENCY = {
    "ip:0":              ["flow_session:0", "flow_session:1"],
    "ip:1":              ["flow_session:2"],
    "ip:2":              ["service:0"],
    "flow_session:0":    ["service:0", "mitre_technique:0"],
    "flow_session:1":    ["service:1"],
    "flow_session:2":    ["mitre_technique:1"],
    "service:0":         ["mitre_technique:0"],
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHashNodes(unittest.TestCase):

    def test_output_length(self):
        """Filter bytearray must be exactly ceil(m/8) bytes."""
        import math
        bloom = hash_nodes(ORG_A_NODES, params=BLOOM_PARAMS, salt=ROUND_SALT)
        self.assertEqual(len(bloom), math.ceil(BLOOM_PARAMS.m / 8))

    def test_no_false_negatives(self):
        """Every inserted node must be found in its own filter."""
        bloom = hash_nodes(ORG_A_NODES, params=BLOOM_PARAMS, salt=ROUND_SALT)
        found = compute_intersection(ORG_A_NODES, bloom, params=BLOOM_PARAMS, salt=ROUND_SALT)
        for node in ORG_A_NODES:
            self.assertIn(node, found, f"False negative: '{node}' not found in its own filter")

    def test_empty_nodes(self):
        """Empty input should produce an all-zero filter."""
        bloom = hash_nodes([], params=BLOOM_PARAMS, salt=ROUND_SALT)
        self.assertTrue(all(b == 0 for b in bloom))

    def test_different_salts_produce_different_filters(self):
        """Filters built with different salts must differ."""
        bloom1 = hash_nodes(ORG_A_NODES, params=BLOOM_PARAMS, salt=b"salt-one")
        bloom2 = hash_nodes(ORG_A_NODES, params=BLOOM_PARAMS, salt=b"salt-two")
        self.assertNotEqual(bloom1, bloom2)

    def test_custom_params(self):
        """Smaller params should produce a shorter filter."""
        small_params = BloomParams(m=256, k=3)
        bloom = hash_nodes(ORG_A_NODES, params=small_params, salt=ROUND_SALT)
        self.assertEqual(len(bloom), 32)  # 256 bits / 8


class TestComputeIntersection(unittest.TestCase):

    def _bloom(self, nodes):
        return hash_nodes(nodes, params=BLOOM_PARAMS, salt=ROUND_SALT)

    def _intersect(self, local, remote_bloom):
        return compute_intersection(local, remote_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT)

    # --- Org A ↔ Org B ---
    def test_a_b_known_overlaps_found(self):
        bloom_b = self._bloom(ORG_B_NODES)
        result  = self._intersect(ORG_A_NODES, bloom_b)
        for node in A_AND_B:
            self.assertIn(node, result, f"A∩B: '{node}' should be in intersection")

    def test_a_b_non_overlaps_excluded(self):
        bloom_b = self._bloom(ORG_B_NODES)
        result  = self._intersect(ORG_A_NODES, bloom_b)
        a_only  = set(ORG_A_NODES) - set(ORG_B_NODES)
        for node in a_only:
            self.assertNotIn(node, result, f"A∩B: '{node}' is A-only, should not be in intersection")

    # --- Org A ↔ Org C ---
    def test_a_c_known_overlaps_found(self):
        bloom_c = self._bloom(ORG_C_NODES)
        result  = self._intersect(ORG_A_NODES, bloom_c)
        for node in A_AND_C:
            self.assertIn(node, result, f"A∩C: '{node}' should be in intersection")

    def test_a_c_non_overlaps_excluded(self):
        bloom_c = self._bloom(ORG_C_NODES)
        result  = self._intersect(ORG_A_NODES, bloom_c)
        a_only  = set(ORG_A_NODES) - set(ORG_C_NODES)
        for node in a_only:
            self.assertNotIn(node, result, f"A∩C: '{node}' is A-only, should not be in intersection")

    # --- Org B ↔ Org C ---
    def test_b_c_known_overlaps_found(self):
        bloom_c = self._bloom(ORG_C_NODES)
        result  = self._intersect(ORG_B_NODES, bloom_c)
        for node in B_AND_C:
            self.assertIn(node, result, f"B∩C: '{node}' should be in intersection")

    def test_b_c_non_overlaps_excluded(self):
        bloom_c = self._bloom(ORG_C_NODES)
        result  = self._intersect(ORG_B_NODES, bloom_c)
        b_only  = set(ORG_B_NODES) - set(ORG_C_NODES)
        for node in b_only:
            self.assertNotIn(node, result, f"B∩C: '{node}' is B-only, should not be in intersection")

    def test_empty_local_nodes(self):
        bloom_b = self._bloom(ORG_B_NODES)
        result  = self._intersect([], bloom_b)
        self.assertEqual(result, set())

    def test_wrong_salt_yields_no_intersection(self):
        """Mismatched salt means no shared bits — intersection must be empty."""
        bloom_b = hash_nodes(ORG_B_NODES, params=BLOOM_PARAMS, salt=b"wrong-salt")
        result  = compute_intersection(ORG_A_NODES, bloom_b, params=BLOOM_PARAMS, salt=ROUND_SALT)
        # With mismatched salts the known overlaps must NOT appear
        for node in A_AND_B:
            self.assertNotIn(node, result, f"Mismatched salt: '{node}' should not match")

    def test_symmetry(self):
        """A∩B and B∩A should both contain the known shared nodes."""
        bloom_a = self._bloom(ORG_A_NODES)
        bloom_b = self._bloom(ORG_B_NODES)
        a_sees_b = self._intersect(ORG_A_NODES, bloom_b)
        b_sees_a = self._intersect(ORG_B_NODES, bloom_a)
        for node in A_AND_B:
            self.assertIn(node, a_sees_b, f"A sees B: '{node}' missing")
            self.assertIn(node, b_sees_a, f"B sees A: '{node}' missing")


class TestExtendSubgraph(unittest.TestCase):

    def test_seed_nodes_always_included(self):
        """Seeds must be in the result regardless of hop count."""
        result = extend_subgraph(["ip:1"], ORG_A_ADJACENCY, max_hops=0)
        self.assertIn("ip:1", result)

    def test_max_hops_1(self):
        """At max_hops=1 from ip:0, only direct neighbours are added."""
        result = extend_subgraph(["ip:0"], ORG_A_ADJACENCY, max_hops=1)
        self.assertIn("ip:0",          result)
        self.assertIn("flow_session:0", result)
        self.assertIn("flow_session:1", result)
        # 2-hop nodes must NOT appear
        self.assertNotIn("service:0",        result)
        self.assertNotIn("mitre_technique:0", result)

    def test_max_hops_2(self):
        """At max_hops=2 from ip:0, two-hop neighbours are included."""
        result = extend_subgraph(["ip:0"], ORG_A_ADJACENCY, max_hops=2)
        self.assertIn("service:0",        result)
        self.assertIn("mitre_technique:0", result)
        self.assertIn("service:1",         result)
        # 3-hop node mitre_technique:1 (ip:0→ip:1 not in adj) must NOT appear
        self.assertNotIn("mitre_technique:1", result)

    def test_max_nodes_cap(self):
        """Result must never exceed max_nodes."""
        for cap in [1, 2, 3, 5]:
            result = extend_subgraph(["ip:0"], ORG_A_ADJACENCY, max_hops=3, max_nodes=cap)
            self.assertLessEqual(len(result), cap, f"max_nodes={cap} exceeded")

    def test_empty_seeds(self):
        """Empty seed list must return empty set."""
        result = extend_subgraph([], ORG_A_ADJACENCY, max_hops=2)
        self.assertEqual(result, set())

    def test_node_not_in_adjacency(self):
        """Seed node with no edges should return just itself."""
        result = extend_subgraph(["ip:3"], ORG_A_ADJACENCY, max_hops=1)
        self.assertEqual(result, {"ip:3"})

    def test_multiple_seeds(self):
        """Multiple seeds should each expand independently."""
        result = extend_subgraph(["ip:0", "ip:1"], ORG_A_ADJACENCY, max_hops=1)
        self.assertIn("ip:0",           result)
        self.assertIn("ip:1",           result)
        self.assertIn("flow_session:0", result)
        self.assertIn("flow_session:2", result)   # neighbour of ip:1

    def test_no_duplicate_nodes(self):
        """Returned set must have no duplicates (set property)."""
        result = extend_subgraph(["ip:0", "ip:1"], ORG_A_ADJACENCY, max_hops=2)
        # flow_session:0 reachable from both ip:0 directly and via ip:0→flow_session:0
        # Result is a set so duplicates are impossible — just verify it is a set
        self.assertIsInstance(result, set)

    def test_psi_then_extend_pipeline(self):
        """
        Full pipeline test:
        1. Org B builds its Bloom filter
        2. Org A computes intersection with Org B's filter
        3. Org A expands those shared nodes in its local graph
        4. Expanded set is a superset of the intersection
        """
        bloom_b     = hash_nodes(ORG_B_NODES, params=BLOOM_PARAMS, salt=ROUND_SALT)
        shared      = compute_intersection(ORG_A_NODES, bloom_b, params=BLOOM_PARAMS, salt=ROUND_SALT)
        expanded    = extend_subgraph(shared, ORG_A_ADJACENCY, max_hops=1)

        # All shared nodes must be in expanded
        for node in shared:
            self.assertIn(node, expanded, f"Shared node '{node}' missing from expanded set")

        # Expanded must be at least as large as shared
        self.assertGreaterEqual(len(expanded), len(shared))


if __name__ == "__main__":
    unittest.main(verbosity=2)