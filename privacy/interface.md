# Contract: psi.py ↔ graph_builder.py + flower_client.py (PSI Pipeline)

## Purpose
Defines how node IDs flow from the org graphs into the PSI pipeline, how Bloom filters are exchanged between orgs, and how the expanded subgraph is handed back to the Flower client before each federated round.

---

## graph_builder.py → psi.py

### Org Graph Files
M1 saves three PyG `HeteroData` objects, one per org:

```
data/
  org_a.pt
  org_b.pt
  org_c.pt
```

Loaded via:

```python
import torch
graph = torch.load("data/org_a.pt")
```

### Node ID Convention (UPDATED — real identity)
PSI is only meaningful over identifiers that mean the same thing across orgs.
Positional indices (`ip:0`) do NOT — every org numbers its nodes `0..N-1`, so PSI
finds a spurious ~100% overlap. The only node type with a recoverable cross-org
identity is **`ip`** (real IP string, via M1's `org_x.ip_index.json` sidecar);
`flow_session` / `service` / `mitre` are org-local and are excluded from PSI.

Built by `privacy/real_identity.py` (single source of truth):

```python
from privacy.real_identity import psi_node_ids
node_ids = psi_node_ids(data, org_id)   # ["ip:192.168.1.10", "ip:10.0.0.1", ...]
```

Requires M1's sidecars at `data/graphs/<dataset>/org_x.ip_index.json`
(`python graph/export_ip_index.py`). Real overlap: A∩B=496, A∩C=520, B∩C=460,
all-three=426.

### Adjacency List (for `extend_subgraph`)
Built from `graph.edge_index_dict`:

```python
adjacency: Dict[str, List[str]] = {}
for (src_type, rel, dst_type), edge_index in graph.edge_index_dict.items():
    for src_idx, dst_idx in edge_index.T.tolist():
        src_key = f"{src_type}:{src_idx}"
        dst_key = f"{dst_type}:{dst_idx}"
        adjacency.setdefault(src_key, []).append(dst_key)
```

> **M1 must guarantee:** all `.pt` files are loadable and contain valid `node_types` and `edge_index_dict` before **Day 4**.

---

## psi.py Outputs

### `hash_nodes()` → Bloom Filter
```python
bloom_filter: bytearray   # Length = ceil(params.m / 8) bytes
                          # Shared with remote orgs — no raw node IDs exposed
```

### `compute_intersection()` → Candidate Nodes
```python
intersection: Set[str]   # Node IDs in format "{node_type}:{index}"
                         # False positives acceptable — add context without leaking topology
```

### `extend_subgraph()` → Expanded Subgraph
```python
expanded_nodes: Set[str]   # BFS-expanded superset of intersection up to max_hops
```

---

## psi.py → flower_client.py

### Usage Before Each Federated Round
Called inside `fit()` **before** local training begins:

```python
bloom = hash_nodes(local_node_ids, params=BLOOM_PARAMS, salt=ROUND_SALT)

# Exchange blooms with other orgs (simulated in-process for now)
shared_nodes = compute_intersection(local_node_ids, remote_bloom, params=BLOOM_PARAMS, salt=ROUND_SALT)

expanded = extend_subgraph(shared_nodes, adjacency, max_hops=1)

# Rebuild local graph to include expanded nodes, then train
```

### Agreed Defaults (hard-code in `config.py`)

```python
BLOOM_PARAMS = BloomParams(m=1 << 17, k=5)      # ~128 KB filter, 5 hash functions
ROUND_SALT   = b"fedshield-psi-v1"              # Must be identical across all orgs
```

> **Important:** `ROUND_SALT` must be identical across all org clients or intersection results will be empty.

---

## psi.py → org_client.py (Augmented Graph)

After PSI expansion, `flower_client.py` passes an augmented graph to the trainer. The augmented graph is the same PyG `HeteroData` schema — with additional shared nodes merged into the relevant node type tensors.

```python
augmented_graph: HeteroData   # Same type as org_a.pt / org_b.pt / org_c.pt
                              # Node feature tensors are expanded, not replaced
```

> **M4 must guarantee:** `org_client.py` reads node counts dynamically and does **not** hardcode tensor shapes:
> ```python
> num_nodes = data[node_type].num_nodes   # Always dynamic
> ```

---

## Responsibilities

| Module | Responsibilities |
|--------|------------------|
| **`graph_builder.py`** (M1) | Save `org_a.pt`, `org_b.pt`, `org_c.pt` with valid `node_types` and `edge_index_dict` by Day 4. |
| **`psi.py`** (M5) | Hash nodes, compute intersection, expand subgraph. No raw node IDs leave the local process. |
| **`flower_client.py`** (M5) | Run PSI before each `fit()`, merge expanded nodes into local graph, pass augmented graph to trainer. |
| **`org_client.py`** (M4) | Accept any valid `HeteroData` object; never hardcode node counts or tensor shapes. |

---

## PSI Results Schema

Written to `eval/m5_privacy/results/psi_results.json` (and `psi_results_v2.json` for v2):

```json
{
  "intersection_sizes": {
    "org_a_b": 0,
    "org_a_c": 0,
    "org_b_c": 0
  },
  "f1_with_psi":    0.0,
  "f1_without_psi": 0.0,
  "psi_uplift":     0.0
}
```

---

## Node Type Quick-Reference

The **Format** column is the PSI hash identity. Only `ip` participates in PSI (hashed by
**real IP string**); the other node types are model-schema only and are **not** PSI-hashed
(positional indices would alias across orgs — see the Node ID Convention note above).

| Node Type | PSI Format | Feature Dim | Notes |
|-----------|-----------|-------------|-------|
| `ip` | `"ip:{real_ip}"` (PSI) | 2 | `in_degree`, `out_degree` |
| `flow_session` | not in PSI | 46 (v3) / 38 (v2) | see `graph_schema.FLOW_FEATURE_COLS` |
| `service` | not in PSI | 3 | `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` |
| `mitre_technique` | not in PSI | 1 | integer technique index (embedded by model) |

> **Important:** If `FLOW_FEATURE_COLS` length changes, update this table immediately and notify **M2** (model owner) and **M4** (Flower client owner) to avoid dimension mismatch errors.