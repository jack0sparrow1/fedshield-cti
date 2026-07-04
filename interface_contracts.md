# FedShield-CTI Interface Contracts

This document is the single integration contract for the five project members.
It combines the individual M1-M5 contracts into one source of truth for data,
graphs, model training, federated learning, PSI, audit logging, evaluation, and
xAI handoffs.

Dataset-specific constants and attack mappings live in `graph/graph_schema.py`.

## Ownership

| Member | Area                                                               | Primary files                                                |
| ------ | ------------------------------------------------------------------ | ------------------------------------------------------------ |
| M1     | Dataset schema, partitioning, graph construction, cyber evaluation | `graph/`, `eval/m1_cyber/`                                   |
| M2     | R-GAT model, local training, evaluation helpers, xAI               | `model/`, `eval/m2_aiml/`                                    |
| M3     | Verifiable aggregation and audit backends                          | `audit/`, `eval/m3_audit/`                                   |
| M4     | Flower server/client integration and FedProx                       | `federated/server/`, `federated/client/`, `eval/m4_server/`  |
| M5     | PSI, privacy metrics, PSI-integrated client flow                   | `privacy/`, `federated/flower_client.py`, `eval/m5_privacy/` |

## Contract 1: Raw CSV -> Org Partitions

Owner: M1  
Producer: `graph/org_partition.py`  
Consumers: `graph/graph_builder.py`, all downstream members

### Supported Inputs

| Dataset            | Raw CSV                                           |
| ------------------ | ------------------------------------------------- |
| `NF-ToN-IoT-v2`    | `data/NF-ToN-IoT-v2/NF-ToN-IoT-v2.csv`            |
| `NF-ToN-IoT-v3`    | `data/NF-ToN-IoT-v3/NF-ToN-IoT-v3.csv`            |
| `NF-CICIDS2018-v2` | `data/NF-CICIDS2018-v2/NF-CSE-CIC-IDS2018-v2.csv` |
| `NF-CICIDS2018-v3` | `data/NF-CICIDS2018-v3/NF-CICIDS2018-v3.csv`      |

### Outputs

```text
data/partitions/<dataset>/org_a.csv
data/partitions/<dataset>/org_b.csv
data/partitions/<dataset>/org_c.csv
graph/partition_stats-<dataset>.json
```

Partitioning supports two modes. Under `attack_family` (headline), attack rows
are assigned by dataset-specific attack group (`ATTACK_TO_ORG` in
`graph_schema.py`) and benign rows are split evenly across all orgs. Under
`dirichlet`, every class — including benign, which is pinned to `BENIGN_ALPHA`
(5.0, near-IID) so org sizes stay comparable — gets an independent `Dir(alpha)`
draw across orgs. Sampling is stratified by `Attack` and streamed in 1M-row
chunks; rare classes are floored to `MIN_CLASS_ROWS` (500) sampled rows.
Dirichlet outputs are written to `data/partitions/<dataset>-dirichlet-a<alpha>/`
and `graph/partition_stats-<dataset>-dirichlet-a<alpha>.json`.

### Partition Stats Schema

```json
{
  "dataset": "NF-ToN-IoT-v3",
  "partition_mode": "attack_family",
  "dirichlet_alpha": null,
  "dirichlet_benign_alpha": null,
  "random_seed": 42,
  "stratified_sample_frac": 0.03,
  "min_class_rows": 500,
  "split_ratios": { "train": 0.7, "val": 0.1, "test": 0.2 },
  "total_sampled": 826309,
  "orgs": {
    "A": {
      "rows": 275437,
      "label_distribution": { "0": 228564, "1": 46873 },
      "attack_distribution": { "Benign": 228564, "scanning": 40769, "dos": 6104 },
      "split_counts": { "train": 192804, "test": 55091, "val": 27542 },
      "binary_class_weights": { "0": 0.6025, "1": 2.9381 },
      "unique_src_ips": 335,
      "unique_dst_ips": 1019
    }
  },
  "attack_class_jsd": { "A_vs_B": 0.5895, "A_vs_C": 0.6192, "B_vs_C": 0.7081 },
  "binary_label_jsd": { "A_vs_B": 0.2811, "A_vs_C": 0.3228, "B_vs_C": 0.0432 }
}
```

`attack_class_jsd` is the family-level (multi-class) non-IID measure;
`binary_label_jsd` is the benign-vs-attack non-IID measure. `binary_class_weights`
are per-org inverse-frequency weights for class-weighted cross-entropy — each org
computes its own; do not hardcode a global value. For `dirichlet` runs,
`dirichlet_alpha` and `dirichlet_benign_alpha` are populated and `partition_mode`
is `"dirichlet"`.

### Known Limitations

These are documented, intentionally-scoped gaps in the partitioning strategy —
not bugs, and not planned for this phase:

- `attack_family` org assignment (`ATTACK_TO_ORG` in `graph_schema.py`) is a
  hand-designed threat-specialization scenario, not derived from real
  organizational or topological data.
- `ORG_IDS = ("A", "B", "C")` is hard-coded to 3 orgs; federated-uplift claims
  are not validated at 5-10 clients.
- Partitions are generated once and are static — there is no dynamic-join /
  streaming-arrival scenario for orgs entering mid-experiment.

## Contract 2: Org Partitions -> Graph Objects

Owner: M1  
Producer: `graph/graph_builder.py`  
Consumers: M2 model, M5 PSI, M4 clients, M1/M4 evaluation

`graph_builder.py` supports two output representations:

| Format         | CLI                 | Dependency                 | Intended use                             |
| -------------- | ------------------- | -------------------------- | ---------------------------------------- |
| NetworkX       | `--format networkx` | `networkx`                 | Inspection/debug/export                  |
| PyG HeteroData | `--format pyg`      | `torch`, `torch_geometric` | Model training and PSI/federated handoff |

Saved graph paths when `--save` is used:

```text
data/graphs/<dataset>/org_a.gpickle
data/graphs/<dataset>/org_b.gpickle
data/graphs/<dataset>/org_c.gpickle

data/graphs/<dataset>/org_a.pt
data/graphs/<dataset>/org_b.pt
data/graphs/<dataset>/org_c.pt
```

### PyG HeteroData Schema

```python
HeteroData {
  ip: {
    x: Tensor[N_ip, 2]              # [in_degree, out_degree], log1p + z-scored
  }
  flow_session: {
    x: Tensor[N_flow, F_flow]       # NetFlow v2: 38, NetFlow v3: 46; log1p + train-mask z-score
    y: Tensor[N_flow]               # int64, 0=benign, 1=attack (binary detection target)
    attack_type: Tensor[N_flow]     # int64, 0..9 multi-class code (ATTACK_TYPE_INDEX); typing target
    train_mask: Tensor[N_flow]      # bool, disjoint train/val/test (v3 per-class temporal, v2 stratified)
    val_mask:   Tensor[N_flow]      # bool
    test_mask:  Tensor[N_flow]      # bool
  }
  service: {
    x: Tensor[N_svc, 3]             # [port, protocol, mode(L7_PROTO)], z-scored (port -1 = "other" bucket)
  }
  # All feature-bearing node types are standardized so the GAT receives inputs on a
  # common scale (raw ip degrees / service ports otherwise destabilize training).
  mitre_technique: {                # FEATURE-ONLY, no edges (see note below); dropped before to_hetero
    x: Tensor[N_technique, 1]       # technique/category index
    technique_id: list[str]
    technique_name: list[str]
  }

  # Three semantic relations, each with its reverse so flow nodes can aggregate
  # from shared IPs and services (only `generates` originally pointed into flows).
  (ip, communicates_with, ip):          { edge_index: Tensor[2, E1] }
  (ip, generates, flow_session):        { edge_index: Tensor[2, E2] }
  (flow_session, uses, service):        { edge_index: Tensor[2, E3] }
  (ip, rev_communicates_with, ip):      { edge_index: Tensor[2, E1] }
  (flow_session, rev_generates, ip):    { edge_index: Tensor[2, E2] }
  (service, rev_uses, flow_session):    { edge_index: Tensor[2, E3] }
}
```

> **No `maps_to` edge in the PyG model graph.** Every attack flow had exactly one
> edge to its MITRE node and benign flows had none, so message passing read the
> label straight off the topology (label leak). Attack type is now the
> `flow_session.attack_type` target tensor; MITRE nodes are kept feature-only (no
> edges) for schema completeness and are dropped before `to_hetero`. The builder
> asserts no `maps_to` edge is present in the PyG graph. If a technique-prediction
> head is ever added, build a `maps_to` adjacency from **train** flows only and
> use it as a target — never as an encoder input.

All consumers must read node counts and feature dimensions dynamically:

```python
num_nodes = data[node_type].num_nodes
flow_dim = data["flow_session"].x.shape[1]
```

### NetworkX MultiDiGraph Schema

| Node type         | Key shape                   | Required attributes                                    |
| ----------------- | --------------------------- | ------------------------------------------------------ |
| `ip`              | `("ip", ip_addr)`           | `node_type`, `in_degree`, `out_degree`                 |
| `flow_session`    | `("flow", row_idx)`         | `node_type`, `features`, `label`, `attack`             |
| `service`         | `("svc", (port, protocol))` | `node_type`, `port`, `protocol`, `l7_proto`            |
| `mitre_technique` | `("mitre", technique_id)`   | `node_type`, `technique_id`, `technique_name`, `index` |

Edges must include one of these `edge_type` values:

```text
communicates_with | generates | uses | maps_to
```

The NetworkX export retains `maps_to` (tagged `aux=True`) for the conceptual C1
view and visualization only; it is **not** a model input. Reverse edges are added
only during PyG conversion, so the NetworkX graph carries the three forward
relations plus `maps_to`. Consumers training models must use the PyG format,
where `maps_to` is excluded and reverse edges are present.

## Contract 3: Graph Object -> PSI Pipeline

Owner: M5  
Producer/consumer: `privacy/psi.py`, `federated/flower_client.py`  
Graph input producer: M1 `graph_builder.py`

### Node ID Convention — **corrected to shipped M5**

PSI hashes **real IP identities**, not positional indices. Positional IDs (`ip:0`,
`flow_session:142`, …) were found to produce **spurious ~100% overlap** across orgs (every
org has an `ip:0`), so they are **not** used. Only real IP strings participate; the
positional-only node types (`flow_session`, `service`, `mitre_technique`) are **excluded**.
See `privacy/interface.md` and RESULTS §5.1.

```python
# shipped: real IP identifiers exported via graph/export_ip_index.py
node_ids: list[str] = [f"ip:{real_ip}" for real_ip in org_ip_index]
```

Examples:

```text
ip:192.168.1.10
ip:10.0.0.42
```

### Adjacency List

Built from `graph.edge_index_dict`:

```python
adjacency: dict[str, list[str]] = {}
for (src_type, rel, dst_type), edge_index in graph.edge_index_dict.items():
    for src_idx, dst_idx in edge_index.T.tolist():
        src_key = f"{src_type}:{src_idx}"
        dst_key = f"{dst_type}:{dst_idx}"
        adjacency.setdefault(src_key, []).append(dst_key)
```

### PSI Function Outputs

```python
hash_nodes(...) -> bytearray
compute_intersection(...) -> set[str]
extend_subgraph(...) -> set[str]
```

Default PSI parameters:

```python
BLOOM_PARAMS = BloomParams(m=1 << 17, k=5)
ROUND_SALT = b"fedshield-psi-v1"
```

`ROUND_SALT` must be identical across org clients for each PSI exchange.

### Augmented Graph Handoff

After PSI expansion, `flower_client.py` passes an augmented graph to local
training:

```python
augmented_graph: HeteroData
```

The augmented graph must preserve the Contract 2 PyG schema. Node tensors may be
expanded, but not replaced with incompatible shapes.

## Contract 4: Model Forward, Prediction, and Serialization

Owner: M2  
Producer: `model/model.py`  
Consumers: M4/M5 clients, M1/M4 eval scripts, M2 xAI

### Forward Pass

```python
logits = model.forward(data)
```

Input:

```python
data: HeteroData
```

Output:

```python
logits: Tensor[N_flow, 2]   # raw class scores: benign, malicious
```

### Prediction Helper

`model.predict(data)` must return:

```python
{
    "logits": Tensor[N_flow, 2],   # raw scores, not softmax
    "probs":  Tensor[N_flow, 2],   # softmax probabilities
    "preds":  Tensor[N_flow],      # 0=benign, 1=malicious
    "conf":   Tensor[N_flow],      # max probability per flow
}
```

### Embeddings for xAI

After every `model.forward(data)` call:

```python
model._last_embeddings: dict[str, torch.Tensor]
```

Each value is a final node embedding tensor. Expected hidden dimension is 32
unless M2 updates model architecture and this contract together.

### Flower Weight Serialization

```python
params = [val.cpu().numpy() for val in model.state_dict().values()]
state_dict = dict(zip(model.state_dict().keys(), [torch.tensor(p) for p in params]))
model.load_state_dict(state_dict, strict=True)
```

## Contract 5: Local Training and Evaluation Helpers

Owner: M2  
Producer: `model/local_train.py`  
Consumers: M4/M5 clients, M1/M4 eval scripts

### train_one_round()

Called by `org_client.py` or `flower_client.py` inside `fit()` every federated
round.

```python
def train_one_round(
    model: FedShieldRGAT,
    data: HeteroData,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    mu: float,
) -> dict:
    ...
```

Return dict:

```python
{
    "loss": float,
    "f1": float,
    "num_examples": int,
}
```

`num_examples` must be `len(data["flow_session"].y)` and is used by Flower for
weighted aggregation.

### FedProx Term

`train_one_round()` owns the FedProx proximal regularization:

```python
global_params = [p.detach().clone() for p in model.parameters()]

proximal_term = (mu / 2) * sum(
    torch.norm(p - p_global) ** 2
    for p, p_global in zip(model.parameters(), global_params)
)
total_loss = focal_loss + proximal_term
```

### evaluate_one_org()

```python
def evaluate_one_org(
    model: FedShieldRGAT,
    data: HeteroData,
) -> dict:
    ...
```

Return dict:

```python
{
    "f1": float,
    "precision": float,
    "recall": float,
    "auc_roc": float,
    "loss": float,
    "num_examples": int,
}
```

## Contract 6: Flower Client <-> Flower Server

Owners: M4 and M5  
Producer/consumer: `federated/client/org_client.py`, `federated/flower_client.py`,
`federated/server/server.py`

### Client -> Server: FitRes

After local training:

```python
FitRes(
    parameters=ndarrays_to_parameters(params),
    num_examples=len(org_data["flow_session"].y),
    metrics={
        "f1": float,
        "loss": float,
    },
)
```

### Client -> Server: EvaluateRes

After local evaluation:

```python
EvaluateRes(
    loss=float,
    num_examples=int,
    metrics={
        "f1": float,
        "auc": float,
    },
)
```

### Server -> Client: Global Parameters

After FedProx aggregation:

```python
parameters: flwr.common.Parameters
```

Clients must call `set_parameters()` before the next local round.

### Server Round Config

At minimum:

```python
{
    "proximal_mu": float,
}
```

Recommended complete config:

```python
{
    "proximal_mu": float,
    "round": int,
    "local_epochs": int,
}
```

## Contract 7: Server Aggregation -> Audit Layer

Owner: M3  
Producer: `federated/server/server.py`  
Consumer: `audit/contract_wrapper.py`, `audit/signed_log.py`

After successful FedProx aggregation, the server must expose or call an audit
hook with:

```python
audit.commit_round(
    round_id=server_round,
    aggregated_model=aggregated_model,
)
```

Required fields:

| Field              | Type                               | Description                      |
| ------------------ | ---------------------------------- | -------------------------------- |
| `round_id`         | `int`                              | Current federated round number   |
| `aggregated_model` | Flower parameters or model weights | Global model after aggregation   |
| `timestamp`        | `int`, optional                    | May be generated by audit module |

Server responsibilities:

```text
Provide round_id and aggregated_model after successful aggregation.
Do not include blockchain-specific logic in the server.
Do not pass raw client data, raw gradients, or private telemetry to audit code.
```

Audit module responsibilities:

```text
Serialize aggregated model or parameters.
Generate hash commitment.
Commit to smart contract or signed log backend.
Expose verification helpers for clients/evaluation.
```

## Contract 8: Audit Records

Owner: M3  
Consumers: M4 server/client, M3 evaluation

Canonical audit record:

```json
{
  "round_id": 1,
  "model_hash": "hex_sha256",
  "commitment": "hex_sha256",
  "timestamp": 1790000000,
  "backend": "blockchain",
  "tx_hash": "optional_blockchain_tx_hash"
}
```

Signed-log backend may omit `tx_hash` and include:

```json
{
  "prev_record_hash": "hex_sha256",
  "record_hmac": "hex_hmac_sha256"
}
```

Clients must verify the audit record before installing a global model when C4 is
enabled.

## Contract 9: xAI Explanations

Owner: M2  
Producer: `model/xai_explain.py`  
Consumers: M1 validation, M2 figures, paper

High-confidence malicious nodes are selected with:

```python
out = model.predict(data)
xai_mask = (out["preds"] == 1) & (out["conf"] > 0.85)
xai_indices = xai_mask.nonzero(as_tuple=True)[0]
```

Per-node explanation output:

```python
{
    "node_id": int,
    "org": str,                  # "A" | "B" | "C"
    "confidence": float,          # > 0.85
    "pred_label": int,            # 1
    "top3_features": list[str],
    "top3_edges": list[str],
}
```

`top3_features` must use names from the selected dataset's flow feature list.
For v2 datasets this list has 38 entries; for v3 datasets it has 46.

## Contract 10: Evaluation Result Files

Owners: M1, M2, M3, M4, M5  
Consumers: paper figures/tables and cross-module comparisons

### baseline_results.json

Written by M1 (`eval/m1_cyber/baseline_eval.py`) — the local-only, no-federation
lower bound. Per-org keys are `"A"`, `"B"`, `"C"`:

```json
{
  "experiment": "non_federated_local_baseline",
  "role": "lower_bound",
  "dataset": "NF-ToN-IoT-v3",
  "partition_mode": "attack_family",
  "dirichlet_alpha": null,
  "model": "HeteroGATv2 (to_hetero, 2 layers)",
  "edge_types_used": [["ip", "communicates_with", "ip"], ["ip", "generates", "flow_session"], ["flow_session", "uses", "service"], ["ip", "rev_communicates_with", "ip"], ["flow_session", "rev_generates", "ip"], ["service", "rev_uses", "flow_session"]],
  "hyperparams": {
    "epochs": 80, "patience": 12, "hidden": 64, "heads": 4, "dropout": 0.5,
    "lr": 0.005, "weight_decay": 0.0005,
    "loss": "per-org class-weighted cross-entropy", "seed": 42, "device": "cpu"
  },
  "orgs": {
    "A": {
      "f1": 0.0, "precision": 0.0, "recall": 0.0, "auc_roc": 0.0, "accuracy": 0.0,
      "train_n": 0, "val_n": 0, "test_n": 0, "best_epoch": 0,
      "train_benign": 0, "train_attack": 0, "seconds": 0.0
    },
    "B": {},
    "C": {}
  },
  "macro_avg": { "f1": 0.0, "precision": 0.0, "recall": 0.0, "auc_roc": 0.0, "accuracy": 0.0 }
}
```

### federated_results.json

Written by M1 (`eval/m1_cyber/federated_eval.py`) — an in-process FedAvg
simulation (size-weighted weight averaging over the 3 org graphs; no raw-data
pooling, no Flower). This is the M1-scoped placeholder; M3/M4 replace it with the
Flower + FedProx + SecAgg stack. `uplift = federated - local-only`.

```json
{
  "experiment": "fedavg_simulation",
  "role": "federated_midpoint",
  "note": "In-process FedAvg; M1-scoped placeholder. Local-only = lower bound; uplift = federated - local-only.",
  "dataset": "NF-ToN-IoT-v3",
  "partition_mode": "attack_family",
  "dirichlet_alpha": null,
  "model": "HeteroGATv2 (to_hetero, 2 layers), FedAvg over 3 orgs",
  "hyperparams": {
    "rounds": 30, "local_epochs": 3, "local_model_epochs": 80, "patience": 12,
    "hidden": 64, "heads": 4, "dropout": 0.5, "lr": 0.005, "weight_decay": 0.0005,
    "loss": "per-org class-weighted cross-entropy",
    "fedavg_weighting": "by local train_n", "global_selection": "best pooled-val F1",
    "seed": 42, "device": "cpu"
  },
  "federated": {
    "per_org_test": { "A": { "f1": 0.0, "precision": 0.0, "recall": 0.0, "auc_roc": 0.0, "accuracy": 0.0, "test_n": 0 }, "B": {}, "C": {} },
    "pooled_test": { "f1": 0.0, "precision": 0.0, "recall": 0.0, "auc_roc": 0.0, "accuracy": 0.0, "test_n": 0 },
    "best_round": 0, "best_pooled_val_f1": 0.0, "seconds": 0.0
  },
  "local_only": {
    "per_org_test": { "A": {}, "B": {}, "C": {} },
    "pooled_test_per_model": { "A": {}, "B": {}, "C": {} },
    "pooled_test_mean": {},
    "pooled_test_best": { "f1": 0.0, "org": "A" }
  },
  "cross_org_matrix": {
    "note": "matrix[i][j] = local model i evaluated on org j's test set; diagonal = self-test",
    "matrix": { "A": { "A": {}, "B": {}, "C": {} }, "B": {}, "C": {} }
  },
  "uplift": {
    "note": "uplift = federated - local-only (positive => federation helps)",
    "per_org": { "A": {}, "B": {}, "C": {} },
    "macro_f1_fed": 0.0, "macro_f1_local": 0.0, "macro_f1_uplift": 0.0,
    "pooled_f1_fed": 0.0, "pooled_f1_local_mean": 0.0, "pooled_f1_uplift": 0.0
  },
  "baseline_crosscheck": {
    "A": { "local_diag_f1": 0.0, "baseline_f1": 0.0, "abs_diff": 0.0 },
    "B": {},
    "C": {}
  }
}
```

### attack_breakdown_results.json

Written by M1 (`eval/m1_cyber/attack_breakdown_eval.py`) — the multi-class (10-way)
attack-type typing breakdown, including the federation uplift per attack type and
the class-weighted-CE vs. class-balanced-focal (γ=2) comparison. Top-level keys:
`experiment`, `dataset`, `partition_mode`, `model`, `num_classes`, `class_index`
(code→label), `hyperparams`, `federated` (`ce`/`focal`, each with `per_class` +
`macro_f1`), `local` (`per_org` + `best_local_per_class`), `federation_uplift`,
and `focal_validation`. The companion `attack_breakdown_table.md` renders the
per-attack-category F1 table.

### psi_results.json

Written by M5:

```json
{
  "dataset": "NF-ToN-IoT-v3",
  "intersection_sizes": {
    "org_a_b": 0,
    "org_a_c": 0,
    "org_b_c": 0
  },
  "f1_with_psi": 0.0,
  "f1_without_psi": 0.0,
  "psi_uplift": 0.0
}
```

### audit_results.json

Written by M3:

```json
{
  "backend": "blockchain",
  "rounds": [
    {
      "round_id": 1,
      "commit_latency_ms": 0.0,
      "verify_latency_ms": 0.0,
      "verified": true
    }
  ],
  "mean_commit_latency_ms": 0.0,
  "mean_verify_latency_ms": 0.0
}
```

## Feature Dimension Quick Reference

| Node              | Feature dim | Notes                                       |
| ----------------- | ----------: | ------------------------------------------- |
| `ip`              |           2 | `in_degree`, `out_degree`                   |
| `flow_session`    |    38 or 46 | 38 for NetFlow v2, 46 for NetFlow v3        |
| `service`         |           3 | `L4_DST_PORT`, `PROTOCOL`, `mode(L7_PROTO)` |
| `mitre_technique` |           1 | technique/category index                    |

Do not hardcode `flow_session` feature dimension. Always read:

```python
flow_dim = data["flow_session"].x.shape[1]
```

## Breaking Change Rules

Any change to the following must be announced to all affected members before
merge:

| Interface                                 | Notify         |
| ----------------------------------------- | -------------- |
| Graph node/edge schema                    | M1, M2, M4, M5 |
| Flow feature dimension/order              | M1, M2, M4, M5 |
| `train_one_round()` return keys           | M2, M4, M5     |
| Flower `FitRes`/`EvaluateRes` metric keys | M2, M4         |
| PSI node ID format                        | M1, M5         |
| Audit commit/verify schema                | M3, M4         |
| Evaluation JSON schema                    | All members    |
