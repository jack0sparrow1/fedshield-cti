# FedShield-CTI Interface Contracts

This file defines handoff points between graph construction, model code, and
federated clients. Dataset-specific constants live in `graph_schema.py`.

## Contract 1: org_partition.py -> graph_builder.py

**Input:** one supported raw CSV:

| Dataset | Raw CSV |
| --- | --- |
| `NF-ToN-IoT-v2` | `data/NF-ToN-IoT-v2/NF-ToN-IoT-v2.csv` |
| `NF-ToN-IoT-v3` | `data/NF-ToN-IoT-v3/NF-ToN-IoT-v3.csv` |
| `NF-CICIDS2018-v2` | `data/NF-CICIDS2018-v2/NF-CSE-CIC-IDS2018-v2.csv` |
| `NF-CICIDS2018-v3` | `data/NF-CICIDS2018-v3/NF-CICIDS2018-v3.csv` |

**Output:** non-IID org CSV partitions:

```text
data/partitions/<dataset>/org_a.csv
data/partitions/<dataset>/org_b.csv
data/partitions/<dataset>/org_c.csv
graph/partition_stats-<dataset>.json
```

Attack rows are assigned by dataset-specific attack group. Benign rows are split
across orgs using `ORG_BENIGN_SPLIT`.

## Contract 2: graph_builder.py -> model.py

`graph_builder.py` supports two graph representations:

| Format | CLI | Dependency | Intended use |
| --- | --- | --- | --- |
| NetworkX | `--format networkx` | `networkx` | Current runnable graph inspection/export |
| PyG HeteroData | `--format pyg` | `torch`, `torch_geometric` | Model training handoff |

Saved graph paths, when `--save` is used:

```text
data/graphs/<dataset>/org_a.gpickle   # networkx
data/graphs/<dataset>/org_a.pt        # pyg
```

### PyG HeteroData Shape

```python
HeteroData {
  ip: {
    x: Tensor[N_ip, 2]              # [in_degree, out_degree]
  }
  flow_session: {
    x: Tensor[N_flow, F_flow]       # v2 F_flow=38, v3 F_flow=46
    y: Tensor[N_flow]               # int64, 0=benign, 1=attack
  }
  service: {
    x: Tensor[N_svc, 3]             # [L4_DST_PORT, PROTOCOL, mode(L7_PROTO)]
  }
  mitre_technique: {
    x: Tensor[N_technique, 1]       # technique/category index
    technique_id: list[str]
    technique_name: list[str]
  }

  (ip, communicates_with, ip): {
    edge_index: Tensor[2, E1]
  }
  (ip, generates, flow_session): {
    edge_index: Tensor[2, E2]
  }
  (flow_session, uses, service): {
    edge_index: Tensor[2, E3]
  }
  (flow_session, maps_to, mitre_technique): {
    edge_index: Tensor[2, E4]       # benign flows excluded
  }
}
```

### NetworkX MultiDiGraph Shape

Node keys are namespaced tuples:

| Node type | Key shape | Required attributes |
| --- | --- | --- |
| `ip` | `("ip", ip_addr)` | `node_type`, `in_degree`, `out_degree` |
| `flow_session` | `("flow", row_idx)` | `node_type`, `features`, `label`, `attack` |
| `service` | `("svc", (port, protocol))` | `node_type`, `port`, `protocol`, `l7_proto` |
| `mitre_technique` | `("mitre", technique_id)` | `node_type`, `technique_id`, `technique_name`, `index` |

Edges have `edge_type` set to one of:

```text
communicates_with | generates | uses | maps_to
```

## Contract 3: model.py -> org_client.py / local_train.py

The model handoff should use PyG `HeteroData`.

**Forward pass input:** `HeteroData` as above.

**Forward pass output:**

```python
logits: Tensor[N_flow, 2]   # raw class scores: benign, malicious
```

**Weight serialization for Flower:**

```python
params = [val.cpu().numpy() for val in model.state_dict().values()]
state_dict = dict(zip(model.state_dict().keys(), [torch.tensor(p) for p in params]))
model.load_state_dict(state_dict, strict=True)
```

**Training contract:**

```python
def train_one_round(model, data, optimizer, epochs, mu) -> dict:
    """Returns {'loss': float, 'f1': float, 'num_examples': int}."""
```

## Contract 4: org_client.py -> server.py (Flower)

**FitRes metrics:**

```python
{
    "f1": float,
    "loss": float,
}
```

**EvaluateRes metrics:**

```python
{
    "f1": float,
    "auc": float,
}
```

## Feature Dimension Quick Reference

| Node | Feature dim | Notes |
| --- | ---: | --- |
| `ip` | 2 | `in_degree`, `out_degree` |
| `flow_session` | 38 or 46 | 38 for NetFlow v2, 46 for NetFlow v3 |
| `service` | 3 | `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` mode |
| `mitre_technique` | 1 | technique/category index |
