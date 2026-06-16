# FedShield-CTI — Interface Contracts

Defines the exact inputs and outputs at every handoff point between components.
All members must respect these contracts so parallel development integrates cleanly.

---

## Contract 1: graph_builder.py → model.py

**Output type:** `torch_geometric.data.HeteroData`

```
HeteroData {
  ip: {
    x: Tensor[N_ip, 2]           # [in_degree, out_degree] — computed at build time
                                  # N_ip = unique IPs in this org partition
  }
  flow_session: {
    x: Tensor[N_flow, 46]        # 46 NetFlow feature columns (see graph_schema.FLOW_FEATURE_COLS)
                                  # float32, log1p-scaled
    y: Tensor[N_flow]            # int64, binary label (0=benign, 1=attack)
  }
  service: {
    x: Tensor[N_svc, 3]          # [L4_DST_PORT, PROTOCOL, L7_PROTO] as float32
  }
  mitre_technique: {
    x: Tensor[N_mitre, 1]        # technique index int64 (see graph_schema.MITRE_TECHNIQUE_INDEX)
                                  # N_mitre ≤ 9 (one per non-benign attack type)
  }

  (ip, communicates_with, ip): {
    edge_index: Tensor[2, E1]    # [src_ip_idx, dst_ip_idx]
  }
  (ip, generates, flow_session): {
    edge_index: Tensor[2, E2]    # [src_ip_idx, flow_idx]  — one edge per flow
  }
  (flow_session, uses, service): {
    edge_index: Tensor[2, E3]    # [flow_idx, svc_idx]     — one edge per flow
  }
  (flow_session, maps_to, mitre_technique): {
    edge_index: Tensor[2, E4]    # [flow_idx, mitre_idx]   — benign flows excluded
  }
}
```

**Notes:**
- Saved as `data/partitions/org_{a,b,c}.pt` via `torch.save(hetero_data, path)`
- Load with `torch.load(path, weights_only=False)` — HeteroData requires full unpickling; only load files from trusted local sources
- Node indices are local to the org (reset from 0 per partition)
- Benign flows have no `maps_to` edge (no MITRE technique assigned)

---

## Contract 2: model.py → org_client.py / local_train.py

**Forward pass input:** `HeteroData` (as above)

**Forward pass output:**
```python
logits: Tensor[N_flow, 2]   # raw class scores (benign, malicious) — NOT softmax
                             # apply F.softmax(logits, dim=1) for probabilities
```

**Weight serialisation (for Flower):**
```python
# Serialise (in org_client.py)
params = [val.cpu().numpy() for val in model.state_dict().values()]
# → passed to flwr.common.ndarrays_to_parameters(params)

# Deserialise (in org_client.py after receiving global weights)
state_dict = dict(zip(model.state_dict().keys(), [torch.tensor(p) for p in params]))
model.load_state_dict(state_dict, strict=True)
```

**Training contract (local_train.py → org_client.py):**
```python
def train_one_round(model, data, optimizer, epochs, mu) -> dict:
    """Returns {"loss": float, "f1": float, "num_examples": int}"""
```

---

## Contract 3: org_client.py → server.py (Flower)

**`FitRes` (client → server after local training):**
```python
FitRes(
    parameters=ndarrays_to_parameters(params),   # serialised model weights
    num_examples=len(org_data["flow_session"].y),
    metrics={
        "f1":   float,   # F1 score on local training set (malicious class)
        "loss": float,   # focal loss value after final local epoch
    }
)
```

**`EvaluateRes` (client → server after local evaluation):**
```python
EvaluateRes(
    loss=float,          # focal loss on local val set
    num_examples=int,
    metrics={
        "f1":  float,    # F1 score on local val set
        "auc": float,    # AUC-ROC on local val set
    }
)
```

**Server aggregation output (server.py → org_client.py):**
```python
# Flower sends updated parameters after FedProx aggregation
# org_client.py calls set_parameters() to load them before the next round
parameters: Parameters   # same format as FitRes.parameters above
```

---

## Feature dimension quick-reference

| Node | Feature dim | Notes |
|------|-------------|-------|
| `ip` | 2 | in_degree, out_degree |
| `flow_session` | 46 | see `graph_schema.FLOW_FEATURE_COLS` |
| `service` | 3 | L4_DST_PORT, PROTOCOL, L7_PROTO |
| `mitre_technique` | 1 | integer technique index (embedded by model) |

> If `FLOW_FEATURE_COLS` length ever changes, update this table and notify M2.
