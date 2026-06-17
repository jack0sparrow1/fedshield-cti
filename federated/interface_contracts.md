# Contract: org_client.py ↔ server.py (Flower Communication)

## Purpose

Defines how the local training results are packaged and sent to the server, and how the aggregated global model is returned to the client.

---

## Client → Server

### 1. Training Results (`FitRes`)

Sent after local `fit()` completes.

```python
FitRes(
    parameters=ndarrays_to_parameters(params),   # Serialised model weights
    num_examples=len(org_data["flow_session"].y),
    metrics={
        "f1": float,   # F1 score on local training set (malicious class)
        "loss": float  # Focal loss after final local epoch
    }
)
```

### 2. Evaluation Results (`EvaluateRes`)

Sent after local `evaluate()` completes.

```python
EvaluateRes(
    loss=float,        # Focal loss on local validation set
    num_examples=int,
    metrics={
        "f1": float,   # F1 score on local validation set
        "auc": float   # AUC-ROC on local validation set
    }
)
```

---

## Server → Client

### Aggregated Global Model

After FedProx aggregation, the server sends updated parameters back to all clients.

```python
parameters: Parameters   # Flower Parameters object (same format as FitRes.parameters)
```

Clients must call `set_parameters()` to load these weights before the next round.

---

## Responsibilities

| Module | Responsibilities |
|--------|------------------|
| **`org_client.py`** (Client) | Train locally, compute F1/loss, serialise weights, send to server. |
| **`server.py`** (Server) | Aggregate weights via FedProx, send updated global model back. |

---

## Feature Dimension Quick-Reference

Used during serialisation/deserialisation to ensure weight matrix shapes match.

| Node | Feature Dim | Notes |
|------|-------------|-------|
| `ip` | 2 | in_degree, out_degree |
| `flow_session` | 46 | see `graph_schema.FLOW_FEATURE_COLS` |
| `service` | 3 | L4_DST_PORT, PROTOCOL, L7_PROTO |
| `mitre_technique` | 1 | integer technique index (embedded by model) |

> **Important:** If `FLOW_FEATURE_COLS` length changes, update this table immediately and notify M2 (Model owner) to avoid dimension mismatch errors.