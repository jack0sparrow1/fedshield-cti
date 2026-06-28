# FedShield-CTI — R-GAT Model Architecture
**Member:** M2 (AI/ML)  
**Date:** Jun 14, 2026 (Day 1)  
**File:** `model/model.py`

---

> **Updated (Day 8 integration) — this Day-1 design doc is partly superseded.** Current
> implementation (`model/model.py`): **GATv2Conv** backbone; edge types are read from the
> graph at runtime (3 relations + 3 `rev_*`, with `maps_to` excluded as a label leak);
> **v3 feature dims** are read dynamically (flow_session = 46, and `label` is NOT a
> feature); the default loss is **per-org class-weighted cross-entropy** (focal α is
> retained but no longer the default). The **backbone ablation (Table 2) was corrected**
> to best-epoch-on-validation early stopping with **mean ± std** reporting. After the
> 2026-06-25 val/test shuffle-split fix the fair mean on v3 is **GCN (0.884) > R-GAT (0.829)
> > SAGE (0.813)** (SAGE leads on v2; dataset-dependent). R-GAT is retained as the
> **production** backbone because its attention is the xAI mechanism — see
> `eval/m2_aiml/VERIFICATION.md`. The
> hyperparameter/schema tables below reflect the original Day-1 design.

---

## Architecture Overview
---

## Hyperparameters

| Parameter | Value | Reason |
|---|---|---|
| Hidden dim (Layer 1) | 64 per head | Standard for GAT on medium graphs |
| Heads (Layer 1) | 4 | Multi-head reduces variance, concat → 256 |
| Hidden dim (Layer 2) | 32 | Aggregation layer, fewer dims sufficient |
| Heads (Layer 2) | 1 | Single aggregation head |
| Dropout | 0.3 | Prevents overfitting on small org subgraphs |
| Activation | ELU | Smoother than ReLU for attention outputs |
| Optimizer | Adam, lr=0.001, weight_decay=5e-4 | Standard for PyG models |
| Focal γ | 2.0 | Lin et al. 2017 recommended default |
| Focal α | 0.25 | Positive class weight for malicious nodes |

---

## Node Schema (Updated Jun 14)

| Node Type | Feature Dim | Features |
|---|---|---|
| `ip` | 6 | packet_rate, byte_rate, port_entropy, protocol_id, flow_count, alert_history |
| `flow_session` | 6 | duration_ms, byte_count, packet_count, flag_bits, protocol_id, label |
| `service` | 4 | port_number, protocol_type, known_malicious_flag, traffic_volume |
| `mitre_technique` | 4 | technique_id_encoded, tactic_id, detection_difficulty, prevalence_score |

---

## Edge Schema (Updated Jun 14)

| Edge | Src → Dst | Meaning |
|---|---|---|
| `communicates_with` | ip → ip | Network flow observed between two IPs |
| `generates` | ip → flow_session | IP generated this flow session |
| `uses` | flow_session → service | Flow session used this port/service |
| `maps_to` | flow_session → mitre_technique | Flow maps to MITRE ATT&CK technique |
| `triggers` | ip → mitre_technique | IP directly triggers a technique |

---

## Datasets

| Role | Dataset |
|---|---|
| Primary | NF-ToN-IoT-v3 |
| Secondary | NF-CSE-CIC-IDS2018-v3 |
| Validation | PDNS-Net |

---

## Design Decisions

**GATv2Conv over GATv1Conv**  
GATv2 (Brody et al., 2022) uses dynamic attention — attention scores are
query-dependent, unlike GAT v1 where neighbour rankings are static.
Critical for CTI graphs where threat context changes per query node.

**HeteroConv with per-edge GATv2Conv**  
One GATv2Conv per edge type gives each relation type its own weight
matrices (W_r, a_r). A `communicates_with` edge carries different threat
semantics than a `maps_to` edge — shared weights would lose this signal.

**Residual Connection**  
Layer 1 output (256 dims) is projected to 32 and added to Layer 2 output.
Prevents oversmoothing — without residual, 2-layer GNNs tend to push all
node embeddings toward the same value.

**Focal Loss over CrossEntropy**  
NF-ToN-IoT-v3 class distribution ~64% attack / 36% benign. Focal loss
down-weights easy examples via (1 - p_t)^γ, forcing the model to focus
on hard misclassified rare attack types (scanning, fuzzing).

**Classification on IP nodes only**  
flow_session, service, mitre_technique act as context nodes — they enrich
IP embeddings via message passing but are not classified directly.
The IDS task is: is this IP address malicious?

---

## Interface Contract (for M1 and M4)

### Input expected from M1 (graph_builder.py)
```python
data['ip'].x               # Tensor (N_ip, 6)
data['flow_session'].x     # Tensor (N_fs, 6)
data['service'].x          # Tensor (N_svc, 4)
data['mitre_technique'].x  # Tensor (N_mit, 4)
data['ip'].y               # Tensor (N_ip,)  labels {0,1}

data['ip', 'communicates_with', 'ip'].edge_index
data['ip', 'generates', 'flow_session'].edge_index
data['flow_session', 'uses', 'service'].edge_index
data['flow_session', 'maps_to', 'mitre_technique'].edge_index
data['ip', 'triggers', 'mitre_technique'].edge_index
```

### Output provided to M4 (server.py / org_client.py)
```python
# forward() returns:
{'ip': Tensor(N_ip, 2)}   # raw logits

# loss() returns:
Tensor(scalar)             # focal loss value
```

---

## References

1. Veličković et al. (2018) — Graph Attention Networks https://arxiv.org/abs/1710.10903  
2. Brody et al. (2022) — GATv2 https://arxiv.org/abs/2105.14491  
3. Hu et al. (2020) — HGT https://arxiv.org/abs/2003.01332  
4. Lin et al. (2017) — Focal Loss https://arxiv.org/abs/1708.02002  
5. Li et al. (2020) — FedProx https://arxiv.org/abs/1812.06127  
6. Sarhan et al. (2022) — NF datasets https://arxiv.org/abs/2111.13169