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

## Node Schema — **corrected to shipped build** (authoritative: `interface_contracts.md`, `graph/NF-ToN-IoT-v3_graph_handoff.md`)

The Day-1 dims below were replaced. In the shipped graph, `label` is **not** a node feature.

| Node Type | Feature Dim (shipped) | Notes |
|---|---|---|
| `ip` | 2 | log1p degree + z-scored aggregates (host-level) |
| `flow_session` | **46 (v3) / 38 (v2)** | NetFlow features, log1p + train-mask z-scored; **classification target** |
| `service` | 3 | `[port, protocol, L7_PROTO]`, z-scored |
| `mitre_technique` | aux | edge-less at model time; dropped before `to_hetero` |

---

## Edge Schema — **corrected to shipped build**

The model message-passes over **3 relations + their 3 `rev_*` reverses**. `maps_to` is
**excluded as a label leak**; the Day-1 `triggers` edge was never built.

| Edge | Src → Dst | In model? |
|---|---|---|
| `communicates_with` (+ `rev_`) | ip ↔ ip | yes |
| `generates` (+ `rev_`) | ip ↔ flow_session | yes |
| `uses` (+ `rev_`) | flow_session ↔ service | yes |
| `maps_to` | flow_session → mitre_technique | **excluded (label leak)** |
| ~~`triggers`~~ | ~~ip → mitre_technique~~ | not built |

---

## Datasets — **corrected to shipped build**

| Role | Dataset |
|---|---|
| Primary | NF-ToN-IoT-v3 (46 flow features) |
| Comparison / robustness | NF-ToN-IoT-v2 (38 features) |

*(The Day-1 "NF-CSE-CIC-IDS2018-v3 / PDNS-Net" plan was not used; v2 is the robustness dataset.)*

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

**Loss — class-weighted CrossEntropy (focal tested & rejected)**  
The Day-1 plan proposed focal loss, but it was empirically tested (D7) and **rejected**
— class-balanced focal collapses the mid-frequency scanning class and did not beat
per-org class-weighted CE. The shipped default is **per-org class-weighted cross-entropy**;
focal α/γ are retained in code but not the default.

**Classification on `flow_session` nodes**  
The IDS task classifies **flow sessions** (is this flow malicious?). `ip`, `service`, and
`mitre_technique` are context nodes that enrich flow embeddings via message passing but are
not classified. `y` and the train/val/test masks live on `flow_session`.
*(The Day-1 "classify IP nodes" framing is superseded.)*

---

## Interface Contract (for M1 and M4)

### Input expected from M1 (graph_builder.py) — **shipped**
```python
data['ip'].x               # Tensor (N_ip, 2)
data['flow_session'].x     # Tensor (N_fs, 46)   # 38 on v2
data['service'].x          # Tensor (N_svc, 3)
data['flow_session'].y     # Tensor (N_fs,)  labels {0,1}  # target lives here
data['flow_session'].{train,val,test}_mask

data['ip', 'communicates_with', 'ip'].edge_index
data['ip', 'generates', 'flow_session'].edge_index
data['flow_session', 'uses', 'service'].edge_index
# + rev_* reverses of the above; maps_to is EXCLUDED (label leak)
```

### Output provided to M4 (server.py / org_client.py) — **shipped**
```python
# forward() returns:
Tensor(N_fs, 2)            # raw logits over flow_session nodes

# loss:
# per-org class-weighted cross-entropy (scalar)
```

---

## References

1. Veličković et al. (2018) — Graph Attention Networks https://arxiv.org/abs/1710.10903  
2. Brody et al. (2022) — GATv2 https://arxiv.org/abs/2105.14491  
3. Hu et al. (2020) — HGT https://arxiv.org/abs/2003.01332  
4. Lin et al. (2017) — Focal Loss https://arxiv.org/abs/1708.02002  
5. Li et al. (2020) — FedProx https://arxiv.org/abs/1812.06127  
6. Sarhan et al. (2022) — NF datasets https://arxiv.org/abs/2111.13169