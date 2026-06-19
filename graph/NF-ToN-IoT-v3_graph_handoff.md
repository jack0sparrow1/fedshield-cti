# NF-ToN-IoT-v3 Graph Handoff (primary dataset)

Generated 2026-06-19 for the FedShield-CTI graph pipeline.

`NF-ToN-IoT-v3` is the **primary** dataset for publication results.
`NF-ToN-IoT-v2` is kept as a robustness/confirmation run and shares the same code
path (`graph_schema.py` / `org_partition.py` / `graph_builder.py`); select it with
`--dataset NF-ToN-IoT-v2`.

## What changed vs the earlier v2 pipeline (read this first)

| Change | Why |
| --- | --- |
| **`maps_to` removed from the model graph** | Every attack flow had exactly one edge to its MITRE node and benign flows had none, so message passing read the label straight off the topology. Attack type is now a `flow_session.attack_type` target tensor instead; MITRE nodes are kept feature-only (no edges) for schema completeness. |
| **Train/val/test split added** | The graphs now carry `flow_session.{train,val,test}_mask`. v3 uses a **per-class temporal** split (within each Attack class, earlier flows → train, later → test, via `FLOW_START_MILLISECONDS`); v2 uses a stratified-random split. 70/10/20. A *global* temporal cutoff was rejected: this testbed runs attacks in discrete time windows, so it left some orgs' test sets 100% benign. |
| **Reverse edges added** | Only `generates` pointed into flow nodes before, so flows could not aggregate from shared services. The graph now emits `rev_communicates_with`, `rev_generates`, `rev_uses`. |
| **Rare service ports bucketed** | Scanning produced ~47k service nodes on one org vs ~5k on another. Rare ports now collapse into one `("other"=-1, protocol)` node, so service counts are comparable (v3: 509–935 per org). |
| **Per-org class weights provided** | The old global focal `α=0.25` down-weighted the majority class. Use the per-org `binary_class_weights` in `partition_stats-NF-ToN-IoT-v3.json` instead. |

## Sampling and partition

| Field | Value |
| --- | --- |
| Source CSV | `data/NF-ToN-IoT-v3/NF-ToN-IoT-v3.csv` (27,520,260 rows) |
| Sampling | stratified by `Attack`, streamed in 1M-row chunks |
| Sample fraction | `0.03` → 825,608 rows |
| Random seed | `42` |
| Partition mode | `attack_family` (headline) — see Dirichlet ablation below |
| Split | temporal 70/10/20 per org |

Rare classes are preserved (`mitm`=180, `ransomware`=119 in the sample). These are
thin for multi-class attack typing; oversample the tail (raise `--frac` or add
per-class sampling) if attack-typing is a headline task.

## Partition CSVs

`data/partitions/NF-ToN-IoT-v3/org_{a,b,c}.csv` — each row has all NetFlow columns
plus a `split` column (`train`/`val`/`test`).

| Org | Rows | Benign | Attack | Attack classes | uniq src/dst IP |
| --- | ---: | ---: | ---: | --- | --- |
| A | 275,203 | 228,330 (83.0%) | 46,873 | scanning, dos | 322 / 1001 |
| B | 275,203 | 144,684 (52.6%) | 130,519 | ddos, Backdoor, mitm | 218 / 788 |
| C | 275,202 | 130,753 (47.5%) | 144,449 | xss, password, injection, ransomware | 208 / 777 |

## Saved PyG graphs

`data/graphs/NF-ToN-IoT-v3/org_{a,b,c}.pt` (~70 MB each), built with
`torch 2.6.0+cpu` / `torch_geometric 2.8.0`.

```python
import torch
data = torch.load("data/graphs/NF-ToN-IoT-v3/org_a.pt", weights_only=False)
# weights_only=False is required (HeteroData holds non-tensor attrs).
# These are trusted local files; do not load .pt from untrusted sources this way.
```

### Node tensors

| Node type | Feature shape | Meaning |
| --- | --- | --- |
| `ip` | `(N_ip, 2)` | `[in_degree, out_degree]` |
| `flow_session` | `(N_flow, 46)` | NetFlow v3 features: log1p then per-feature z-score using **train-mask** stats (no leakage) |
| `service` | `(N_svc, 3)` | `[port, protocol, mode(L7_PROTO)]`; port `-1` = "other" bucket |
| `mitre_technique` | `(N_mitre, 1)` | technique index; **feature-only, no edges** |

`flow_session` also carries:
- `.y` — binary label `(N_flow,)` (0 benign / 1 attack)
- `.attack_type` — multi-class code `(N_flow,)` (stable global index; see `ATTACK_TYPE_INDEX`)
- `.train_mask` / `.val_mask` / `.test_mask` — disjoint boolean masks

### Edge types (model inputs)

```
('ip','communicates_with','ip')        ('ip','rev_communicates_with','ip')
('ip','generates','flow_session')      ('flow_session','rev_generates','ip')
('flow_session','uses','service')      ('service','rev_uses','flow_session')
```
There is **no** `('flow_session','maps_to','mitre_technique')` edge — confirmed by
the builder's leakage check.

### Per-org counts

| Org | IP | flow | service | MITRE | comm_with | generates | uses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 1,228 | 275,203 | 935 | 2 | 2,002 | 275,203 | 275,203 |
| B | 945 | 275,203 | 664 | 3 | 1,654 | 275,203 | 275,203 |
| C | 928 | 275,202 | 509 | 4 | 1,650 | 275,202 | 275,202 |

(Reverse edges mirror their forward counts.)

## Non-IID (from `partition_stats-NF-ToN-IoT-v3.json`)

| Pair | Attack-class JSD | Binary-label JSD |
| --- | ---: | ---: |
| A vs B | 0.5891 | 0.2803 |
| A vs C | 0.6187 | 0.3218 |
| B vs C | 0.7075 | 0.0430 |

Report the **attack-class JSD** for family-level non-IID and the **binary-label JSD**
for benign-vs-attack non-IID. The binary skew here is real but uneven (B vs C is
nearly IID at the binary level), which is exactly why we also ship the Dirichlet
ablation below.

## Recommended loss for M2/M3

Per-org `binary_class_weights` are in the stats JSON (e.g. Org A `{0: 0.60, 1: 2.94}`).
- **Binary detection**: per-client weighted cross-entropy using those weights
  (compute locally; do not hardcode a global α).
- **Multi-class attack typing**: class-balanced focal loss (γ=2) with per-client
  class frequencies over `attack_type`.
Each client computes its own weights from local data — nothing leaves the org.

## Convention for inductive evaluation

Train on `train_mask`, early-stop on `val_mask`, report on `test_mask`. For a strict
inductive protocol, subgraph to `train_mask` flow nodes during `fit()` so test flows
are absent from message passing; evaluate on the full graph restricted to `test_mask`.

## Dirichlet ablation (controlled non-IID)

```bash
python graph/org_partition.py --dataset NF-ToN-IoT-v3 --partition dirichlet --dirichlet-alpha 0.3
python graph/graph_builder.py  --dataset NF-ToN-IoT-v3 --partition dirichlet --dirichlet-alpha 0.3 --format pyg --save
```
Outputs go to `data/partitions/NF-ToN-IoT-v3-dirichlet-a0.3/` and
`data/graphs/NF-ToN-IoT-v3-dirichlet-a0.3/`. Sweep `alpha` (e.g. 0.1/0.3/0.5/1.0)
to plot the FedProx-vs-FedAvg gap against non-IID severity.

## Reproduction

```bash
python graph/org_partition.py --dataset NF-ToN-IoT-v3 --partition attack_family
python graph/graph_builder.py  --dataset NF-ToN-IoT-v3 --format pyg --save
# v2 robustness:
python graph/org_partition.py --dataset NF-ToN-IoT-v2 --partition attack_family
python graph/graph_builder.py  --dataset NF-ToN-IoT-v2 --format pyg --save
```

## Notes for future work

- Regenerate the `.pt` files whenever the source CSV, sampling, partition logic,
  feature list, or schema changes.
- MITRE nodes are intentionally edge-less. If a multi-task technique-prediction head
  is added, treat `attack_type` (or a `maps_to` adjacency built from **train** flows
  only) as the target — never as an encoder input.
- IP topology is sparse (208–322 unique source IPs/org); most structural signal is in
  the flow↔service layer. Include a GNN-vs-MLP-on-flows ablation to show the graph helps.
