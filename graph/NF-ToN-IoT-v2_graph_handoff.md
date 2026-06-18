# NF-ToN-IoT-v2 Graph Handoff

Generated on 2026-06-18 for the current FedShield-CTI graph pipeline.

## Scope

The current primary dataset is `NF-ToN-IoT-v2`. The graph pipeline uses a 3% stratified sample by `Attack`, then splits the sampled rows into three organization partitions.

Sampling configuration:

| Field | Value |
| --- | --- |
| Dataset | `NF-ToN-IoT-v2` |
| Source CSV | `data/NF-ToN-IoT-v2/NF-ToN-IoT-v2.csv` |
| Sampling method | Stratified by `Attack` |
| Sample fraction | `0.03` |
| Random seed | `42` |
| Total sampled rows | `508,216` |

The stratified sample preserves the natural imbalance while keeping rare classes present:

| Rare class | Sampled rows | Org |
| --- | ---: | --- |
| `mitm` | `232` | B |
| `ransomware` | `103` | C |

## Partition CSVs

Partition files:

| Org | Role | CSV path |
| --- | --- | --- |
| A | IoT sensors | `data/partitions/NF-ToN-IoT-v2/org_a.csv` |
| B | Network devices | `data/partitions/NF-ToN-IoT-v2/org_b.csv` |
| C | General hosts | `data/partitions/NF-ToN-IoT-v2/org_c.csv` |

Partition details:

| Org | Rows | Benign | Attack | Unique src IPs | Unique dst IPs | Attack classes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A | `169,406` | `34,585` (20.4%) | `134,821` (79.6%) | `165` | `639` | `scanning=113,443`, `dos=21,378` |
| B | `169,405` | `107,882` (63.7%) | `61,523` (36.3%) | `471` | `1,055` | `ddos=60,787`, `backdoor=504`, `mitm=232` |
| C | `169,405` | `40,517` (23.9%) | `128,888` (76.1%) | `212` | `530` | `xss=73,651`, `password=34,600`, `injection=20,534`, `ransomware=103` |

## Saved PyG Graph Files

The deliverables are saved as PyG `HeteroData` objects:

| Org | PyG file | Size |
| --- | --- | ---: |
| A | `data/graphs/NF-ToN-IoT-v2/org_a.pt` | `35,278,178` bytes |
| B | `data/graphs/NF-ToN-IoT-v2/org_b.pt` | `33,676,578` bytes |
| C | `data/graphs/NF-ToN-IoT-v2/org_c.pt` | `34,671,202` bytes |

Runtime used to create and validate the files:

| Package | Version |
| --- | --- |
| `torch` | `2.6.0+cpu` |
| `torch_geometric` | `2.8.0` |

When loading these files with PyTorch 2.6+, use:

```python
import torch

data = torch.load("data/graphs/NF-ToN-IoT-v2/org_a.pt", weights_only=False)
```

## Graph Schema

Node types:

| Node type | Feature shape | Meaning |
| --- | --- | --- |
| `ip` | `(num_ip_nodes, 2)` | `in_degree`, `out_degree` |
| `flow_session` | `(num_flows, 38)` | NetFlow feature vector |
| `service` | `(num_services, 3)` | `L4_DST_PORT`, `PROTOCOL`, `L7_PROTO` |
| `mitre_technique` | `(num_techniques, 1)` | MITRE technique index |

Edge types:

| Edge type | Meaning |
| --- | --- |
| `("ip", "communicates_with", "ip")` | Source IP to destination IP traffic relation |
| `("ip", "generates", "flow_session")` | Source IP generated a flow |
| `("flow_session", "uses", "service")` | Flow uses destination service |
| `("flow_session", "maps_to", "mitre_technique")` | Attack flow maps to MITRE technique |

## Validated Graph Details

All three saved graphs were loaded successfully and passed integrity checks:

- Expected node types are present exactly.
- Expected edge types are present exactly.
- `flow_session.x` row count matches `flow_session.y`.
- Feature dimensions match the schema: `ip=2`, `flow_session=38`, `service=3`, `mitre_technique=1`.
- Every `edge_index` has shape `[2, num_edges]`.
- Every `edge_index` is within source and destination node bounds.

Graph-level counts:

| Org | IP nodes | Flow nodes | Service nodes | MITRE nodes | `communicates_with` edges | `generates` edges | `uses` edges | `maps_to` edges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | `770` | `169,406` | `46,818` | `2` | `1,438` | `169,406` | `169,406` | `134,821` |
| B | `1,478` | `169,405` | `10,114` | `3` | `1,823` | `169,405` | `169,405` | `61,523` |
| C | `708` | `169,405` | `4,846` | `4` | `955` | `169,405` | `169,405` | `128,888` |

Flow label counts:

| Org | Benign flows | Attack flows |
| --- | ---: | ---: |
| A | `34,585` | `134,821` |
| B | `107,882` | `61,523` |
| C | `40,517` | `128,888` |

## Jensen-Shannon Divergence

Binary label distributions use `[benign_ratio, attack_ratio]`.

| Org | Label distribution |
| --- | --- |
| A | `[0.2042, 0.7958]` |
| B | `[0.6368, 0.3632]` |
| C | `[0.2392, 0.7608]` |

Pairwise Jensen-Shannon divergence over binary `Label` distributions, base 2:

| Pair | JS divergence | JS distance |
| --- | ---: | ---: |
| A vs B | `0.143960` | `0.379421` |
| A vs C | `0.001283` | `0.035816` |
| B vs C | `0.119408` | `0.345554` |

Interpretation:

- Org B is the most different at the binary benign-vs-attack level because it has many more benign flows.
- Org A and Org C are similar at the binary label level.
- Org A and Org C are still non-IID by attack class because A contains `scanning` and `dos`, while C contains `xss`, `password`, `injection`, and `ransomware`.

The partition stats file also records attack-class Jensen-Shannon distances:

| Pair | Attack-distribution JS distance |
| --- | ---: |
| A vs B | `0.8147` |
| A vs C | `0.8828` |
| B vs C | `0.7934` |

Those values are much higher because the orgs intentionally contain different attack families.

## Reproduction Commands

Create or refresh the sampled org partitions:

```bash
python graph/org_partition.py --frac 0.03 --seed 42
```

Build and save the PyG `HeteroData` graphs:

```bash
python graph/graph_builder.py --format pyg --save
```

The default output directory is:

```text
data/graphs/NF-ToN-IoT-v2/
```

## Notes For Future Work

- Regenerate the `.pt` files whenever the source CSV, sampling fraction, partition logic, feature list, or graph schema changes.
- The current graph files are CPU-created PyG objects and can still be loaded for GPU training after moving tensors to the target device.
- The rare classes are intentionally not undersampled away. Keep at least the current 3% stratified sample if the model needs to learn `mitm` and `ransomware`.
- For binary classification experiments, use the binary label JSD values.
- For federated non-IID severity by attack family, use the attack-distribution JS distance values.
