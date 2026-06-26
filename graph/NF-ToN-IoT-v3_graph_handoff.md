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
| **Train/val/test split added** | The graphs now carry `flow_session.{train,val,test}_mask`. v3 uses a **per-class temporal** split (within each Attack class, the **earliest 70% by `FLOW_START_MILLISECONDS` → train**; the held-out future 30% is then **shuffled i.i.d. and cut into val (10%) / test (20%)** — *2026-06-25 fix, commit `d68dfb7`*, replacing the old contiguous val-then-test time slices that caused an Org-A val⊥test seed lottery); v2 uses a stratified-random split. 70/10/20. A *global* temporal cutoff was rejected: this testbed runs attacks in discrete time windows, so it left some orgs' test sets 100% benign. |
| **Reverse edges added** | Only `generates` pointed into flow nodes before, so flows could not aggregate from shared services. The graph now emits `rev_communicates_with`, `rev_generates`, `rev_uses`. |
| **Rare service ports bucketed** | Scanning produced ~47k service nodes on one org vs ~5k on another. Rare ports now collapse into one `("other"=-1, protocol)` node, so service counts are comparable (v3: 509–935 per org). |
| **Per-org class weights provided** | The old global focal `α=0.25` down-weighted the majority class. Use the per-org `binary_class_weights` in `partition_stats-NF-ToN-IoT-v3.json` instead. |
| **All node features now normalized** | Only `flow_session` features were standardized originally; `ip` (degree, up to ~70k) and `service` (raw port, up to ~65k) were left raw and fed the GAT, causing exploding/oscillating losses (~1900) and unstable, high-variance results. `ip` degrees are now `log1p` + z-scored; `service` `[port, protocol, L7_PROTO]` are z-scored. This is what made the GAT baseline stable (Org B F1 0.52→0.98). Service port/protocol stay continuous for now — M2 should move them to learned embeddings. |

## Sampling and partition

| Field | Value |
| --- | --- |
| Source CSV | `data/NF-ToN-IoT-v3/NF-ToN-IoT-v3.csv` (27,520,260 rows) |
| Sampling | stratified by `Attack`, streamed in 1M-row chunks, with a per-class minimum-row floor |
| Sample fraction | `0.03` (floor `min_class_rows=500`) → 826,309 rows |
| Random seed | `42` |
| Partition mode | `attack_family` (headline) — see Dirichlet ablation below |
| Split | temporal 70/10/20 per org |

**Rare-class floor (fixes the old thinness problem).** `mitm` and `ransomware`
were previously sampled at the same 3% rate as everything else, leaving only
~119-180 total rows (~20-36 test rows after the 70/10/20 split) — too thin for
a stable per-class F1. `load_and_sample()` now computes a per-class effective
fraction from `cfg.attack_counts` (the dataset's known ground-truth counts):
common classes keep `frac=0.03`, but any class whose true count is rare enough
that 3% would yield fewer than `MIN_CLASS_ROWS=500` is sampled at a higher
rate (up to 100% of what exists). Both classes now land at exactly 500 rows
sampled (~350 train / ~50 val / ~100 test) — see `--min-class-rows` to change
the floor.

## Partition CSVs

`data/partitions/NF-ToN-IoT-v3/org_{a,b,c}.csv` — each row has all NetFlow columns
plus a `split` column (`train`/`val`/`test`).

| Org | Rows | Benign | Attack | Attack classes | uniq src/dst IP |
| --- | ---: | ---: | ---: | --- | --- |
| A | 275,437 | 228,564 (83.0%) | 46,873 | scanning, dos | 335 / 1,019 |
| B | 275,436 | 144,597 (52.5%) | 130,839 | ddos, Backdoor, mitm (500) | 225 / 817 |
| C | 275,436 | 130,606 (47.4%) | 144,830 | xss, password, injection, ransomware (500) | 191 / 768 |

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
| `ip` | `(N_ip, 2)` | `[in_degree, out_degree]`, **log1p then z-scored** |
| `flow_session` | `(N_flow, 46)` | NetFlow v3 features: log1p then per-feature z-score using **train-mask** stats (no leakage) |
| `service` | `(N_svc, 3)` | `[port, protocol, mode(L7_PROTO)]`, **z-scored** (port `-1` = "other" bucket pre-scaling) |
| `mitre_technique` | `(N_mitre, 1)` | technique index; **feature-only, no edges** |

All three feature-bearing node types are standardized so the GAT receives inputs on a
common ~unit scale. ip/service stats are computed over all nodes of the type (those
nodes carry no split and no per-node label, so there is no target leakage); flow
features use train-mask-only stats.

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
| A | 1,262 | 275,437 | 939 | 2 | 2,033 | 275,437 | 275,437 |
| B | 986 | 275,436 | 680 | 3 | 1,704 | 275,436 | 275,436 |
| C | 903 | 275,436 | 515 | 4 | 1,622 | 275,436 | 275,436 |

(Reverse edges mirror their forward counts.)

## Non-IID (from `partition_stats-NF-ToN-IoT-v3.json`)

| Pair | Attack-class JSD | Binary-label JSD |
| --- | ---: | ---: |
| A vs B | 0.5895 | 0.2811 |
| A vs C | 0.6192 | 0.3228 |
| B vs C | 0.7081 | 0.0432 |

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
Outputs go to `data/partitions/NF-ToN-IoT-v3-dirichlet-a<alpha>/` and
`data/graphs/NF-ToN-IoT-v3-dirichlet-a<alpha>/`.

**Benign gets its own fixed, near-IID alpha.** Every class — including
`Benign` (~60% of all rows) — gets an independent `Dir(alpha)` draw in
`assign_org_dirichlet()`. Sweeping the dominant class at the same low alpha as
attack classes let a single skewed draw collapse one org's *total size*, not
just its label mix: at alpha=0.3 (pre-fix) org sizes were 41,684 vs 568,773
rows (13.6x). `Benign` is now pinned to `gs.BENIGN_ALPHA=5.0` (near-IID) so org
sizes stay closer to comparable regardless of `alpha`, while attack classes
still use the swept `alpha` — that's the actual non-IID signal under study.

**Sweep results (alpha = 0.1, 0.3, 0.5, 1.0, 5.0; v3, seed 42):**

| alpha | A rows | B rows | C rows | size max/min | mean attack-class JSD | mean binary-label JSD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 107,313 | 402,245 | 316,751 | 3.75x | 0.476 | 0.316 |
| 0.3 | 133,140 | 379,236 | 313,933 | 2.85x | 0.443 | 0.289 |
| 0.5 | 138,954 | 390,036 | 297,319 | 2.81x | 0.434 | 0.333 |
| 1.0 | 198,458 | 236,716 | 391,135 | 1.97x | 0.251 | 0.122 |
| 5.0 | 200,700 | 254,788 | 370,821 | 1.85x | 0.179 | 0.147 |

(Mean = average of the A-vs-B / A-vs-C / B-vs-C pairwise JSD; full per-pair
values are in `partition_stats-NF-ToN-IoT-v3-dirichlet-a<alpha>.json`.)

Two things to read off this table:
- **Org-size decoupling worked but isn't perfect.** At alpha=0.3 the size gap
  dropped from 13.6x (pre-fix) to 2.85x — the Benign pin removes the worst
  failure mode, but large attack classes (`ddos`, `xss`, `scanning`) still
  draw at the swept low alpha and can themselves skew total size. Sizes settle
  within ~2x only once alpha >= 1.0.
- **Attack-class JSD decreases monotonically** as alpha rises from 0.1 to 5.0
  (0.476 -> 0.179) — a clean, usable severity gradient for the
  FedProx-vs-FedAvg ablation. **Binary-label JSD trends the same direction but
  noisily** (0.316 -> 0.122 -> 0.147) since it's a single seeded draw per
  alpha over only 3 orgs; if a smoother binary-level curve is needed later,
  average over multiple seeds per alpha rather than treating this run as exact.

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

## Known limitations (documented, not fixed — see `interface_contracts.md` Contract 1)

- `attack_family` org assignment (`ATTACK_TO_ORG`) is a hand-designed threat-specialization
  scenario, not derived from real organizational or topological data.
- `ORG_IDS = ("A", "B", "C")` is hard-coded to 3 orgs; federated-uplift claims are not
  validated at 5-10 clients.
- Partitions are generated once and are static — there is no dynamic-join / streaming-arrival
  scenario for orgs entering mid-experiment.
