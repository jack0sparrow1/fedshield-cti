# NF-ToN-IoT-v2 Graph Handoff (robustness run)

Regenerated 2026-06-19 with the current pipeline. **NF-ToN-IoT-v2 is the
robustness / confirmation dataset; `NF-ToN-IoT-v3` is primary** — see
`NF-ToN-IoT-v3_graph_handoff.md` for the full schema, the `maps_to` leakage rule,
reverse edges, loss guidance, and inductive-eval convention. They all apply here
identically; this doc only records the v2-specific differences and numbers.

> Supersedes the earlier v2 handoff. The old version described a pre-fix build
> (~46k service nodes on Org A, a `maps_to` model edge, no train/test split). Those
> are gone: service ports are bucketed, `maps_to` is excluded, and split masks exist.

## v2-specific differences vs v3

| Aspect | v2 | v3 (primary) |
| --- | --- | --- |
| Flow features | **38** (no inter-arrival-time cols) | 46 |
| Timestamps | none | `FLOW_START/END_MILLISECONDS` |
| Train/val/test split | **stratified-random** by `Attack` (no timestamps) | per-class temporal |
| Attack label casing | `backdoor` (lowercase) | `Backdoor` |

Everything else is identical: `maps_to` removed (attack type in `flow_session.attack_type`),
rare ports bucketed into `("other"=-1, protocol)`, reverse `rev_*` edges, features are
log1p + train-mask z-score standardized, `flow_session.{train,val,test}_mask` present.

## Sampling and partition

| Field | Value |
| --- | --- |
| Source CSV | `data/NF-ToN-IoT-v2/NF-ToN-IoT-v2.csv` (16,940,496 rows) |
| Sampling | stratified by `Attack`, 1M-row chunks, frac `0.03` → 508,220 rows |
| Random seed | `42` |
| Partition mode | `attack_family` |
| Split | stratified-random 70/10/20 per org |

## Partition CSVs and saved graphs

`data/partitions/NF-ToN-IoT-v2/org_{a,b,c}.csv` (with `split` column) →
`data/graphs/NF-ToN-IoT-v2/org_{a,b,c}.pt`. Load with `torch.load(..., weights_only=False)`
(trusted local files only).

| Org | Rows | Benign | Attack | Attack classes | IP | service | MITRE | comm_with |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| A | 169,407 | 34,585 | 134,822 | scanning, dos | 816 | 996 | 2 | 1,488 |
| B | 169,407 | 107,883 | 61,524 | ddos, backdoor, mitm | 1,419 | 366 | 3 | 1,793 |
| C | 169,406 | 40,517 | 128,889 | xss, password, injection, ransomware | 719 | 259 | 4 | 975 |

`generates` / `uses` edge counts equal each org's row count; reverse edges mirror their
forward counts. Service nodes are now 259–996 across orgs (was ~5k–47k before bucketing).

## Non-IID (from `partition_stats-NF-ToN-IoT-v2.json`)

| Pair | Attack-class JSD | Binary-label JSD |
| --- | ---: | ---: |
| A vs B | 0.8147 | 0.3794 |
| A vs C | 0.8828 | 0.0358 |
| B vs C | 0.7934 | 0.3456 |

Note A-vs-C binary JSD is ~0.036 (near-IID at the benign/attack level) — both are
attack-heavy. Lead non-IID claims with attack-class JSD or the Dirichlet ablation.

## Per-org class weights (for the loss)

| Org | benign (0) | attack (1) |
| --- | ---: | ---: |
| A | 2.4491 | 0.6283 |
| B | 0.7851 | 1.3768 |
| C | 2.0906 | 0.6572 |

Use these (per client, computed from local data) for weighted cross-entropy — not a
single global focal α.

## Reproduction

```bash
python graph/org_partition.py --dataset NF-ToN-IoT-v2 --partition attack_family
python graph/graph_builder.py  --dataset NF-ToN-IoT-v2 --format pyg --save
python eval/m1_cyber/baseline_eval.py --dataset NF-ToN-IoT-v2   # local-only lower bound
```
