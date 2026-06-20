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
rare ports bucketed into `("other"=-1, protocol)`, reverse `rev_*` edges, flow features
log1p + train-mask z-score standardized, **and all node features normalized** (ip degrees
log1p+z-scored, service `[port, protocol, L7_PROTO]` z-scored — without this the GAT's
losses explode; see v3 handoff), `flow_session.{train,val,test}_mask` present.

## Sampling and partition

| Field | Value |
| --- | --- |
| Source CSV | `data/NF-ToN-IoT-v2/NF-ToN-IoT-v2.csv` (16,940,496 rows) |
| Sampling | stratified by `Attack`, 1M-row chunks, frac `0.03` with a per-class min-row floor (`min_class_rows=500`) → 508,885 rows |
| Random seed | `42` |
| Partition mode | `attack_family` |
| Split | stratified-random 70/10/20 per org |

Same rare-class floor as v3 (see `NF-ToN-IoT-v3_graph_handoff.md` for the
mechanism): `ransomware` and `mitm` were previously ~103/231 total rows; both
now land at ~500 (`ransomware`=500, `mitm`=499 — rounding). `backdoor` (16,809
true rows) already cleared the floor at the default 3% rate (504 sampled).

## Partition CSVs and saved graphs

`data/partitions/NF-ToN-IoT-v2/org_{a,b,c}.csv` (with `split` column) →
`data/graphs/NF-ToN-IoT-v2/org_{a,b,c}.pt`. Load with `torch.load(..., weights_only=False)`
(trusted local files only).

| Org | Rows | Benign | Attack | Attack classes | IP | service | MITRE | comm_with |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| A | 169,629 | 34,807 | 134,822 | scanning, dos | 754 | 999 | 2 | 1,410 |
| B | 169,628 | 107,836 | 61,792 | ddos, backdoor, mitm (499) | 1,525 | 365 | 3 | 1,890 |
| C | 169,628 | 40,342 | 129,286 | xss, password, injection, ransomware (500) | 701 | 254 | 4 | 967 |

`generates` / `uses` edge counts equal each org's row count; reverse edges mirror their
forward counts. Service nodes are now 254–999 across orgs (was ~5k–47k before bucketing).

## Non-IID (from `partition_stats-NF-ToN-IoT-v2.json`)

| Pair | Attack-class JSD | Binary-label JSD |
| --- | ---: | ---: |
| A vs B | 0.8142 | 0.3775 |
| A vs C | 0.8828 | 0.0334 |
| B vs C | 0.7944 | 0.3459 |

Note A-vs-C binary JSD is ~0.033 (near-IID at the benign/attack level) — both are
attack-heavy. Lead non-IID claims with attack-class JSD or the Dirichlet ablation
(see `NF-ToN-IoT-v3_graph_handoff.md` for the v3 alpha sweep; not re-run for v2,
which is the robustness dataset).

## Per-org class weights (for the loss)

| Org | benign (0) | attack (1) |
| --- | ---: | ---: |
| A | 2.4367 | 0.6291 |
| B | 0.7865 | 1.3726 |
| C | 2.1024 | 0.6560 |

Use these (per client, computed from local data) for weighted cross-entropy — not a
single global focal α.

## Reproduction

```bash
python graph/org_partition.py --dataset NF-ToN-IoT-v2 --partition attack_family
python graph/graph_builder.py  --dataset NF-ToN-IoT-v2 --format pyg --save
python eval/m1_cyber/baseline_eval.py --dataset NF-ToN-IoT-v2   # local-only lower bound
```
