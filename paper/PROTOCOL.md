# FedShield-CTI — Frozen Evaluation Protocol

**Status:** frozen for Gate 1 and the five-seed local-only versus FedAvg campaign.

This document is the authoritative protocol for the paper's detection experiment. It is
written before any full training run. Any change to the items below requires a new protocol
version and a new campaign; results produced under a different protocol are not comparable.

## 1. Scope

The paper evaluates **federated intrusion detection across heterogeneous organizations**
using the existing NF-ToN-IoT-v3 heterogeneous graph. The experiment compares exactly two
arms:

1. **Local-only:** each organization trains its own model on its own train split.
2. **FedAvg:** an in-process FedAvg simulation over the same three organizations.

Both arms use the same data, model, loss, initialization, and optimizer hyperparameters.
They differ only in the federated algorithm and its natural optimizer-state lifecycle.

Explicitly out of scope for this paper and this campaign:

- audit-chain integrity evaluation (no audit code is modified or evaluated);
- GNN-versus-MLP component claims and the existing single-seed ablation;
- FedProx, SecAgg+, DP, Byzantine defences, PSI, or any security feature;
- additional datasets, models, seeds, ablations, or hyperparameter searches;
- causal streaming or strict inductive claims.

## 2. Data and organization construction

| Item | Frozen value |
|---|---|
| Dataset | NF-ToN-IoT-v3 |
| Sample | existing 3% stratified sample |
| Partition mode | `attack_family` |
| Organizations | A, B, C |
| Total rows | 826,309 |
| Rows per organization | A 275,437; B 275,436; C 275,436 |

The organization partition is a **controlled synthetic construction**, not an exogenous
sample of real organizations:

- attack rows are assigned to an organization by attack family
  (A: dos/scanning; B: ddos/backdoor/mitm; C: xss/injection/password/ransomware);
- benign rows are allocated to balance total organization sizes;
- the benign allocation uses full-sample attack counts, which include validation and test
  attack labels. Under the per-class 70/10/20 split this is algebraically equivalent to
  using train-only attack counts scaled by the inverse train fraction, up to integer
  rounding. Preflight measured a difference of +0.4 / +0.7 / +0.9 benign rows for A / B / C,
  respectively.

No validation/test **features** or individual validation/test labels are used to assign
rows, and the partition is fixed before training. The formal future-label dependence in
benign-count allocation is retained because it is rounding-level under this benchmark and
because changing the partition would change the benchmark. Absolute results are therefore
conditional on this synthetic partition and must not be read as a prospective deployment
simulation. This assumption is reported in the paper's limitations.

The existing partition CSVs are used read-only as the source of rows. The campaign does not
resample the dataset and does not re-run attack-family or benign assignment.

## 3. Train / validation / test split

**Split unit:** `organization × Attack category`, including the benign category. Each
organization is split independently, and within each organization every `Attack` value
(including `Benign`) is split independently.

**Ratios:** 70% train, 10% validation, 20% test, applied per split unit.

**Ordering rule:** within each split unit, rows are sorted by
`FLOW_START_MILLISECONDS` ascending. Ties are broken by the stable source row index
(ascending). The first 70% is train, the next 10% is validation, and the final 20% is
test. There is no shuffling.

This is **class-conditional sequential temporal splitting**. The paper must use that term
and must not claim:

- global chronological ordering across attack classes or organizations;
- a common future test window shared by all classes or organizations;
- that the test split is later than every training row globally.

Attack families occupy different time windows, so global ordering would leave some
organization/split combinations without one of the binary classes. Class-conditional
sequential splitting is the only audited scope that preserves binary train, validation,
and test coverage for every organization. Global timestamp overlap between split units is
reported as a limitation.

**Coverage requirement:** every organization × split must contain both benign and attack
flows. The preflight verifies this for the selected scope.

## 4. Graph construction and inference isolation

For each organization and each split, the graph builder emits a separate heterogeneous
graph:

```
data/graphs/NF-ToN-IoT-v3/org_{a,b,c}_{train,val,test}.pt
data/graphs/NF-ToN-IoT-v3/graph_stats.json
```

Properties:

- each graph contains only the flow rows of its own split;
- no edge connects a flow in one split to a flow, IP, or service node that exists only in
  another split;
- the train graph contains zero validation/test flow IDs;
- service-port vocabulary, flow-feature scaler statistics, IP-degree scaler statistics,
  and service-feature scaler statistics are fitted on the **train split only** and applied
  unchanged to validation and test;
- every node type and every forward/reverse edge type is present in every graph, even when
  an edge type is empty, so model metadata and parameter keys match across organizations
  and splits;
- `flow_session.flow_id` stores the stable source row index from the organization's
  partition CSV;
- `maps_to` remains excluded from the model graph (label leak);
- MITRE nodes are retained for schema completeness but are dropped before message passing.

**Inference framing:** this is **offline batch detection** with split-isolated graphs.
Test-test edges are permitted inside the test graph. Test nodes, test edges, and
test-derived statistics never enter training. The evaluation is not causal streaming and
is not strict inductive inference.

## 5. Model

The evaluated model is the 2-layer heterogeneous GATv2 defined in
`eval/m1_cyber/baseline_eval.py`, lifted with PyG `to_hetero`:

| Component | Value |
|---|---|
| Backbone | 2 × `GATv2Conv` |
| Lifting | `to_hetero(..., aggr="sum")` |
| Hidden size | 64 |
| Heads | 4 in layer 1, 1 in layer 2 (`concat=False`) |
| Dropout | 0.5 |
| Activation | ELU after layer 1 |
| Classifier | `Linear(64, 2)` on `flow_session` |
| Flow features | 46 NF-ToN-IoT-v3 features |
| Model node types | `ip`, `flow_session`, `service` (`mitre_technique` dropped) |
| Model edge types | 3 forward + 3 reverse relations |
| Parameters | recorded at runtime in every result artifact |

The production `FedShieldRGAT` class in `model/model.py` is **not** the evaluated model and
must not be described as such.

## 6. Initialization

For each seed in `{42, 43, 44, 45, 46}`:

1. one seed-specific initial state dictionary is created from a canonical schema-only
   forward pass;
2. the same state dictionary is loaded into every local-only organization model;
3. the same state dictionary is loaded into the FedAvg global model and into every FedAvg
   client at the start of round 1.

The initialization hash is recorded in every result artifact. Within a seed, the
local-only and FedAvg arms must report identical initialization hashes.

## 7. Training arms and optimizer-state lifecycle

Both arms use:

- full-batch training (one gradient update per epoch/client-epoch);
- per-organization class-weighted cross-entropy, with weights computed from that
  organization's **train labels only**;
- Adam with `lr = 0.005`, `weight_decay = 5e-4`;
- no learning-rate schedule, no gradient clipping, no early stopping, no best-round or
  best-epoch selection;
- the final model state is evaluated; validation is diagnostic only;
- 90 local gradient updates per organization.

The arms differ in optimizer-state lifecycle:

| Arm | Schedule | Optimizer state |
|---|---|---|
| Local-only | 90 continuous full-batch epochs | One persistent Adam optimizer per organization for all 90 epochs |
| FedAvg | 30 communication rounds × 3 local epochs | A fresh local Adam optimizer per client per round |

Both arms therefore receive 90 local updates per organization, but their optimizer states
are **not identical**. This is a natural algorithmic distinction: FedAvg clients receive
the broadcast weights, not the server-side or previous-round optimizer moments, so each
client round starts with fresh Adam state. The local-only baseline retains its Adam moments
across the full run. The local-only arm is not weakened or reset to imitate FedAvg.

FedAvg aggregation is size-weighted by local train-row count. The global model is never
selected by validation performance; the state after round 30 is evaluated.

## 8. Metrics

**Primary metric:** `organization_mean_f1` — the unweighted mean of the per-organization
attack-positive test F1. Each organization contributes equally regardless of test-set size.
It is computed per seed from the three organization test F1 values.

**Secondary metrics:**

- `pooled_f1` — attack-positive F1 over the concatenation of all organization test
  predictions;
- `class_macro_f1` — conventional macro F1 over the two classes (benign, attack) on the
  pooled test predictions;
- per-organization F1, precision, recall, ROC-AUC, PR-AUC, accuracy, balanced accuracy,
  and support counts.

F1 uses `pos_label=1` (attack) and `zero_division=0`. AUC and PR-AUC are reported only when
both classes are present. Binary coverage is verified, so all organization/split test sets
contain both classes.

## 9. Seeds and statistics

Exactly five seeds are run per arm: `42, 43, 44, 45, 46`. No additional seeds are run.
The campaign produces paired per-seed results because both arms use the same seed-specific
initial state.

Analysis:

- per-seed paired difference `Δ = organization_mean_f1(FedAvg) − organization_mean_f1(Local-only)`;
- mean Δ and 95% paired t-confidence interval;
- paired t-test;
- Wilcoxon signed-rank test as a sensitivity check;
- per-organization paired differences and pooled/class-macro secondary comparisons.

No significance claim is made if the confidence interval includes zero. With five seeds,
the analysis is descriptive and low-powered; this is stated in the paper.

## 10. Artifacts and provenance

| Artifact | Purpose |
|---|---|
| `paper/PROTOCOL.md` | this frozen protocol |
| `results/paper/preflight.json` | data hashes, split audit, selected scope, coverage |
| `results/paper/local_only_5seed.json` | five local-only runs |
| `results/paper/fedavg_5seed.json` | five FedAvg runs |
| `results/paper/comparison.json` | paired analysis |
| `paper/tables/table1_detection.tex` | generated detection table |
| `results/paper/smoke/*` | one-seed wiring smoke tests only |

Every result artifact records the protocol version, seed, initialization hash, model
architecture, parameter count, optimizer schedule, and runtime. Pre-fix results are
retained under `results/archive/` and are marked superseded; they are never used for paper
headlines.

## 11. Gate 1 acceptance criteria

Gate 1 is complete only when all of the following hold:

1. `paper/PROTOCOL.md` and `results/paper/preflight.json` exist and match the decisions
   above.
2. The sequential splitter is deterministic, uses timestamp + stable row-index ordering,
   preserves all 826,309 rows, and satisfies per-class train→validation→test order.
3. Every organization/split has both benign and attack flows, matching preflight.
4. Split-isolated graphs exist for all organization × split combinations, with train-only
   preprocessing, stable `flow_id`, and no validation/test leakage into the train graph.
5. A mutation of validation/test rows does not change the train graph.
6. The shared harness produces identical seed-specific initialization hashes for the
   local-only and FedAvg arms.
7. Local-only runs 90 updates with one persistent Adam per organization; FedAvg runs
   30 × 3 updates with a fresh Adam per client per round.
8. Regression tests for split chronology, graph leakage, matched initialization, and metric
   definitions pass.
9. One-seed local-only and FedAvg smoke tests complete and write only to
   `results/paper/smoke/`.
10. No full-campaign result file is written before Gate 1 passes.

## 12. Reproduction commands

```bash
# 1. Recompute only the split column from existing partition CSVs (no resampling)
python graph/org_partition.py --dataset NF-ToN-IoT-v3 --splits-only \
    --input-dir <source-partition-dir> \
    --output-dir data/partitions/NF-ToN-IoT-v3

# 2. Verify chronology and binary coverage
python graph/verify_splits.py --partition-dir data/partitions/NF-ToN-IoT-v3

# 3. Build split-isolated graphs (train-only preprocessing)
python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --format pyg --save \
    --split-mode isolated --output-dir data/graphs/NF-ToN-IoT-v3

# 4. Regression tests
python -m pytest tests/test_temporal_split.py tests/test_split_graph_leakage.py \
    tests/test_matched_initialization.py tests/test_metric_definitions.py

# 5. One-seed smoke tests (wiring only; not paper results)
python eval/paper/run_campaign.py --mode smoke --seed 42

# 6. Full campaign (only after Gate 1 passes)
python eval/paper/run_campaign.py --mode full
```

## 13. Limitations to report

- five seeds only;
- 3% stratified sample of NF-ToN-IoT-v3;
- class-conditional sequential temporal split with global timestamp overlap;
- synthetic attack-family organization construction and rounding-level future-label
  dependence in benign allocation;
- offline batch detection with split-isolated test graphs, not streaming or strict
  inductive inference;
- no audit-integrity evaluation and no GNN-versus-MLP component claim;
- CPU execution and a single model configuration.
