# FedShield-CTI

Federated intrusion detection over heterogeneous CTI graphs, evaluated on a
three-organization partition of **NF-ToN-IoT-v3**.

**Project status: research pipeline frozen for handoff.** The final experiment is
commit `3972402` on branch `paper-finalization`, tagged `paper-finalization-v1`.
The research manuscript is maintained separately and is outside this repository
closeout.

---

## What this repository is

This repository contains the code, frozen protocol, verification tooling, and result
artifacts for one controlled experiment:

> Does in-process FedAvg improve detection across three synthetically partitioned
> organizations compared with each organization training alone?

The evaluated pipeline is deliberately narrow:

- **one dataset:** NF-ToN-IoT-v3, 3% stratified sample (826,309 rows);
- **one model:** 2-layer heterogeneous GATv2;
- **two arms:** local-only and FedAvg;
- **five matched seeds:** 42, 43, 44, 45, 46;
- **nine split-isolated graphs:** three organizations × train/validation/test.

It is not a deployment system. The frozen campaign does **not** evaluate PSI,
secure aggregation, differential privacy, Byzantine defenses, on-chain auditing,
explainability, FedProx, extra datasets/models, or hyperparameter search. Those
are separate system components, not missing work: PSI lives in `privacy/`,
FedProx and SecAgg+ in `federated/`, the on-chain audit in `audit/`, and the
privacy/gradient-inversion study in `eval/m5_privacy/`. They have their own
artifacts and are not part of the `paper-finalization-v1` experiment.

---

## Final result

Five matched seeds, mean ± sample SD (ddof = 1). Paired differences are
FedAvg minus local-only.

| Metric | Local-only | FedAvg | Paired difference |
|---|---:|---:|---:|
| **Organization-mean F1 (primary)** | **0.6619 ± 0.0174** | **0.8020 ± 0.0609** | **+0.1401 ± 0.0542** |
| Pooled F1 | 0.8803 ± 0.0105 | 0.8692 ± 0.0199 | −0.0111 ± 0.0181 |
| Class-macro F1 | 0.9032 ± 0.0091 | 0.8835 ± 0.0198 | −0.0197 ± 0.0191 |
| Org A F1 | 0.0761 ± 0.0452 | 0.4973 ± 0.1833 | +0.4212 ± 0.1743 |
| Org B F1 | 0.9636 ± 0.0063 | 0.9493 ± 0.0035 | −0.0143 ± 0.0049 |
| Org C F1 | 0.9462 ± 0.0125 | 0.9595 ± 0.0027 | +0.0133 ± 0.0125 |

Primary paired analysis:

- paired difference **+0.1401**, 95% paired t-CI **[0.0727, 0.2074]**;
- **t = 5.78**, df = 4, two-sided **p = 0.0045**;
- exact Wilcoxon signed-rank **W = 0**, two-sided **p = 0.0625**, n = 5;
- all five seeds favor FedAvg on organization-mean F1.

Interpretation: under this frozen protocol, FedAvg raises the unweighted
organization-mean F1, but the gain is concentrated in Org A, whose local-only F1 is
very low. Pooled F1 and class-macro F1 slightly decrease on average, because those
metrics are dominated by the larger attack populations in Orgs B and C. Five seeds
provide exploratory evidence only; the exact Wilcoxon test has a minimum attainable
two-sided p-value of 0.0625 at n = 5. No universal-superiority, fairness, or
out-of-partition generalization claim is made.

---

## Frozen pipeline

```text
NF-ToN-IoT-v3.csv
  │
  ├─ 3% stratified sample with rare-class floor
  │     -> 826,309 rows
  │
  ├─ attack-family partition into three organizations
  │     -> A: dos, scanning
  │     -> B: ddos, backdoor, mitm
  │     -> C: xss, injection, password, ransomware
  │     -> benign rows allocated to balance total organization sizes
  │
  ├─ class-conditional sequential temporal split, 70/10/20
  │     -> train 578,411 | validation 82,626 | test 165,272
  │
  ├─ nine split-isolated PyG HeteroData graphs
  │     -> train-only preprocessing; no validation/test leakage into train
  │
  ├─ local-only: 90 full-batch epochs per organization
  │     one persistent Adam per organization
  │
  └─ FedAvg: 30 rounds × 3 local epochs
        size-weighted aggregation; fresh Adam per client per round

  -> per-organization test evaluation + pooled evaluation
  -> results/paper/local_only_5seed.json
  -> results/paper/fedavg_5seed.json
  -> results/paper/comparison.json
  -> paper/tables/table1_detection.tex
```

### 1. Dataset and organization partition

`NF-ToN-IoT-v3` is a NetFlow intrusion-detection dataset. The frozen campaign uses
the existing 3% stratified sample (826,309 rows), produced with a 500-row floor for
rare classes. The raw dataset and generated partitions are **not tracked by git**.

The three organizations are a **controlled synthetic construction**, not an
exogenous sample of real organizations:

| Organization | Attack families | Rows | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| A | DoS, Scanning | 275,437 | 192,804 | 27,542 | 55,091 |
| B | DDoS, Backdoor, MITM | 275,436 | 192,803 | 27,542 | 55,091 |
| C | XSS, Injection, Password, Ransomware | 275,436 | 192,804 | 27,542 | 55,090 |

Benign rows are allocated to balance total organization sizes. The allocation uses
full-sample attack counts; under the per-class 70/10/20 split this is algebraically
equivalent to train-only attack counts scaled by the inverse train fraction, up to
integer rounding. This rounding-level future-label dependence is documented as a
limitation and is not changed after the fact.

### 2. Class-conditional sequential temporal split

Within each `organization × Attack category` unit (including `Benign`), rows are
sorted by `FLOW_START_MILLISECONDS` ascending, with the stable source row index as
tie-breaker, then cut into:

- first 70%: train;
- next 10%: validation;
- final 20%: test.

There is no shuffling. Every organization/split contains both benign and attack
flows. This is **class-conditional sequential temporal splitting**; it does not imply
global chronological ordering across attack classes or organizations, a common future
test window, or strict streaming/inductive evaluation.

### 3. Heterogeneous graphs

For each organization and split, the builder emits a separate PyG `HeteroData`
graph. All preprocessing is fitted on the **train split only** and applied unchanged
to validation and test.

| Element | Frozen schema |
|---|---|
| Node types | `flow_session` (46 features), `ip` (2), `service` (3), `mitre_technique` (1, feature-only, dropped before message passing) |
| Forward edge types | `ip → ip` (`communicates_with`), `ip → flow_session` (`generates`), `flow_session → service` (`uses`) |
| Reverse edge types | `rev_communicates_with`, `rev_generates`, `rev_uses` |
| Flow ID | stable source row index of the organization partition CSV |
| Label leak | `flow_session → mitre_technique` (`maps_to`) is excluded |

The train graph contains only train flow IDs. Validation/test flow IDs, features,
edges, and statistics never enter training. Test-test edges are permitted inside the
test graph; this is offline batch detection, not causal streaming and not strict
inductive inference.

### 4. Model

The evaluated model is the 2-layer heterogeneous GATv2 defined in
`eval/m1_cyber/baseline_eval.py` and lifted with PyG `to_hetero(..., aggr="sum")`:

| Component | Value |
|---|---|
| Backbone | 2 × `GATv2Conv` |
| Hidden size | 64 |
| Heads | 4 in layer 1, 1 in layer 2 (`concat=False`) |
| Dropout | 0.5 |
| Activation | ELU after layer 1 |
| Classifier | `Linear(64, 2)` on `flow_session` |
| Parameters | 256,130 |
| Node types in message passing | `ip`, `flow_session`, `service` |
| Directed edge types | 3 forward + 3 reverse |

The production `FedShieldRGAT` class in `model/model.py` is legacy and is **not** the
evaluated model.

### 5. Training arms

Both arms use the same data, model, loss, and seed-specific initial state. They
differ only in the federated algorithm and its natural optimizer-state lifecycle.

| Item | Local-only | FedAvg |
|---|---|---|
| Schedule | 90 continuous full-batch epochs | 30 rounds × 3 local epochs |
| Optimizer | one persistent Adam per organization | fresh Adam per client per round |
| Local updates per organization | 90 | 90 |
| Loss | per-organization class-weighted cross-entropy from train labels only | same |
| Aggregation | none | size-weighted by local train-row count |
| Model selection | none; final state evaluated | none; state after round 30 evaluated |
| Validation | diagnostic only | diagnostic only |

Hyperparameters: Adam with `lr = 0.005`, `weight_decay = 5e-4`; no learning-rate
schedule, gradient clipping, early stopping, or best-round selection.

### 6. Metrics and statistics

**Primary metric:** `organization_mean_f1`, the unweighted mean of the three
per-organization attack-positive test F1 values. Each organization contributes
equally regardless of test-set size.

**Secondary metrics:** pooled attack-positive F1, two-class macro F1 over pooled
predictions, and per-organization F1/precision/recall/ROC-AUC/PR-AUC/accuracy/
balanced accuracy/support.

F1 uses `pos_label=1` (attack) and `zero_division=0`. All organization/split test
sets contain both classes. Analysis uses paired per-seed differences, a 95% paired
t-CI, a paired t-test, and an exact Wilcoxon signed-rank sensitivity check. Sample
standard deviations use `ddof=1`.

---

## Validated environment

The frozen campaign ran on one machine. The manifest and result artifacts record:

| Item | Value |
|---|---|
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | 3.13.5 |
| Conda environment | `base` |
| PyTorch | 2.14.0+cu130 |
| PyTorch CUDA build | 13.0 |
| cuDNN | 92400 |
| PyTorch Geometric | 2.8.0 |
| GPU | NVIDIA GeForce RTX 3050 A Laptop GPU |
| GPU memory | 4,293,234,856 bytes (4,093.5 MiB) |
| Driver | 592.82 |
| Device | CUDA (never silently falls back to CPU) |

Runtime and memory for the full five-seed campaign:

| Item | Value |
|---|---:|
| Local-only total | 718.9 s |
| FedAvg total | 746.7 s |
| Combined | 1,465.6 s (~24.4 min) |
| Peak allocated | 3,716.19 MiB |
| Peak reserved | 3,952.0 MiB |
| Reserved headroom | 141.5 MiB |

`requirements.txt` is a loose, CPU-oriented reference from an earlier stage and is
**not** a lockfile for the validated environment. Use the versions recorded in
`results/paper/campaign_manifest.json` and `results/paper/comparison.json`.

---

## Quick start

Detailed reproduction instructions, dataset placement, and full campaign commands
are in **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**.

The existing frozen artifacts can be verified without retraining:

```bash
conda activate base

# Frozen-protocol regression tests (23 tests)
python -m pytest tests/test_temporal_split.py tests/test_split_graph_leakage.py \
    tests/test_matched_initialization.py tests/test_metric_definitions.py -q

# Model/harness smoke tests (7 tests)
python -m pytest tests/test_model_smoke.py -q

# Recompute all nine graph fingerprints
python eval/paper/verify_graphs.py

# Check manuscript/table numbers against the frozen JSON artifacts
python eval/paper/verify_paper_numbers.py
```

`verify_graphs.py` rewrites `results/paper/graph_provenance.json` deterministically;
its output is part of the verification record. Do not rerun the full campaign unless
you have archived the frozen result JSONs first.

---

## Repository layout

```text
fedshield-cti/
├── graph/
│   ├── graph_schema.py          # dataset schema, node/edge taxonomy
│   ├── org_partition.py         # sampling, organization partition, temporal split
│   ├── graph_builder.py         # split-isolated PyG HeteroData construction
│   ├── verify_splits.py         # chronology / coverage audit
│   └── NF-ToN-IoT-v3_graph_handoff.md
├── eval/
│   ├── m1_cyber/
│   │   ├── baseline_eval.py     # evaluated HeteroGATv2 definition
│   │   ├── paper_common.py      # frozen constants, matched init, train/eval helpers
│   │   ├── baseline_seeds.py    # local-only five-seed runner
│   │   └── federated_seeds.py   # FedAvg five-seed runner
│   └── paper/
│       ├── run_campaign.py      # smoke/full campaign orchestrator
│       ├── analyze.py           # paired statistics + generated table
│       ├── verify_graphs.py     # nine graph fingerprints
│       └── verify_paper_numbers.py
├── paper/
│   ├── PROTOCOL.md              # authoritative frozen protocol
│   ├── paper_draft.tex          # manuscript (separate scope)
│   └── tables/table1_detection.tex
├── results/paper/               # frozen result JSONs and provenance
│   └── README.md                # artifact inventory and status labels
├── tests/                       # protocol and model/harness tests
├── data/                        # gitignored: raw CSV, partitions, graphs
├── REPRODUCIBILITY.md
├── PROJECT_COMPLETION.md
└── requirements.txt             # stale reference only
```

Legacy components (`main.py`, `federated/`, `privacy/`, `audit/`, `model/`, `web/`)
are retained for history. They are not invoked by the frozen campaign and must not
be described as evaluated.

### Feature-branch material (outside the frozen campaign)

The `feature/m1-graph` history also contains earlier exploratory work. It is
preserved for history and is **not** part of the frozen `paper-finalization-v1`
campaign:

- [`PROJECT_SUMMARY.md`](PROJECT_SUMMARY.md) — earlier integrated project summary;
- [`ABLATION.md`](ABLATION.md) — exploratory leave-one-out ablation notes;
- [`competitive-analysis/COMPARISON.md`](competitive-analysis/COMPARISON.md) — competitor comparison notes;
- [`summer-internship-submission/`](summer-internship-submission/) — submission package;
- [`RESULTS.md`](RESULTS.md), [`RESULTS-v3.md`](RESULTS-v3.md), [`RESULTS-v2.md`](RESULTS-v2.md) — earlier result logs, superseded by `results/paper/`.

Supporting exploratory scripts remain under `eval/` (for example,
`eval/ablation_study.py`, `eval/competitor_baselines.py`, and
`eval/significance_tests.py`). Metric claims in these files — including pooled F1
uplift, PSI, SecAgg, on-chain audit, and xAI — are not results of the frozen
campaign; see *Scope and exclusions* below.

---

## Frozen artifacts

The authoritative result artifacts are:

| Artifact | Purpose |
|---|---|
| `paper/PROTOCOL.md` | Frozen evaluation protocol |
| `results/paper/preflight.json` | Dataset, partition, split, and coverage preflight |
| `results/paper/split_audit.json` | Class-conditional split audit |
| `results/paper/gate1_report.json` | Gate 1 acceptance report |
| `results/paper/local_only_5seed.json` | Five local-only runs |
| `results/paper/fedavg_5seed.json` | Five FedAvg runs |
| `results/paper/campaign_manifest.json` | Campaign environment, commands, attempt status |
| `results/paper/graph_provenance.json` | Nine graph fingerprints |
| `results/paper/comparison.json` | Paired statistics and provenance hashes |
| `paper/tables/table1_detection.tex` | Generated detection table |

See **[results/paper/README.md](results/paper/README.md)** for an inventory that
separates final results from smoke, CPU-preliminary, and historical artifacts.

---

## Verification status

Verified at closeout against the frozen commit:

| Check | Result |
|---|---|
| Protocol regression tests | 23 passed |
| Model/harness smoke tests | 7 passed |
| Graph fingerprints | 9/9 match |
| Manuscript/table number checks | 134 checks, 0 failures |
| Campaign manifest | one complete CUDA attempt; both arms complete |
| Seeds | 42–46 complete in both arms |
| Initialization hashes | match across arms for every seed |
| Result/analysis hashes | match `comparison.json` |
| CPU vs GPU artifacts | separate; smoke artifacts marked `not_paper_results` |

Known legacy issue: `python -m pytest tests` fails during collection of
`tests/test_model.py` because that old test imports `FORWARD_EDGE_TYPES` and
`ALL_EDGE_TYPES`, which the legacy `model` package does not export. The frozen
protocol tests and model-smoke tests pass. The file is retained as history and was
not modified because source changes are outside the closeout scope.

---

## Scope and exclusions

The frozen `paper-finalization-v1` campaign excludes, and this repository does not
claim to evaluate, the following items. They are separate implemented components
with their own artifacts, not removed work:

- FedProx or any proximal federated optimizer (`federated/`, `eval/m4_server/`);
- PSI or cross-organization record linkage (`privacy/`, `eval/m5_privacy/`);
- SecAgg+, secure aggregation, differential privacy, or gradient-inversion defenses
  (`privacy/`, `eval/m5_privacy/`);
- Byzantine-robust aggregation or label-flipping defenses;
- on-chain audit, smart contracts, or verifiable aggregation (`audit/`, `eval/m3_audit/`);
- explainability / GNNExplainer alerts;
- Dirichlet partitions, additional datasets, additional models, or architecture
  ablations;
- additional seeds, hyperparameter tuning, or early stopping;
- causal streaming, strict inductive inference, or deployment simulation;
- manuscript writing, Related Work, bibliography, or venue selection.

---

## Limitations

- Five seeds only; the analysis is exploratory and low-powered.
- 3% stratified sample of NF-ToN-IoT-v3, not the full dataset.
- Synthetic attack-family organization partition; absolute results are conditional
  on that construction.
- Benign allocation uses full-sample attack counts, a rounding-level future-label
  dependence.
- Class-conditional sequential split has global timestamp overlap between split
  units; it is not globally chronological.
- Offline batch detection on split-isolated test graphs; test-test edges are allowed.
- One model configuration and one dataset; no architecture or hyperparameter search.
- The validated GPU has ~4 GiB and only ~141.5 MiB reserved headroom at peak; larger
  graphs or configurations may not fit.
- `paper/PROTOCOL.md` §13 still says “CPU execution”; the frozen manifest and result
  JSONs record CUDA, and those artifacts are authoritative for the campaign.
- `requirements.txt` is stale and does not pin the validated environment.

---

## Historical documentation

The following files describe earlier pipelines and are **not** final evidence:

- `RESULTS-v3.md`, `RESULTS-v2.md`, `RESULTS.md`, `DEMO.md`,
  `IMPLEMENTATION_PLAN.md`;
- `results/archive/pre-shuffle-fix/` — explicitly superseded old-split artifacts;
- `results/d8_retrain/`, `results/d8_retrain_v2/` — earlier retraining checks;
- `paper/README.md` — lists superseded section drafts;
- `results/paper/cpu_preliminary/` and `results/paper/smoke/` — Gate 1 CPU smoke
  artifacts, not paper results;
- `results/paper/gpu_smoke/` — CUDA wiring/memory smoke artifacts, not paper results.

The authoritative protocol is `paper/PROTOCOL.md`. Where historical prose conflicts
with the frozen JSON artifacts, the JSON artifacts and `paper/PROTOCOL.md` win.

---

## License

MIT. See [LICENSE](LICENSE).
