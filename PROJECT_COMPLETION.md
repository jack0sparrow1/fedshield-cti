# FedShield-CTI — Project Completion Record

**Document type:** engineering closeout record (not a research paper)

**Project status:** complete for software/research handoff

**Frozen experiment:** commit `3972402` on branch `paper-finalization`, tagged
`paper-finalization-v1`

**Manuscript:** out of scope for this closeout; handled separately and manually.

---

## 1. Final scope

The delivered research pipeline is a controlled comparison of two training arms on
a three-organization partition of NF-ToN-IoT-v3:

1. **Local-only:** each organization trains its own 2-layer heterogeneous GATv2 on
   its own train split.
2. **FedAvg:** an in-process FedAvg simulation over the same three organizations.

Both arms use the same data, model, loss, initialization, and optimizer
hyperparameters. They differ only in the federated algorithm and its natural
optimizer-state lifecycle.

The frozen campaign deliberately excludes FedProx, PSI, secure aggregation,
differential privacy, Byzantine defenses, on-chain audit, explainability, extra
datasets/models, extra seeds, ablations, and hyperparameter tuning. Legacy code for
some earlier directions remains in the repository but is not evaluated.

---

## 2. Completed components

| Component | Status | Evidence |
|---|---|---|
| Dataset schema and graph taxonomy | Complete | `graph/graph_schema.py`, `graph/NF-ToN-IoT-v3_graph_handoff.md` |
| 3% stratified sampling with rare-class floor | Complete | `graph/org_partition.py`; preflight records 826,309 rows |
| Three-organization attack-family partition | Complete | `data/partitions/NF-ToN-IoT-v3/org_{a,b,c}.csv` (gitignored); preflight and Gate 1 records |
| Class-conditional sequential temporal split | Complete | `paper/PROTOCOL.md` §3; `results/paper/split_audit.json`; 23 protocol tests |
| Split-isolated graph construction | Complete | `graph/graph_builder.py`; nine `.pt` graphs (gitignored); `graph_stats.json` |
| Train-only preprocessing and leakage isolation | Complete | `tests/test_split_graph_leakage.py`; Gate 1 report |
| Heterogeneous GATv2 definition | Complete | `eval/m1_cyber/baseline_eval.py`; 256,130 parameters recorded |
| Seed-specific matched initialization | Complete | `eval/m1_cyber/paper_common.py`; init hashes match across arms |
| Local-only five-seed runner | Complete | `eval/m1_cyber/baseline_seeds.py`; `results/paper/local_only_5seed.json` |
| FedAvg five-seed runner | Complete | `eval/m1_cyber/federated_seeds.py`; `results/paper/fedavg_5seed.json` |
| Campaign orchestration and manifest | Complete | `eval/paper/run_campaign.py`; `results/paper/campaign_manifest.json` |
| Paired statistical analysis | Complete | `eval/paper/analyze.py`; `results/paper/comparison.json` |
| Generated manuscript table | Complete | `paper/tables/table1_detection.tex` |
| Graph fingerprint verification | Complete | `eval/paper/verify_graphs.py`; `results/paper/graph_provenance.json` |
| Number/provenance verification | Complete | `eval/paper/verify_paper_numbers.py`; 134 checks, 0 failures |
| CPU and GPU smoke separation | Complete | `results/paper/smoke/`, `results/paper/cpu_preliminary/`, `results/paper/gpu_smoke/`; all marked `not_paper_results` |
| Documentation closeout | Complete | `README.md`, `REPRODUCIBILITY.md`, this file, `results/paper/README.md` |

---

## 3. Frozen experimental evidence

### 3.1 Authoritative artifacts

| Artifact | Role |
|---|---|
| `paper/PROTOCOL.md` | Frozen protocol (`paper-finalization-v1`) |
| `results/paper/preflight.json` | Data hashes, partition source, scope selection, coverage |
| `results/paper/split_audit.json` | Final split chronology and binary-coverage audit |
| `results/paper/gate1_report.json` | Gate 1 acceptance report |
| `results/paper/local_only_5seed.json` | Five local-only seed records |
| `results/paper/fedavg_5seed.json` | Five FedAvg seed records |
| `results/paper/campaign_manifest.json` | One complete CUDA attempt, commands, environment, outputs |
| `results/paper/graph_provenance.json` | Nine graph fingerprints and SHA-256 values |
| `results/paper/comparison.json` | Paired statistics, per-organization metrics, provenance checks |
| `paper/tables/table1_detection.tex` | Generated detection table |

### 3.2 Result-file hashes

Recorded in `results/paper/comparison.json` under `generated_from`:

| File | SHA-256 |
|---|---|
| `local_only_5seed.json` | `e8a0d9d9ebdb197809c684be4da1242518c774c7a5bbe014293daf15fa85ee7b` |
| `fedavg_5seed.json` | `78ecd0ece072998e790b669f9def63c69877a1fedc6c253800e22e2e3b8277ab` |
| `campaign_manifest.json` | `a471411fa17d72539bb5c5beb8410640402b474e0c9af83dae43d48d291a2024` |

The closeout verification recomputed these hashes and confirmed all three match.

### 3.3 Campaign summary

| Item | Value |
|---|---|
| Protocol | `paper-finalization-v1` |
| Mode | full |
| Dataset | NF-ToN-IoT-v3 |
| Partition | `attack_family` |
| Seeds | 42, 43, 44, 45, 46 |
| Device | CUDA |
| Attempts in manifest | 1, status `complete` |
| Local-only arm | `complete` |
| FedAvg arm | `complete` |
| Runtime | 718.9 s local-only, 746.7 s FedAvg, 1,465.6 s combined |
| Peak memory | 3,716.19 MiB allocated, 3,952.0 MiB reserved |
| GPU headroom | 141.5 MiB reserved |

### 3.4 Primary result

| Metric | Local-only | FedAvg | Paired difference |
|---|---:|---:|---:|
| Organization-mean F1 | 0.6619 ± 0.0174 | 0.8020 ± 0.0609 | +0.1401 ± 0.0542 |

Paired t-test: **t = 5.78**, df = 4, two-sided **p = 0.0045**, 95% CI
**[0.0727, 0.2074]**. Exact Wilcoxon: **W = 0**, two-sided **p = 0.0625**, n = 5.
All five seeds favor FedAvg on organization-mean F1.

Secondary metrics:

| Metric | Local-only | FedAvg | Paired difference |
|---|---:|---:|---:|
| Pooled F1 | 0.8803 ± 0.0105 | 0.8692 ± 0.0199 | −0.0111 ± 0.0181 |
| Class-macro F1 | 0.9032 ± 0.0091 | 0.8835 ± 0.0198 | −0.0197 ± 0.0191 |

Per-organization F1:

| Organization | Local-only | FedAvg | Paired difference |
|---|---:|---:|---:|
| A | 0.0761 ± 0.0452 | 0.4973 ± 0.1833 | +0.4212 ± 0.1743 |
| B | 0.9636 ± 0.0063 | 0.9493 ± 0.0035 | −0.0143 ± 0.0049 |
| C | 0.9462 ± 0.0125 | 0.9595 ± 0.0027 | +0.0133 ± 0.0125 |

The organization-mean improvement is concentrated in Org A, whose local-only model
performs poorly. Pooled and class-macro F1 slightly decrease because Orgs B and C
contain 85.47% of the attack-positive test flows. The result is exploratory
(five seeds) and conditional on the synthetic partition. No universal-superiority,
fairness, or out-of-partition generalization claim is made.

---

## 4. Closeout verification

All checks below were run read-only against the frozen working tree, except that
`verify_graphs.py` and `analyze.py` deterministically rewrite their own output
artifacts. Git confirmed no content changes after those runs.

| Check | Command | Result |
|---|---|---|
| Frozen branch/commit/tag | `git rev-parse HEAD`, `git rev-list -n 1 paper-finalization-v1` | `3972402` for branch, tag, and commit |
| Working tree | `git status --short` | Only untracked build/log files; no uncommitted source changes |
| Protocol tests | `pytest tests/test_temporal_split.py tests/test_split_graph_leakage.py tests/test_matched_initialization.py tests/test_metric_definitions.py -q` | 23 passed |
| Model/harness smoke tests | `pytest tests/test_model_smoke.py -q` | 7 passed |
| Graph fingerprints | `python eval/paper/verify_graphs.py` | 9/9 match |
| Paper-number checks | `python eval/paper/verify_paper_numbers.py` | 134 checks, 0 failures |
| Campaign manifest | Read-only audit | One complete CUDA attempt; both arms complete |
| Seed completeness | Read-only audit | 42–46 present and complete in both arms |
| Initialization hashes | Read-only audit | Match across arms for every seed |
| Result/analysis hashes | SHA-256 comparison | Match `comparison.json` |
| Smoke separation | Read-only audit | CPU/GPU smoke directories distinct; both marked `not_paper_results` |
| Full test collection | `pytest tests` | Fails on legacy `tests/test_model.py` import (documented below) |

The only flagged numeric token in `verify_paper_numbers.py` is `-256` from the
whitespace-split string “SHA-256”; it is benign and whitelisted for manual review.

---

## 5. Deferred and excluded features

These are intentionally **not** part of the completed project:

- FedProx or other proximal federated optimization;
- PSI or cross-organization record linkage;
- SecAgg+, secure aggregation, DP, or gradient-inversion defenses;
- Byzantine-robust aggregation or label-flipping defenses;
- on-chain audit, smart contracts, verifiable aggregation, or signed-log evaluation;
- explainability / GNNExplainer alerts;
- Dirichlet partition experiments;
- NF-ToN-IoT-v2 or any additional dataset;
- additional model architectures or backbone ablations;
- additional seeds, hyperparameter sweeps, or early stopping;
- causal streaming, strict inductive inference, or deployment simulation;
- manuscript writing, Related Work, bibliography, venue selection, or author
  metadata.

Legacy code for several of these directions remains in the tree for historical
reference only. It must not be presented as evaluated.

---

## 6. Known limitations and discrepancies

1. **Five seeds only.** The analysis is exploratory and low-powered. The exact
   Wilcoxon test has a minimum attainable two-sided p-value of 0.0625 at n = 5.
2. **3% sample.** Results are for the frozen 826,309-row sample, not the full
   27,520,260-row NF-ToN-IoT-v3 dataset.
3. **Synthetic partition.** The three organizations are constructed by attack
   family; this is not an exogenous sample of real organizations.
4. **Rounding-level future-label dependence.** Benign allocation uses full-sample
   attack counts, equivalent to train-only counts scaled by the inverse train
   fraction up to integer rounding. The preflight audit reports sub-row differences
   of 0.905 / 2.19 / 1.762 rows for A / B / C.
5. **Global timestamp overlap.** Class-conditional sequential splitting does not
   imply global chronological ordering or a common future test window.
6. **Offline batch inference.** Test-test edges are permitted; test nodes, edges, and
   statistics never enter training, but this is not causal streaming or strict
   inductive inference.
7. **Single configuration.** One model, one dataset, no architecture or
   hyperparameter search.
8. **GPU memory.** The validated 4 GiB GPU had only 141.5 MiB reserved headroom at
   peak; larger inputs may not fit.
9. **Stale protocol line.** `paper/PROTOCOL.md` §13 still says “CPU execution.” The
   frozen `campaign_manifest.json` and result JSONs record CUDA, and those artifacts
   are authoritative. The protocol was not edited because it is frozen.
10. **Stale dependency reference.** `requirements.txt` is a loose CPU-oriented
    reference and does not pin the validated environment. It was not changed.
11. **Legacy test failure.** `pytest tests` fails during collection of
    `tests/test_model.py` because it imports `FORWARD_EDGE_TYPES` and
    `ALL_EDGE_TYPES`, which the legacy `model` package does not export. The frozen
    protocol suite and model-smoke suite pass. The test was not edited because
    source changes are outside the closeout scope.
12. **Untracked data.** The raw CSV, partition CSVs, and nine `.pt` graphs are
    gitignored. The repository records their expected locations, hashes, and
    verification status, but a fresh clone cannot retrain without the original
    dataset and regenerated partitions/graphs.
13. **Historical documents.** `RESULTS-v3.md`, `RESULTS-v2.md`, `RESULTS.md`,
    `DEMO.md`, `IMPLEMENTATION_PLAN.md`, `results/archive/pre-shuffle-fix/`, and
    earlier `paper/` drafts describe different pipelines and must not be treated as
    final evidence.

---

## 7. Handoff checklist

- [x] Frozen commit and tag verified.
- [x] No important uncommitted source changes.
- [x] Final CUDA result JSONs preserved.
- [x] CPU preliminary and smoke artifacts kept separate and labeled.
- [x] Nine graph fingerprints verified.
- [x] Protocol and model-smoke tests pass.
- [x] Campaign manifest and result hashes verified.
- [x] README rewritten to match the actual frozen pipeline.
- [x] Reproducibility instructions documented from existing commands.
- [x] Artifact inventory added.
- [x] Frozen experimental JSON not overwritten.
- [x] Manuscript, Related Work, bibliography, and author metadata untouched.
- [ ] Manuscript writing and submission — separate manual work, out of scope.

---

## 8. Final git state

| Item | Value |
|---|---|
| Branch | `paper-finalization` |
| Frozen commit | `39724020876fe92732d0395f39dbe6efadee0b65` |
| Frozen tag | `paper-finalization-v1` |
| Tag target | `39724020876fe92732d0395f39dbe6efadee0b65` |
| Historical branches | Retained; not reset, rebased, force-pushed, or deleted |
| Frozen result JSON | Unchanged |
| Documentation commit | Separate commit after verification |

---

## 9. Completion verdict

**Complete for software/research handoff.** The frozen pipeline, evidence, and
verification tooling are in place; the documented tests and checks pass; the known
legacy test-collection issue is outside the frozen protocol and does not affect the
final results. The manuscript remains separate manual work.

No further experiments, architectures, security mechanisms, or hyperparameter
changes should be added to this frozen project.
