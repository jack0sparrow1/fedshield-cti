# FedAvg + MLP five-seed baseline: results and paired comparison

**Status:** completed. Exactly five new FedAvg+MLP runs were executed, seeds 42–46.
**Branch:** `competitive/fedavg-mlp-5seed`, based on `6b0b88a` (uncommitted changes).
**Frozen reference:** tag `paper-finalization-v1` → `3972402`; frozen hetero-GATv2 results in `results/paper/fedavg_5seed.json`.
**Scope:** one new internal non-graph negative control only. No FedGATSage or E-GraphSAGE implementation, no extra seeds, architectures, datasets, or hyperparameter tuning.

## 1. What was run

The new arm is FedAvg + a feed-forward MLP on the frozen NF-ToN-IoT-v3 split graphs, compared by seed against the frozen FedAvg hetero-GATv2 arm. The MLP uses no graph structure and no edge tensors.

The MLP architecture was **pre-specified** for this run: a 46→64 input projection, a 64-wide body with two 64→64 layers, a 32-wide bottleneck, and a 2-class output (the 46→64→64→32→2 skeleton), with a residual connection from the input projection to the bottleneck and dropout 0.5. The design has 15,522 parameters. It was **not formally pre-registered**, and no architecture search or hyperparameter tuning was performed. It is not parameter-matched to hetero-GATv2.

Historical FedAvg+MLP entries from the withdrawn competitor campaign use a different protocol (15 rounds, dropout 0.3, validation-based selection) and were **not reused**; the five results below are new runs under the frozen protocol.

Training protocol matches the frozen FedAvg protocol:

- 30 communication rounds × 3 local epochs (90 local updates per organization);
- full-batch training;
- per-organization class-weighted cross-entropy from local train labels only;
- Adam, learning rate 0.005, weight decay 5e-4;
- no learning-rate schedule, gradient clipping, or early stopping;
- a fresh Adam optimizer per client per round;
- size-weighted FedAvg aggregation;
- final global state evaluated on test; validation diagnostic only, never used for selection.

The MLP runner reuses the frozen data loader, class-weight function, per-epoch training function, state-averaging function, and metric functions from `eval/m1_cyber/paper_common.py`. It implements the 30-round FedAvg loop locally so the model can be an MLP; the loop mirrors the frozen FedAvg semantics.

## 2. Frozen-data preflight

`results/competitive/preflight.json` has `status: "pass"`.

- All nine graph files match the SHA-256 hashes in `results/paper/graph_provenance.json` (9/9).
- 826,309 total flow-session rows: A 192,804 / 27,542 / 55,091; B 192,803 / 27,542 / 55,091; C 192,804 / 27,542 / 55,090 (train / val / test).
- 46 flow features, both classes present in every split, all graph tensors on CUDA.
- One forward/backward per organization completed with finite loss and finite gradients.
- The parameter count was checked to be exactly **15,522**.
- The full runner refuses to start unless preflight status is `pass` and the preflight git commit matches current HEAD.

No evidence run was performed during preflight.

## 3. Results

### 3.1 Per-seed primary metric

Primary metric: `organization_mean_f1`, the unweighted mean of the three per-organization attack-positive F1 scores.

| Seed | MLP org-mean F1 | Hetero-GATv2 org-mean F1 | Difference (MLP − GAT) |
|---:|---:|---:|---:|
| 42 | 0.793649 | 0.866149 | −0.072500 |
| 43 | 0.791445 | 0.815761 | −0.024317 |
| 44 | 0.772831 | 0.700663 | +0.072168 |
| 45 | 0.804878 | 0.815238 | −0.010360 |
| 46 | 0.752424 | 0.812263 | −0.059839 |

Four of five seeds favored hetero-GATv2 on the primary metric; seed 44 favored the MLP.

### 3.2 Five-seed aggregates

Mean ± sample SD (ddof = 1), with two-sided 95% Student-t CI over seeds.

| Metric | MLP mean ± SD | MLP 95% CI | Hetero-GATv2 mean ± SD | Hetero-GATv2 95% CI |
|---|---:|---:|---:|---:|
| Organization-mean F1 (primary) | 0.783045 ± 0.020625 | [0.757435, 0.808655] | 0.802015 ± 0.060939 | [0.726349, 0.877680] |
| Pooled F1 (exploratory) | 0.864672 ± 0.009644 | [0.852697, 0.876646] | 0.869209 ± 0.019931 | [0.844461, 0.893957] |
| Class-macro F1 (exploratory) | 0.885349 ± 0.008225 | [0.875137, 0.895562] | 0.883527 ± 0.019829 | [0.858906, 0.908148] |

The MLP's primary-metric SD is 0.0206 versus 0.0609 for hetero-GATv2; its observed range is 0.0525 versus 0.1655. This is a descriptive stability difference only; no formal variance test was pre-specified or run.

### 3.3 Paired comparisons

Paired by seed, n = 5. `p_t` is the two-sided paired t-test; `p_W` is the exact two-sided Wilcoxon signed-rank test by full sign enumeration. `dz` is the mean paired difference divided by the sample SD of the paired differences, descriptive only.

| Metric | Mean difference (MLP − GAT) | 95% CI | t(4) | p_t | p_W | dz | Seeds MLP higher / lower |
|---|---:|---:|---:|---:|---:|---:|---:|
| Organization-mean F1 (primary) | −0.018969 | [−0.089604, +0.051665] | −0.7456 | 0.497319 | 0.4375 | −0.333 | 1 / 4 |
| Pooled F1 (exploratory) | −0.004537 | [−0.028433, +0.019358] | −0.5272 | 0.625942 | 0.8125 | −0.236 | 2 / 3 |
| Class-macro F1 (exploratory) | +0.001823 | [−0.022950, +0.026596] | 0.2043 | 0.848111 | 1.0000 | 0.091 | 3 / 2 |

All intervals use the two-sided 95% Student-t critical value 2.776445 with df = 4; all standard deviations use ddof = 1. The exact Wilcoxon test enumerates all 2⁵ sign assignments (zeros discarded, none here) and cross-checks against SciPy's exact implementation. At n = 5 its minimum attainable two-sided p is 0.0625.

### 3.4 Per-organization F1 (exploratory)

These tests are exploratory, unadjusted for multiplicity, and based on correlated per-organization outcomes. They are not confirmatory and are not integration gates.

| Organization | MLP mean ± SD | Hetero-GATv2 mean ± SD | Mean difference (MLP − GAT) | 95% CI | p_t | p_W |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.484665 ± 0.058041 | 0.497275 ± 0.183270 | −0.012609 | [−0.226988, +0.201769] | 0.878198 | 0.8125 |
| B | 0.936536 ± 0.005466 | 0.949281 ± 0.003476 | −0.012745 | [−0.022920, −0.002571] | 0.025399 | 0.0625 |
| C | 0.927935 ± 0.001653 | 0.959489 ± 0.002679 | −0.031554 | [−0.034126, −0.028982] | 4.43 × 10⁻⁶ | 0.0625 |

Organization A is the hard organization for both models. Hetero-GATv2 has a much wider A distribution (seed 44 A F1 = 0.193836; other seeds 0.528466–0.693043). The MLP's A values are lower-variance (0.397440–0.545241). The A comparison is inconclusive.

Organizations B and C favored hetero-GATv2 in all five seeds. The nominal paired-t p-values are 0.0254 (B) and 4.43 × 10⁻⁶ (C), but the exact Wilcoxon p is 0.0625 for both, which is the smallest attainable two-sided value at n = 5. Given that these are exploratory, unadjusted, correlated secondary tests, they should be treated as hypothesis-generating, not as confirmed organization-level effects.

Descriptively, because the primary metric is an unweighted mean of the three organization F1s, the primary mean difference decomposes into −0.004203 (A), −0.004248 (B), and −0.010518 (C); organization C accounts for about 55% of the point difference. This decomposition is descriptive and does not change the exploratory status of the per-organization tests.

### 3.5 Per-seed secondary metrics (exploratory)

| Seed | MLP pooled F1 | Hetero-GATv2 pooled F1 | MLP class-macro F1 | Hetero-GATv2 class-macro F1 |
|---:|---:|---:|---:|---:|
| 42 | 0.870023 | 0.904264 | 0.890066 | 0.915915 |
| 43 | 0.868471 | 0.861509 | 0.888436 | 0.874153 |
| 44 | 0.856527 | 0.865590 | 0.877932 | 0.888827 |
| 45 | 0.875617 | 0.859092 | 0.894742 | 0.871225 |
| 46 | 0.852721 | 0.855591 | 0.875572 | 0.867513 |

## 4. Runtime

| Run | Per-seed seconds | Total seconds |
|---|---|---:|
| FedAvg + MLP (new) | 16.037, 11.310, 11.586, 11.353, 11.148 | 61.434 |
| FedAvg hetero-GATv2 (frozen) | 168.6, 144.6, 144.5, 145.4, 143.6 | 746.7 |

MLP training/evaluation wall clock was 62.421 s (the per-seed training/evaluation times sum to 61.434 s); data loading took a separate 0.453 s. The MLP total is about 12× lower than the frozen hetero-GATv2 total on this machine.

Runtime is **descriptive only**. The two models perform different operations, and the runs occurred in different campaigns; this is not a controlled efficiency benchmark.

## 5. Parameter count and asymmetry

| Model | Parameters | Relative size |
|---|---:|---:|
| FedAvg + MLP | 15,522 | 6.06% of hetero-GATv2; 16.5× smaller |
| FedAvg hetero-GATv2 | 256,130 | 1.00× |

The models are **not parameter-matched**. Model capacity is a confound for any performance difference, especially for the small B and C deficits. The comparison cannot separate the effect of graph inductive bias from the effect of capacity, architecture, or optimization differences.

## 6. Interpretation

**Primary comparison.** The MLP point estimate is 1.90 percentage points lower on organization-mean F1, but the paired difference is not statistically significant: 95% CI [−8.96, +5.17] points, paired t(4) = −0.7456, p = 0.497, exact Wilcoxon p = 0.4375. The CI spans both a materially large hetero-GATv2 advantage and a modest MLP advantage.

**This is not evidence of equivalence.** A nonsignificant result at n = 5 does not establish that the MLP matches the GNN, and it does not establish that graph structure is unnecessary. The exact two-sided Wilcoxon test has a minimum attainable p of 0.0625 at n = 5, so the design has limited resolution even before considering the wide CI.

**Secondary metrics.** No difference was detected in pooled F1 or class-macro F1: pooled difference −0.45 points (95% CI [−2.84, +1.94], p = 0.626), class-macro difference +0.18 points (95% CI [−2.30, +2.66], p = 0.848). These are exploratory comparisons, not equivalence tests. The MLP is nominally lower on per-organization B and C, but those tests are exploratory and unadjusted; the exact Wilcoxon result is at its n = 5 floor. They do not support a confirmed organization-level claim.

**Stability.** The MLP is notably more stable across seeds on the primary metric (SD 0.0206 vs 0.0609). Hetero-GATv2's larger spread is driven in part by one low organization-A seed (44). The GAT mean is higher despite that low seed, so the direction is not created by an unusually favorable GAT seed; still, the instability means the five-seed mean is an imprecise summary of GAT behavior. The stability difference is descriptive and was not formally tested.

**Capacity.** The MLP has 15,522 parameters versus 256,130 for hetero-GATv2 (6.06%; 16.5× smaller). Because the MLP point estimate is worse on the primary, pooled, B, and C comparisons, **model capacity is a confound for those deficits**. The near-tie on pooled and class-macro F1 does not show that graph structure is unnecessary, and the per-organization B/C deficits do not show that graph structure is responsible, because capacity and architecture are entangled.

**Overall.** The result is best read as **no statistically resolved primary difference** between FedAvg+MLP and FedAvg hetero-GATv2 at five seeds, with a point estimate favoring hetero-GATv2 and substantial uncertainty. It is not a demonstration that the MLP is equivalent, that the GNN is unnecessary, or that graph structure provides no benefit. The scientific outcome was reported regardless of direction.

## 7. Limitations

- **Low power:** n = 5 paired seeds; the exact Wilcoxon cannot reach p < 0.05 at this sample size, and the primary CI is wide.
- **Single dataset and partition:** one dataset (NF-ToN-IoT-v3), one attack-family partition, three organizations. No claim of external validity.
- **Not parameter-matched:** MLP 15,522 vs hetero-GATv2 256,130; capacity is a confound.
- **Pre-specified but not formally registered:** the MLP architecture was fixed for this run, but there was no formal registration. No tuning was performed, so it is a pre-specified control rather than an optimized MLP.
- **Exploratory secondary tests:** pooled, class-macro, and per-organization tests are unadjusted for multiplicity and correlated; they are not confirmatory.
- **Descriptive runtime:** the runtime comparison is not a controlled efficiency benchmark.
- **Fixed protocol:** 30 rounds × 3 local epochs, final-state evaluation, no early stopping or model selection. This matches the frozen protocol but may not reflect the best achievable performance of either model.
- **Implementation path:** the MLP runner reuses the frozen core helpers but implements the FedAvg round loop locally. Preflight and frozen-hash checks mitigate data/protocol drift, but the two campaigns were not executed through a bit-identical code path or in the same session.
- **Internal control only:** the MLP is a non-graph negative control, not a literature baseline such as FedGATSage or E-GraphSAGE.

## 8. Provenance and outputs

- Branch: `competitive/fedavg-mlp-5seed` at `6b0b88adc0d7a7072b10de36a50c241557001d7d`.
- Frozen tag: `paper-finalization-v1` → `39724020876fe92732d0395f39dbe6efadee0b65`.
- MLP runs: exactly seeds 42, 43, 44, 45, 46; no extra seeds.
- Environment: Python 3.13.5, PyTorch 2.14.0+cu130, PyTorch Geometric 2.8.0, NVIDIA GeForce RTX 3050 A Laptop GPU (4 GB), driver 592.82.
- Outputs, all under `results/competitive/`:
  - `preflight.json` — frozen-data and wiring preflight (`status: pass`).
  - `fedavg_mlp_5seed.json` — five-seed MLP results and provenance.
  - `fedavg_mlp_5seed.log` — run log.
  - `mlp_vs_heterogatv2.json` — paired comparison and statistics.
  - `RESULTS.md` — this report.
- Code, all under `eval/competitive/`:
  - `fedavg_mlp.py` — preflight and five-seed runner.
  - `analyze_mlp_vs_heterogat.py` — paired analysis.
- No files under `results/paper/` were modified; the frozen tag and `paper/PROTOCOL.md` are unchanged. Changes are uncommitted.
