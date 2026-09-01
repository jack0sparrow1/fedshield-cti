# FedShield-CTI — Results Index

Results are split by dataset so the primary numbers and the paper-comparison numbers stay
separate but parallel. **Every result section exists in both documents.**

| Dataset | Document | Role |
|---|---|---|
| **NF-ToN-IoT-v3** | **[`RESULTS-v3.md`](RESULTS-v3.md)** | **Primary** — heterogeneous CTI graph, 46 flow features, temporal (post-shuffle-fix) split. The headline numbers. |
| **NF-ToN-IoT-v2** | **[`RESULTS-v2.md`](RESULTS-v2.md)** | **Comparison** — 38 flow features, stratified split. Used to compare against existing NF-ToN-IoT-v2 research papers. |

Two cross-cutting documents sit alongside these (both v3-primary, both generated from
single-harness runs so their arms are directly comparable to each other):

| Document | Role |
|---|---|
| **[`ABLATION.md`](ABLATION.md)** | **Leave-one-out component ablation.** Panel A = components whose removal moves F1 (federation, class weighting, heterogeneity, graph, depth, FedProx µ, edge typing, attention); Panel B = components whose removal costs a *guarantee* (SecAgg+, FLTrust, on-chain audit, PSI); **§B.1** = Krum / Multi-Krum / trimmed-mean / median vs FLTrust under one attack, i.e. was FLTrust *necessary*. Generators `eval/ablation_study.py`, `eval/robust_aggregation_baselines.py`. |
| **[`competitive-analysis/COMPARISON.md`](competitive-analysis/COMPARISON.md)** | **Comparison vs prior work.** Reported numbers on each paper's own dataset, the same-dataset FedGATSage head-to-head, **and** competitor methods re-implemented under our harness (`eval/competitor_baselines.py`). |

Statistical backing for both: `eval/significance_tests.py` → `results/significance_tests.json`
(paired tests, effect sizes and 95 % CIs; every record carries its `n` and an `underpowered` flag).

Both documents carry the same section layout:

- **Table 1** Main comparison ladder — Local < FedAvg < Centralized (pooled ref.) with the live
  production FedShield-CTI run (`eval/full_comparison_table*.md`)
- **§0** Integration end-to-end pipeline (graph → PSI → 20-round FedProx → on-chain audit → eval)
- **§1** M1 Cyber/Graph (C1): baseline, GNN-vs-MLP, in-process FedAvg, 10-class typing,
  Dirichlet non-IID sweep, Byzantine red-team, xAI structured alerts
- **§2** M2 Model + xAI (C3 model): backbone ablation, layer-depth ablation, model integrity
- **§3** M3 Blockchain audit (C4): on-chain e2e + backend benchmark
- **§4** M4 Federated server (C3 training): FedProx µ-sweep, production run
- **§5** M5 Privacy/PSI (C2): intersection, PSI F1 effect, mechanism study, DLG defense

## Key cross-dataset differences (read before comparing)

- **Split:** v3 uses a temporal held-out-future split (post-shuffle-fix, commit `d68dfb7`);
  v2 has no timestamp columns and uses a stratified random split (the shuffle-fix is v3-only).
- **Difficulty profile flips.** In v3, Org A (DoS/Scanning) is ~83 % benign and is *the hard
  org*. In v2, **scanning is the single largest attack class**, so Org A is attack-heavy and
  *easy* — every org is high-F1 on v2, which compresses the headroom for federation/PSI gains.
- **Backbone ranking is dataset-dependent:** GCN > R-GAT > SAGE on v3; **SAGE > GCN > R-GAT on
  v2**. R-GAT is retained as the production model on both because its attention edge-masks are
  the xAI mechanism (§1.7 / §2.1).
- **Graph structure helps on v3, not v2:** GNN−MLP ΔF1 = +0.070 on v3 vs −0.008 on v2 (v2 flows
  are already linearly separable, so message passing adds little).

Raw artifacts: v3 under `eval/<member>/*.json` + `results/*.json`; v2 under the matching
`*_v2.json` siblings. `audit/results/` (C4 benchmark) is dataset-independent and cited by both.
