# Evaluation

> **Draft — Day 13 (M4).** Every number here is copied from `RESULTS-v3.md` / `RESULTS-v2.md` and
> the JSONs under `eval/` and `results/`. **v3 (NF-ToN-IoT-v3) is the primary dataset; v2 is the
> comparison dataset.** Figures referenced (Fig 1–6) exist as PNGs under `eval/m2_aiml/` and
> `eval/m1_cyber/`. Single-seed unless a table states "5 seeds"; the headline detection numbers
> (local baseline, FedAvg) and the backbone/layer ablations carry 5-seed (42–46) error bars.

## Experimental setup

- **Datasets.** NF-ToN-IoT-**v3** (primary; 46 flow features; temporal held-out-future split) and
  NF-ToN-IoT-**v2** (comparison; 38 features; stratified split). Four node types
  (`ip`/`flow_session`/`service`/`mitre_technique`), 3 modelled relations + reverses, `maps_to`
  excluded as a label leak. Classification target: `flow_session` (benign vs attack).
- **Non-IID split.** `attack_family` (A: DoS/Scanning · B: DDoS/Backdoor/MITM · C: XSS/Injection/
  Password/Ransomware). **Difficulty flips by dataset:** on v3 Org A is ~83 % benign and the *hard*
  org; on v2 scanning is the largest class so Org A is attack-heavy and *easy*.
- **Model / training.** 2-layer edge-typed GATv2 (R-GAT), 4 heads, hidden 64, dropout 0.5,
  per-org class-weighted CE, ≈87.9 k params. Federated: real Flower server + 3 org clients, FedProx,
  20 rounds × 5 local epochs. Hardware: CPU, 16 GB RAM, conda `base` (torch 2.6 / PyG 2.8 /
  Flower 1.31), seed 42.

## Table 1 — Main comparison ladder (binary detection F1)

Same-harness in-process eval (`evaluate()`/masks shared); *pooled* = one model over the union of all
3 org test sets. Raw: `eval/full_comparison_table.md`.

**v3:**

| Setting | Org A | Org B | Org C | Macro | Pooled |
|---|---|---|---|---|---|
| Local-only (lower bound) | 0.7404 | 0.9860 | 0.9742 | 0.9002 | 0.7258 (mean-local) |
| FedAvg (in-process) | 0.7127 | 0.9555 | 0.9719 | 0.8800 | **0.9181** |
| Centralized (pooled ref.) | 0.0694 | 0.9516 | 0.9647 | 0.6619 | 0.8627 |
| **Production FedShield-CTI** (Flower + FedProx µ=0.1 + on-chain) | 0.52 | 0.90 | 0.91 | — | **0.777** (global) |

- **Federation uplift** (FedAvg − mean-local, pooled): **+0.1923**.
- **FedAvg 5-seed error bars** (seeds 42–46, `federated_seeds_results.json`): pooled
  **0.9187 ± 0.0161**; Org A **0.711 ± 0.059**, B 0.955 ± 0.003, C 0.976 ± 0.001. Federation both
  *lifts and stabilizes* the hard org — Org A's local-only 0.685 ± 0.136 tightens to 0.711 ± 0.059
  under FedAvg (std more than halved). v2: pooled **0.9473 ± 0.0019**, Org A stable 0.899 ± 0.003
  (`federated_seeds_results_v2.json`) — the v3↔v2 Org-A instability flip is a dataset property.
- **Centralized is not a clean upper bound (honest finding):** ladder is
  **mean-local (0.726) < centralized (0.863) < FedAvg (0.918)**. A single global decision threshold
  cannot serve Org A's benign-heavy regime and B/C's attack-heavy regime simultaneously, so the
  org whose class balance most opposes the pool collapses (**Org A → F1 0.07 on v3; Org B → 0.77 on
  v2**). FedAvg's per-client class-adaptive weighting, baked into its average, avoids this —
  evidence *for* federation. (Centralized was trained on a 1/3 subsample of the pooled,
  globally-normalized graph; the full 826 k-flow graph OOMs full-batch on 16 GB.)
- Production/Block-B uses the live Flower global-F1 metric (different eval protocol from the
  pooled-union F1) and is reported as the deployed-system number.

**v2** ladder (same effect, different collapsing org): mean-local 0.7675 < centralized 0.8901 <
FedAvg 0.9476; federation uplift +0.1801.

## M1 — Graph / Cyber (C1)

**Local baseline (v3), representative seed 42** (`baseline_results.json`), with imbalance-aware
**balanced accuracy** and **PR-AUC**:

| Org | F1 | Precision | Recall | AUC-ROC | PR-AUC | Accuracy | Balanced Acc |
|---|---|---|---|---|---|---|---|
| A | 0.7404 | 0.5936 | 0.9837 | 0.9434 | 0.6909 | 0.8826 | 0.9228 |
| B | 0.9860 | 0.9886 | 0.9834 | 0.9987 | 0.9981 | 0.9867 | 0.9866 |
| C | 0.9742 | 0.9499 | 0.9998 | 0.9810 | 0.9739 | 0.9721 | 0.9706 |
| **Macro** | **0.9002** | 0.8440 | 0.9889 | 0.9744 | 0.8876 | 0.9472 | 0.9600 |

On the benign-heavy Org A, balanced accuracy (0.923) exceeds raw accuracy (0.883) — the detector is
recall-oriented (recall 0.984) rather than coasting on the benign majority; PR-AUC (0.691) is the
honest imbalance-aware complement to ROC-AUC.

**Error bars (5 seeds 42–46, `baseline_seeds_results.json`).** F1 mean ± std: **Org A 0.685 ± 0.136**
(range 0.42–0.80), Org B 0.980 ± 0.010, Org C 0.974 ± 0.004, **macro 0.880 ± 0.045**. Org A is
genuinely seed-sensitive on v3 (the seed-42 point estimate 0.740 is on the favorable side of the
0.685 mean), while B/C are stable — quantifying the "hard org" claim. **On v2 the same 5-seed
baseline finds Org A stable at 0.900 ± 0.005** (macro 0.958 ± 0.002): the difficulty flip is a
dataset property, not a model defect. (Backbone, layer, and **FedAvg** experiments report 5-seed
mean ± std; only the µ-sweep / production-Flower numbers remain single-seed representative runs.)

**Graph structure attribution (GNN vs MLP, Fig 4).** Edges removed → MLP on flow features only.
Macro ΔF1 = **+0.070 on v3** (Org A +0.155 — the graph does real work on the hard org) vs **−0.008
on v2** (v2 flows are near-linearly separable). *The clearest dataset-dependent contrast in the
study.*

**Attack-type typing (10-class, Fig 5).** Federated multi-class typer vs best local typer (pooled):
macro-F1 **0.354 → 0.616 (+0.262)** on v3; every per-class uplift positive (largest: password
+0.55, scanning +0.40). **Focal loss rejected** (collapses scanning −0.57 F1). No single org can
build a full typer under attack-family specialization — federation reconstructs it.

**Dirichlet non-IID sweep.** Global F1 rises as data becomes more IID (v3: 0.717 @ α=0.1 → 0.826 @
α=1); partition geometry is seed-42 deterministic and split-independent.

**Byzantine red-team (Fig 6).** 1-of-3 label-flipping attacker over 20 rounds: attack impact pooled
F1 **0.928 → 0.585 (−0.343)** on v3. **C4 integrity verified 20/20; C4 Byzantine *detection* 0/20
by design** — the server commits only the aggregate hash, so a flipper produces a valid hash of the
poisoned aggregate. A naive cosine update-distance monitor attributes the flipper only at chance
(40 %) because, under non-IID, the genuine update-space outlier is the *honest hard Org A*.

**Byzantine detection + defense (C4-v2, implemented, `byzantine_detection_results.json`).** We
replace peer-distance with a server-side clean reference (**FLTrust**, Cao et al. 2021): trust =
ReLU(cos(client_update, reference_update)) on a clean pooled-val root. The label-flipper's cosine
collapses toward 0 (0.64→0.01) while honest clients stay >0.33, giving **100 % attribution, 0 %
false-positive rate, attacker trust 0.235 vs honest 0.508**. FLTrust's trust-weighted aggregation
also *defends*: attacked pooled F1 **0.585 → 0.894** (+0.309, near the 0.920 clean). C4-v2 thus
turns "detection 0/20 by design" into detect-and-mitigate; per-client on-chain commitment of the
trust score is the natural C4 integration.

*Attacker sweep + honest limitation:* attribution is 0.90–1.00 in **5 of 6 cases** (v3 A/B/C =
0.90/1.00/1.00, v2 B/C = 1.00), including the hard v3 Org A. The exception is **v2 attacker-A =
0.55** — v2's Org A is attack-heavy/easy, so its label-flipped update stays close to the honest
cluster (trust 0.426 vs 0.482) and reference-cosine loses discriminative power (defense still holds,
F1 0.918). Reference-cosine detection is strong when the flipper anti-aligns with the clean
reference, weak when the compromised org is already easy/attack-heavy — an honest C4-v2 boundary.

**xAI structured alerts (Fig 3).** GNNExplainer on Org A high-confidence scanning detections
attributes them to **IP host-fan-out edges + packet-volume features**, *not* classic port-entropy —
the relational structure carries the signal. 3 of 5 alerts shown in `eval/m1_cyber/figure3_alerts.md`.

## M2 — Model + xAI (C3 model)

**Backbone ablation (Table 2, `results/backbone_ablation.json`, 5 seeds, mean ± std).** Fair ranking
is **dataset-dependent:** v3 GCN 0.884 > R-GAT 0.829 > SAGE 0.813; **v2 SAGE 0.988 > GCN 0.961 >
R-GAT 0.956.** R-GAT is retained as the production model on both because its attention edge-masks
*are* the xAI mechanism — reported transparently as mean ± std, not best-of-N.

**Layer-depth ablation (Table 3, 5 seeds).** 2-layer is optimal (fair macro-F1 0.819); 3→ layers
*drop* F1 (0.808) and *collapse* flow-embedding variance (2.02 → 0.76) at ~1.6× params — the
structural signature of oversmoothing. 1-layer underfits. 0/45 runs collapsed.

**Model integrity (Day-8, `results/d8_retrain/`).** `verify_model_bugs_d8` **11/11 pass** on the
real v3 graph (6 relations + `maps_to` excluded, 87 874 params, mask discipline, weighted-CE, no
NaN/Inf, Flower round-trip exact). `retrain_check` — checkpoint reload **bit-exact**
(`logit_max_diff = 0.0`). `f1_stability` (seeds 42–44) — **0/3 collapses**, mean AUC **0.875 ± 0.012
(stable)**, but F1 is **seed-sensitive on the hard Org A** (std 0.242, range 0.18–0.65) — consistent
with the backbone finding that attention is seed-sensitive on the temporally-drifting org while
ranking (AUC) stays stable.

## M3 — Blockchain Audit (C4)

**On-chain end-to-end (`eval/m3_audit/audit_results.json`).** Local Anvil (Foundry, chain 31337),
`AuditChain.sol`: **20/20 rounds committed + `verifyRound`-True**, 20 tx hashes + on-chain
timestamps, tamper test (flipped commitment → False) **detected**, backend `onchain+signed_log`.
**Backend benchmark** (native WSL): blockchain commit 25.18 ms / verify 11.27 ms vs signed-log
0.12 / 0.96 ms — blockchain is ~210× slower to commit but the ~25 ms is negligible vs a federated
round, and it is chosen for decentralized, immutable, independently-verifiable records. Dataset-
independent.

## M4 — Federated Server / FedProx (C3 training)

**FedProx µ sweep (`eval/m4_server/`).** Dataset-optimal µ **flips**: **µ = 0.1 on v3** (global F1
0.778, best Org A 0.525) vs **µ = 1.0 on v2** (global F1 0.850, Org A 0.831 — a strong proximal
anchor stops the easy-org drift). **Communication overhead** (`eval/m4_server/communication_overhead.json`):
FedShield-CTI's SecAgg+ masking (same-size additive) plus one 32-byte on-chain commitment per round
add **+0.0156 %** bytes/round over vanilla FedAvg — the model weights dominate the wire, so the
privacy + verifiability layer is essentially free.

## M5 — Privacy / PSI (C2)

**PSI cross-org intersection (`eval/m5_privacy/results/psi_results.json`).** Real host identities:
A∩B 496, A∩C 520, B∩C 460, **426 shared by all 3** (v3). 23/23 PSI unit tests pass.
**PSI F1 effect: ΔF1 ≈ 0 (+0.0005 average, honest).** PSI is *corroboration* — set membership crosses
orgs (real) but a 1-bit corroborated-by-peer feature does not materially shift F1. A **mechanism
study** shows the cross-org value is real but realized by **K-hop subgraph extension** (payload
upper bound +0.0093, Org A +0.027), not the 1-bit encoding.

**DLG gradient-inversion defense (`privacy_metrics.json`, Table 3).** Deep Leakage from Gradients vs
the SecAgg+ masked output: reconstruction success **100 % (raw) → 0 % (SecAgg)**; recovered gradient
uncorrelated with the true one (cosine ≈ 0). **SecAgg+ defeats gradient inversion at zero accuracy
cost.**

## Headline results (for the abstract)

- Federated detection uplift **+0.19 pooled F1** over isolated local training (both datasets).
- Graph structure helps on v3 (**+0.070** GNN−MLP) but not v2 (−0.008) — dataset-dependent.
- Privacy: PSI leaks **zero topology**; SecAgg+ drops gradient-inversion **100 %→0 %**.
- Verifiability: **20/20** rounds verified on-chain, tamper detected, at **+0.0156 %** comm overhead.
- Honest negatives reported: PSI ΔF1≈0, C4 Byzantine-detection 0/20 by design, focal-loss rejected,
  centralized ≠ clean upper bound under extreme non-IID.
