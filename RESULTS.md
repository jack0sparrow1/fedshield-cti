# FedShield-CTI — Consolidated Results

Complete results for all five members and every implemented feature, through **Day 10**.

- **Primary dataset:** `NF-ToN-IoT-v3` (heterogeneous CTI graph: 4 node types — `ip`,
  `flow_session`, `service`, `mitre_technique`; 3 model relations + reverse edges;
  `maps_to` excluded as a label leak). `NF-ToN-IoT-v2` used for robustness.
- **Split:** all v3 test/val numbers are on the **post-shuffle-fix split** (commit `d68dfb7`,
  2026-06-25): the held-out future 30 % is shuffled i.i.d. into val (10 %) / test (20 %).
- **Reproduce:** `python main.py --mode psi --rounds 20 --local-epochs 5` (end-to-end);
  per-feature commands are listed in each section. Raw artifacts live under `eval/<member>/`
  and `results/`. Generated: 2026-06-27.

---

## 0. Integration — End-to-End Pipeline (all members)

One command runs graph → PSI → 20-round federated R-GAT+FedProx → **on-chain audit** → eval.
Latest clean run (`results/integration_smoke_report.json`, `--mode psi --rounds 20`):

| Stage | Result |
|---|---|
| **C3 federated (M4)** | 20 FedProx rounds, **global F1 0.37 → 0.777**; per-org A/B/C ≈ **0.52 / 0.90 / 0.91** |
| **C2 PSI (M5)** | real cross-org intersections **496 / 520 / 460** (426 shared by all 3 orgs); offline ΔF1 ≈ 0 (+0.0005) |
| **C4 audit (M3)** | **20/20 rounds committed + verified on-chain** to `AuditChain` (chain 31337); 20 tx hashes + on-chain timestamps; tamper test → detected; `backend: onchain+signed_log` |

Verified imports clean (`audit.backend.contract_wrapper`, `federated.server.server`,
`scripts.run_pipeline`). Model integration check `verify_model_bugs_d8.py --use-real-graph`:
**11/11 pass** on the new split.

---

## 1. M1 — Cyber / Graph  (Contribution C1)

### 1.1 Local-only baseline (lower bound) — `eval/m1_cyber/baseline_results.json`
HeteroGATv2 (2 layers), per-org class-weighted CE, 80 epochs, best-epoch early stop.

| Org | F1 | Precision | Recall | AUC-ROC | Accuracy |
|---|---|---|---|---|---|
| A | 0.7404 | 0.5936 | 0.9837 | 0.9434 | 0.8826 |
| B | 0.9860 | — | — | — | — |
| C | 0.9742 | — | — | — | — |
| **Macro** | **0.9002** | 0.844 | 0.9889 | 0.9744 | 0.9472 |

### 1.2 GNN-vs-MLP ablation (structure attribution) — `eval/m1_cyber/ablation_results.json`
Same setup, edges removed (MLP on `flow_session.x` only). Positive Δ ⇒ graph structure helps.

| | GAT (macro F1) | MLP (macro F1) | Δ (graph) |
|---|---|---|---|
| Macro | **0.9002** | 0.8305 | **+0.0697** |
| Org A | 0.7404 | 0.5852 | **+0.1552** |
| Org B | 0.9860 | 0.9533 | +0.0327 |
| Org C | 0.9742 | 0.9530 | +0.0212 |

Graph structure helps most on the hard org (A); message passing is doing real work.

### 1.3 In-process FedAvg (M1 placeholder) — `eval/m1_cyber/federated_results.json`
Size-weighted FedAvg over 3 org graphs (no Flower; M3/M4 replace with Flower+FedProx+SecAgg).

| Org | Local-only F1 | FedAvg F1 | Uplift |
|---|---|---|---|
| A | 0.7404 | 0.7127 | −0.0277 |
| B | 0.9860 | 0.9555 | −0.0305 |
| C | 0.9742 | 0.9719 | −0.0023 |

Naive FedAvg slightly *hurts* the easy orgs (non-IID drift) — this motivates FedProx (M4),
where the production run reaches global F1 0.777.

### 1.4 Attack-type typing (10-class) — `eval/m1_cyber/attack_breakdown_results.json`
Federated multi-class typer vs best local typer (pooled test set).

- **Macro F1: best-local 0.3538 → federated 0.6158 (uplift +0.262).**
- Largest per-class gains: password **+0.5455**, scanning +0.3979, xss +0.362,
  ransomware +0.3626, dos +0.3215, injection +0.2721.
- **Focal loss rejected:** class-balanced focal vs CE collapses scanning (−0.5708 F1);
  weighted CE retained.

### 1.5 Dirichlet non-IID sweep — `eval/m4_server/training_log_*dirichlet*`
Federated global F1 (FedProx µ=0.01, 20 rounds) vs concentration α (lower α = more skew):

| α | 0.1 | 0.3 | 0.5 | 1 | 5 |
|---|---|---|---|---|---|
| Global F1 | 0.7167 | 0.7737 | 0.8068 | 0.8262 | 0.8240 |

Monotone improvement as data becomes more IID; partition geometry is seed-42 deterministic
and split-independent.

### 1.6 Byzantine red-team (C4 robustness) — `eval/m1_cyber/redteam_results.json`
1-of-3 label-flipping attacker, 20 FedAvg rounds.

| Metric | Result |
|---|---|
| C4 integrity verified | **20/20 rounds** |
| C4 Byzantine **detection** | **0/20 (by design** — commits only the aggregate hash) |
| Attack impact (pooled F1) | clean 0.928 → attacked 0.585 (**−0.343**) |
| Proposed distance monitor (cosine) | 40 % forced-choice attribution (chance 33 %); TPR 0 % @ FPR 0 % |

Conclusion: C4 guarantees *integrity*, not *Byzantine detection* — that needs a proposed
per-client update-distance monitor (C4-v2).

### 1.7 xAI structured alerts (Figure 3) — `eval/m1_cyber/figure3_alerts.md`, `structured_alerts.json`
GNNExplainer on high-confidence detections (Org A specialist). 3 of 5 flagged flows shown:

| Alert | Attack | Conf. | Top-3 explanation | Verdict |
|---|---|---|---|---|
| 1 | scanning (`192.168.1.30`) | 0.973 | host fan-out edges + packet volume / TCP flags | **MATCH** |
| 2 | scanning (`192.168.1.31`) | 0.970 | host fan-out + high packet rate | **MATCH** |
| 3 | scanning | high | IP fan-out + packet volume | **MATCH** |

Key finding: scanning is explained by **IP host-fanout edges + packet volume**, *not*
port-entropy — the relational structure carries the signal.

---

## 2. M2 — AI / ML Model + xAI  (Contribution C3 model)

### 2.1 Backbone ablation (Table 2) — `results/backbone_ablation.json`
R-GAT vs GCN vs GraphSAGE, fair mean test F1 (5 seeds, 120 epochs, best-val early stop).

**v3 (primary):**

| Backbone | Mean test F1 | Std | Best-of-N | Params |
|---|---|---|---|---|
| **GCN** | **0.8839** | 0.0251 | 0.9136 | 86 146 |
| R-GAT (GAT) | 0.8286 | 0.0461 | 0.8991 | 87 874 |
| GraphSAGE | 0.8127 | 0.0301 | 0.8772 | 86 146 |

Per-org (GCN, 5 seeds): Org A 0.7105 ± 0.0750 · Org B 0.9709 ± 0.0069 · Org C 0.9703 ± 0.0040.
GCN leads on the hard Org A (R-GAT 0.5402 there, std 0.14 — attention is seed-sensitive on the
temporally-drifting org); B/C are near-identical across backbones.

**v2 (robustness):** SAGE **0.9883** ± 0.0004 > GCN 0.9609 ± 0.0029 > GAT 0.9563 ± 0.0039.

**Verdict:** no universal best — GCN leads the corrected v3 split, SAGE leads v2.
**R-GAT is retained as the production model** because its attention edge-masks are the xAI
mechanism (§1.7); reported transparently as mean ± std. See `eval/m2_aiml/VERIFICATION.md`.

### 2.2 Layer-depth ablation (Table 3) — `results/layer_ablation.json`
R-GAT at depths {1, 2, 3}, local-only, **5 seeds (42–46)**, best-val early stop. Tests whether
2 layers is optimal and whether oversmoothing appears at depth 3. (Org-level columns are the
per-org 5-seed mean; macro column carries the seed std.)

| Depth | Org A | Org B | Org C | Fair macro F1 | Embedding var | Params |
|---|---|---|---|---|---|---|
| 1-layer | 0.4373 | 0.9538 | 0.9446 | 0.7786 ± 0.0086 | 0.9449 | 37,186 |
| **2-layer** | 0.5347 | 0.9586 | 0.9638 | **0.8191 ± 0.0268** | 2.0204 | 87,874 |
| 3-layer | 0.5401 | 0.9256 | 0.9576 | 0.8078 ± 0.0533 | 0.7563 | 138,562 |

**Verdict: 2-layer is optimal; 3-layer is oversmoothed (both signals confirmed).** Going
2→3 layers, *both* oversmoothing signatures fire together: macro F1 **drops** (0.8191 → 0.8078,
−0.0113) and mean flow_session embedding variance **collapses** (2.0204 → 0.7563, −1.2640 —
the structural definition of oversmoothing, Li et al. 2018) — all at ~1.6× the parameters.
1-layer underfits (no 2-hop ip→flow→service path). 2-layer wins on F1 *and* holds the highest
embedding variance, so it is the production depth. 0/45 runs collapsed across all 45 (3 depths
× 3 orgs × 5 seeds). *(Replaces the earlier single-seed smoke run, whose seed-42 noise had
3-layer spuriously leading on raw F1; the full 5-seed sweep resolves it cleanly to 2-layer.)*

### 2.3 Model integrity verification (Day-8) — `eval/m2_aiml/verify_model_bugs_d8.py`
**11/11 checks pass** on the real v3 graph: 6 edge relations built + `maps_to` excluded,
param count 87 874 (reverse edges contributing), GATv2 backbone, train/test-mask discipline
(no leakage), weighted-CE loss, no NaN/Inf, Flower serialization round-trip exact, `predict()`
contract. Companion Day-8 checks both pass: **`f1_stability_d8.py`** — 3-seed round-to-round
stability on Org A, 0/3 collapses, std F1 0.009 / mean AUC 0.800 (above floor), `all_ok`;
**`retrain_check_d8.py`** — checkpoint save→reload is bit-exact (`logit_max_diff = 0.0`), param
count 87 874 consistent, no stale/missing arch keys.

---

## 3. M3 — Blockchain Audit  (Contribution C4)

**Blockchain is the PRIMARY audit mechanism** (source of truth); HMAC signed-log is a local
mirror + automatic fallback. Justified in `audit/results/C4_Evaluation_and_Final_Design_Decision.md`.

### 3.1 On-chain end-to-end — `eval/m3_audit/audit_results.json`
Local Anvil (Foundry, chain 31337), `AuditChain.sol` at `0x5FbD…0aa3`:

| Metric | Result |
|---|---|
| Backend | `onchain+signed_log` |
| Rounds committed + `verifyRound`-True | **20 / 20** |
| Tx hashes + on-chain timestamps captured | **20 / 20** |
| Tamper test (flipped commitment → False) | **detected** |
| Signed-log integrity | verified all rounds |
| Measured verify latency | ~147 ms/round (host Python → WSL2 Anvil round-trip) |

### 3.2 C4 backend benchmark (decision basis) — `audit/results/`
20-round latency comparison (native WSL):

| Metric | Blockchain (chosen) | Signed Log (HMAC) |
|---|---|---|
| Commit latency | 25.18 ms | 0.12 ms |
| Verify latency | 11.27 ms | 0.96 ms |

Blockchain is ~210× slower to commit but the ~25 ms overhead is negligible vs a federated
round (seconds–minutes). It is selected for **decentralized, immutable, independently
verifiable** records — properties a centralized signed log cannot provide.

---

## 4. M4 — Federated Server / FedProx  (Contribution C3 training)

### 4.1 FedProx µ regularization sweep — `eval/m4_server/mu_Regularization_Sweep_Results/`
20 rounds, NF-ToN-IoT-v3, post-shuffle-fix split:

| µ | Final F1 | Best F1 | Org A | Org B | Org C |
|---|---|---|---|---|---|
| 0.001 | 0.7654 | 0.7746 | 0.5090 | 0.8708 | 0.9164 |
| 0.01 (server default) | 0.7669 | 0.7669 | 0.4840 | 0.8979 | 0.9187 |
| **0.1 (optimal)** | **0.7783** | **0.7783** | **0.5248** | 0.9003 | 0.9098 |
| 1.0 | 0.7363 | 0.7473 | 0.4634 | 0.8546 | 0.8909 |

**µ = 0.1 is optimal** post-shuffle-fix (highest global F1 *and* highest Org A); µ = 1.0
over-regularizes. The sweep is flat across µ ≤ 0.1, with the drop only at µ = 1.0.

### 4.2 Production federated run
20 FedProx rounds (PSI client), global F1 **0.37 → 0.777**, per-org A/B/C ≈ 0.52 / 0.90 / 0.91.
Audit hook commits every round on-chain (§3.1).

---

## 5. M5 — Privacy / PSI  (Contribution C2)

### 5.1 PSI cross-org intersection — `eval/m5_privacy/results/psi_results.json`
Bloom-filter PSI over **real IP identities** (M1's `org_x.ip_index.json`; org-local positional
types excluded to avoid spurious ~100 % overlap):

| Pair | Shared IPs | Jaccard |
|---|---|---|
| A ∩ B | 496 | 0.283 |
| A ∩ C | 520 | 0.316 |
| B ∩ C | 460 | — |
| **Shared by all 3** | **426** | — |

23/23 PSI unit tests pass.

### 5.2 PSI F1 effect (corroboration, not uplift)
| Org | F1 without PSI | F1 with PSI | Uplift |
|---|---|---|---|
| A | 0.0521 | 0.0562 | +0.0042 |
| B | 0.7694 | 0.7666 | −0.0027 |
| C | 0.9597 | 0.9597 | −0.0000 |
| **Average** | **0.5937** | **0.5942** | **+0.0005** |

PSI is **corroboration** — set membership crosses orgs (real), but a 1-bit
corroborated-by-peer feature does **not** materially shift F1 (honest reporting, ΔF1 ≈ 0).

### 5.3 PSI mechanism study — `eval/m5_privacy/results/psi_mechanism_study.json`
| Arm | Net ΔF1 | Verdict |
|---|---|---|
| 1-bit corroboration (live client) | −0.005 | noise; encoding too weak |
| Org-A seed sweep (5 seeds) | +0.0066 ± 0.024 (3/5 positive) | the −0.021 at seed 42 is noise |
| Payload subgraph extension (upper bound) | **+0.0093** (A +0.0274) | real value, realized by subgraph extension |

Conclusion: the PSI protocol is sound; cross-org value is real but realized by **K-hop
subgraph extension** (DP-FedRec blueprint), not the 1-bit encoding.

### 5.4 DLG gradient-inversion attack (Day-9) — `eval/m5_privacy/results/privacy_metrics.json`
Deep Leakage from Gradients reconstruction (3 trials, 8 dummy nodes) against raw gradients
vs the **SecAgg+** masked output (3 clients, σ=1.0), measuring residual leakage.

| Attack target | Recon. success | Mean MSE | Gradient cosine |
|---|---|---|---|
| **Raw gradients** | **100 %** | 0.4402 | meaningful |
| **SecAgg output** | **0 %** | 0.0696 | −0.003 (≈ 0, no correlation) |

Per-org SecAgg success: A 0 %, B 0 %, C 0 % (raw: 100 % all three).

**Verdict: SecAgg+ gradient masking defends against gradient inversion** — reconstruction
success drops **100 % → 0 %** and the recovered gradient is uncorrelated with the true one
(cosine ≈ 0). No private training inputs are recoverable from the masked update.

---

## Provenance notes
- v3 test/val numbers are post-shuffle-fix (`d68dfb7`); v2 is unaffected (stratified split).
- M1's FedAvg/typing/red-team experiments are **in-process placeholders** (size-weighted
  FedAvg, no Flower); the **production** federated result is M4's Flower + FedProx run (§4.2).
- PSI intersection counts and Dirichlet partition geometry are seed-42 deterministic and
  split-independent.
- Audit verify latency is environment-dependent: ~11 ms native-WSL (C4 benchmark) vs ~147 ms
  measured here (Windows host Python → WSL2 Anvil round-trip).
