# FedShield-CTI — Results on NF-ToN-IoT-v3 (PRIMARY dataset)

Complete results for all five members and every implemented feature on the **primary**
dataset, **NF-ToN-IoT-v3**. The matched v2 counterpart (used for comparison against existing
research papers) lives in **`RESULTS-v2.md`**; **`RESULTS.md`** is the top-level index.

- **Dataset:** `NF-ToN-IoT-v3` — heterogeneous CTI graph: 4 node types (`ip`, `flow_session`,
  `service`, `mitre_technique`); 3 model relations + reverse edges; `maps_to` excluded as a
  label leak. 46 flow features.
- **Split:** all v3 test/val numbers are on the **post-shuffle-fix split** (commit `d68dfb7`,
  2026-06-25): the held-out future 30 % is shuffled i.i.d. into val (10 %) / test (20 %).
- **Non-IID org split:** `attack_family` — A: DoS/Scanning · B: DDoS/Backdoor/MITM ·
  C: XSS/Injection/Password/Ransomware. **Org A is the hard org** (≈83 % benign, temporally
  drifting) and drives the headline numbers.
- **Reproduce:** `python main.py --mode psi --rounds 20 --local-epochs 5` (end-to-end);
  per-feature commands are in each section. Raw artifacts live under `eval/<member>/` and
  `results/`. Generated: 2026-06-27.

---

## Main comparison — Table 1 (`eval/full_comparison_table.md`)

The federated-learning ladder on binary detection F1. **Block A** is the same-harness,
directly-comparable in-process eval (Local, FedAvg, Centralized share `evaluate()`/masks);
**pooled** = one model scored over the union of all 3 org test sets. **Block B** is the live
production system (different eval protocol, reported separately).

| Setting | Org A | Org B | Org C | Macro | Pooled |
|---|---|---|---|---|---|
| Local-only (lower bound) | 0.7404 | 0.9860 | 0.9742 | 0.9002 | 0.7258 (mean-local) |
| FedAvg (in-process) | 0.7127 | 0.9555 | 0.9719 | 0.8800 | **0.9181** |
| Centralized (pooled ref.) | 0.0694 | 0.9516 | 0.9647 | 0.6619 | 0.8627 |

- **Federation uplift** (FedAvg − mean-local, pooled): **+0.1923**
- Centralized − mean-local (pooled): **+0.1369** (pooling data beats isolated local training)
- Centralized − FedAvg (pooled): **−0.0554**
- FedAvg over **5 seeds (42–46)**: pooled **0.9187 ± 0.0161**, Org A **0.711 ± 0.059** (the row
  above is the seed-42 point estimate; §1.3 has the full error-bar table). Org A tightens vs its
  local-only 0.685 ± 0.136 — federation lifts *and* stabilizes the hard org.

**Centralized is a pooled reference, not a clean upper bound (honest finding).** Trained on a 1/3
stratified subsample of the pooled, **globally-normalized** graph (the full 826k-flow graph OOMs
full-batch on 16 GB), one model / pooled class-weighted CE. It beats mean-local (data pooling
helps) but sits *below* FedAvg because a single global decision threshold cannot serve Org A's
benign-heavy regime and B/C's attack-heavy regime at once — **Org A collapses (F1 0.07)**.
FedAvg's per-client class-adaptive weighting, baked into its average, avoids this. Honest ladder:
**mean-local < centralized < FedAvg** — evidence *for* federation, not a mis-tuned baseline. (v2
shows the same effect on a different org — `RESULTS-v2.md`.) Raw: `eval/m1_cyber/centralized_results.json`.

**Block B — production FedShield-CTI** (live Flower + FedProx + SecAgg+ + on-chain): global F1
**0.777** (µ=0.1 optimal), per-org A/B/C ≈ 0.52 / 0.90 / 0.91; 20/20 rounds verified on-chain;
**+0.0156 %** communication overhead vs FedAvg (§4.3). Its live global-F1 uses a different eval
protocol than Block A's pooled-union F1 and is not directly comparable.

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
Full-metric breakdown for the **representative seed-42 run** (5-seed mean ± std below):

| Org | F1 | Precision | Recall | AUC-ROC | PR-AUC | Accuracy | Balanced Acc |
|---|---|---|---|---|---|---|---|
| A | 0.7404 | 0.5936 | 0.9837 | 0.9434 | 0.6909 | 0.8826 | 0.9228 |
| B | 0.9860 | 0.9886 | 0.9834 | 0.9987 | 0.9981 | 0.9867 | 0.9866 |
| C | 0.9742 | 0.9499 | 0.9998 | 0.9810 | 0.9739 | 0.9721 | 0.9706 |
| **Macro** | **0.9002** | 0.8440 | 0.9889 | 0.9744 | 0.8876 | 0.9472 | 0.9600 |

**Imbalance-aware metrics.** **Balanced accuracy** (mean per-class recall) and **PR-AUC**
(average precision) are reported alongside raw accuracy because Org A is ~83 % benign. On
Org A, balanced accuracy (**0.9228**) is *higher* than raw accuracy (0.8826) — the detector's
strong attack-recall (0.984) lifts the mean-per-class score above the benign-weighted raw
accuracy — while PR-AUC (0.6909) is the honest imbalance-aware complement to ROC-AUC (0.9434).
So the headline detector is recall-oriented on the hard org, not merely coasting on the benign
majority. (Metrics from `baseline_eval.evaluate`; the binary detector's `macro_avg` is an
average across the 3 orgs, not across classes.)

**Confusion matrix, detection rate & false-alarm rate (seed 42).** IDS papers report raw TP/TN/FP/FN,
detection rate (DR = recall = TP/(TP+FN)) and false-alarm rate (FAR = FP/(FP+TN)); `evaluate()` now
emits `confusion_matrix` + `false_alarm_rate` natively. Per-org test set (attack = positive):

| Org | TP | FN | FP | TN | Detection rate | False-alarm rate |
|---|---|---|---|---|---|---|
| A (hard) | 9 224 | 153 | 6 315 | 39 399 | **98.37 %** | 13.81 % |
| B | 25 735 | 435 | 296 | 28 625 | 98.34 % | **1.02 %** |
| C | 28 961 | 7 | 1 528 | 24 594 | **99.98 %** | 5.85 % |

The detector is **recall-first**: it catches ≥98 % of attacks in every org, and the precision/FAR
cost concentrates on the benign-heavy hard Org A (FAR 13.8 % — the 83 %-benign regime makes each
false positive cheap in F1 but visible in FAR). B/C keep FAR ≤ 5.9 %.

**5-seed error bars (`baseline_seeds_results.json`, seeds 42–46).** The table above is one
representative seed; over 5 seeds the honest spread is:

| Org | F1 (mean ± std) | Balanced Acc | PR-AUC |
|---|---|---|---|
| A | **0.685 ± 0.136** | 0.867 ± 0.089 | 0.677 ± 0.064 |
| B | 0.980 ± 0.010 | 0.981 ± 0.009 | 0.996 ± 0.002 |
| C | 0.974 ± 0.004 | 0.970 ± 0.005 | 0.949 ± 0.027 |
| **Macro** | **0.880 ± 0.045** | 0.939 ± 0.029 | 0.874 ± 0.022 |

**Org A is genuinely seed-sensitive** — its F1 spans **0.42–0.80** across seeds (per-seed
0.740/0.739/0.728/0.801/0.419), so seed 42's 0.740 sits on the *favorable* side of the 0.685 mean;
Orgs B and C are stable (std ≤ 0.01). This matches the model-integrity finding (§2.3: Org A F1 std
0.24 with stable AUC) and the seed-sensitive attention in the backbone ablation (§2.1). Read the
seed-42 point estimates above and in Table 1 with this Org-A variance in mind. (On v2 the same
5-seed baseline finds Org A **stable** at 0.900 ± 0.005 — the difficulty flip, `RESULTS-v2.md` §1.1.)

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

**5-seed error bars (`federated_seeds_results.json`, seeds 42–46).** The single-seed table above
is one representative run; over 5 seeds the FedAvg spread is:

| Split | FedAvg F1 (mean ± std) | AUC-ROC (mean ± std) |
|---|---|---|
| **Pooled** | **0.9187 ± 0.0161** | 0.9717 ± 0.0025 |
| Org A (hard org) | 0.7109 ± 0.0588 | 0.8979 ± 0.0235 |
| Org B | 0.9545 ± 0.0032 | 0.9881 ± 0.0010 |
| Org C | 0.9761 ± 0.0010 | 0.9787 ± 0.0018 |

**Federation stabilizes the hard org.** Org A's local-only baseline is **0.685 ± 0.136** (§1.1,
range 0.42–0.80); under FedAvg it rises to **0.711 ± 0.059** — the std is more than halved (0.136
→ 0.059) while the mean improves, so participating in the federation both lifts *and* de-risks the
seed-sensitive org. The pooled **0.9187 ± 0.0161** confirms the headline FedAvg 0.918 is not a
lucky-seed artifact. B and C are tight (std ≤ 0.003) as expected. (v2 counterpart: `RESULTS-v2.md`
§1.3 — Org A stable at 0.899 ± 0.003, pooled 0.947 ± 0.002.)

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

Conclusion: C4 guarantees *integrity*, not *Byzantine detection*. The naive distance monitor
fails because, under the non-IID split, the update-space outlier is the **honest** hard Org A —
so detection needs a server-side reference, not a peer comparison (§1.6b).

### 1.6b Byzantine DETECTION + defense (C4-v2, **implemented**) — `eval/m1_cyber/byzantine_detection_results.json`
**FLTrust** (Cao et al. 2021) turns the red-team's "0/20 by design" into a working detector +
mitigation. The coordinator holds a small **clean root** (the clean pooled-val split); each round
it computes a reference update and scores each client by **trust = ReLU(cos(update, reference))**.
A label-flipper's update anti-aligns with the reference, so its cosine **collapses toward 0**
(0.64 → 0.01 over rounds) while honest clients — even Org A — stay well above (>0.33).

| Metric (attacker = Org B, 20 rounds) | Naive peer-distance (§1.6) | **FLTrust (implemented)** |
|---|---|---|
| Attribution (argmin == attacker) | 40–60 % (≈ chance 33 %) | **100 %** |
| Detection TPR @ abs-cosine 0.2 | — | 65 % |
| False-positive rate (honest flagged) | ~55 % (peer, non-IID) | **0 %** |
| Attacker trust vs honest trust | — | **0.235 vs 0.508** |

**FLTrust also DEFENDS** — its trust-weighted, norm-normalized aggregation down-weights the
flipper, recovering attacked pooled test F1 from **0.585 (vanilla FedAvg) → 0.894 (FLTrust)**, a
**+0.309** recovery toward the 0.920 clean baseline (per-org A/B/C 0.70/0.92/0.95). So C4-v2
identifies the label-flipper every round with **zero** false positives *and* restores almost all
the F1 the attack destroyed. Per-client on-chain commitment of the trust score is the natural C4
integration.

**Attacker robustness (which org is Byzantine).** Detection is not specific to Org B — full v3 sweep
(`byzantine_detection_results_attacker{A,C}.json`):

| Attacker | Attribution | FPR | Attacker vs honest trust | FLTrust pooled F1 | Naive peer |
|---|---|---|---|---|---|
| Org A (hard org) | 0.90 | 0.05 | 0.315 vs 0.496 | 0.873 | 0.75 |
| Org B (headline) | 1.00 | 0.00 | 0.235 vs 0.508 | 0.894 | 0.60 |
| Org C | 1.00 | 0.05 | 0.214 vs 0.517 | 0.866 | 0.60 |

Detection holds across **all three** v3 attackers — including the hard, seed-sensitive **Org A
(0.90)**, the case that most fools the peer-distance monitor (label-flipping drives even A's cosine
below the honest cluster; A is caught and down-weighted, its own F1 collapsing while B/C stay ~0.96).
See `RESULTS-v2.md` §1.6b for the v2 sweep — where **attacker-A is a genuine weak spot (honest)**.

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

| Backbone | Mean test F1 | Std | Best-of-N | Params |
|---|---|---|---|---|
| **GCN** | **0.8839** | 0.0251 | 0.9136 | 86 146 |
| R-GAT (GAT) | 0.8286 | 0.0461 | 0.8991 | 87 874 |
| GraphSAGE | 0.8127 | 0.0301 | 0.8772 | 86 146 |

Per-org (GCN, 5 seeds): Org A 0.7105 ± 0.0750 · Org B 0.9709 ± 0.0069 · Org C 0.9703 ± 0.0040.
GCN leads on the hard Org A (R-GAT 0.5402 there, std 0.14 — attention is seed-sensitive on the
temporally-drifting org); B/C are near-identical across backbones.

**Verdict:** GCN leads the corrected v3 split (the v2 ranking flips to SAGE — see `RESULTS-v2.md`).
**R-GAT is retained as the production model** because its attention edge-masks are the xAI
mechanism (§1.7); reported transparently as mean ± std. See `eval/m2_aiml/VERIFICATION.md`.

### 2.2 Layer-depth ablation (Table 3) — `results/layer_ablation.json`
R-GAT at depths {1, 2, 3}, local-only, **5 seeds (42–46)**, best-val early stop.

| Depth | Org A | Org B | Org C | Fair macro F1 | Embedding var | Params |
|---|---|---|---|---|---|---|
| 1-layer | 0.4373 | 0.9538 | 0.9446 | 0.7786 ± 0.0086 | 0.9449 | 37,186 |
| **2-layer** | 0.5347 | 0.9586 | 0.9638 | **0.8191 ± 0.0268** | 2.0204 | 87,874 |
| 3-layer | 0.5401 | 0.9256 | 0.9576 | 0.8078 ± 0.0533 | 0.7563 | 138,562 |

**Verdict: 2-layer is optimal; 3-layer is oversmoothed.** Going 2→3 layers, macro F1 **drops**
(0.8191 → 0.8078) and mean flow_session embedding variance **collapses** (2.0204 → 0.7563 — the
structural definition of oversmoothing, Li et al. 2018) at ~1.6× the parameters. 1-layer
underfits. 0/45 runs collapsed (3 depths × 3 orgs × 5 seeds).

### 2.3 Model integrity verification (Day-8) — `eval/m2_aiml/verify_model_bugs_d8.py`
**11/11 checks pass** on the real v3 graph (`results/d8_retrain/verify_model_bugs_d8.json`):
6 edge relations built + `maps_to` excluded, param count 87 874, GATv2 backbone,
train/test-mask discipline (no leakage), weighted-CE loss, no NaN/Inf, Flower serialization
round-trip exact, `predict()` contract. Companion checks (JSONs under `results/d8_retrain/`):
**`f1_stability_d8.py`** (seeds 42–44) — **0/3 collapses**, mean AUC **0.875 ± 0.012** (stable
ranking), but F1 is **seed-sensitive on the hard Org A**: mean F1 0.384, **std F1 0.242**
(range 0.18–0.65), *exceeding* the 0.15 ceiling — consistent with §2.1 (attention is seed-sensitive
on the temporally-drifting Org A; AUC stays stable, so ranking quality holds even as the F1
operating point moves). **`retrain_check_d8.py`** — checkpoint save→reload **bit-exact**
(`logit_max_diff = 0.0`, param count consistent 87 874).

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
round. It is selected for **decentralized, immutable, independently verifiable** records.
(Latency is dataset-independent; the same benchmark applies to v2.)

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
over-regularizes.

### 4.2 Production federated run
20 FedProx rounds (PSI client), global F1 **0.37 → 0.777**, per-org A/B/C ≈ 0.52 / 0.90 / 0.91.
Audit hook commits every round on-chain (§3.1).

### 4.3 Communication overhead — `eval/m4_server/communication_overhead.json`
Per-round bytes on the wire vs a vanilla FedAvg baseline (production R-GAT, **87,874** float32
params; 3 clients × 20 rounds). FedProx adds only a scalar µ (computed locally); SecAgg+ masks
are same-size additive; the C4 audit commits one 32-byte SHA-256 per round.

| Scheme | Per round | Overhead vs FedAvg |
|---|---|---|
| FedAvg (baseline) | 2.011 MB | — |
| FedProx (µ scalar only) | 2.011 MB | +0.0000% |
| **FedShield-CTI (SecAgg+ + on-chain)** | 2.012 MB | **+0.0156%** |

The model weights dominate the wire, so FedShield-CTI's privacy + verifiability layer adds a
**negligible +0.0156%** over vanilla FedAvg — the security guarantees are essentially free on
the wire. (Dataset-independent; on v2 it is +0.0156% at 2.000 MB/round.)

---

## 5. M5 — Privacy / PSI  (Contribution C2)

### 5.1 PSI cross-org intersection — `eval/m5_privacy/results/psi_results.json`
Bloom-filter PSI over **real IP identities** (org-local positional types excluded):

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

PSI is **corroboration** — set membership crosses orgs (real), but a 1-bit corroborated-by-peer
feature does **not** materially shift F1 (honest reporting, ΔF1 ≈ 0).

### 5.3 PSI mechanism study — `eval/m5_privacy/results/psi_mechanism_study.json`
| Arm | Net ΔF1 | Verdict |
|---|---|---|
| 1-bit corroboration (live client) | −0.005 | noise; encoding too weak |
| Org-A seed sweep (5 seeds) | +0.0066 ± 0.024 (3/5 positive) | the −0.021 at seed 42 is noise |
| Payload subgraph extension (upper bound) | **+0.0093** (A +0.0274) | real value, realized by subgraph extension |

Conclusion: cross-org value is real but realized by **K-hop subgraph extension** (DP-FedRec
blueprint), not the 1-bit encoding.

### 5.4 DLG gradient-inversion attack (Day-9) — `eval/m5_privacy/results/privacy_metrics.json`
Deep Leakage from Gradients (3 trials, 8 dummy nodes) vs the **SecAgg+** masked output:

| Attack target | Recon. success | Mean MSE | Gradient cosine |
|---|---|---|---|
| **Raw gradients** | **100 %** | 0.4402 | meaningful |
| **SecAgg output** | **0 %** | 0.0696 | −0.003 (≈ 0, no correlation) |

**Verdict: SecAgg+ gradient masking defends against gradient inversion** — reconstruction success
drops **100 % → 0 %**, recovered gradient uncorrelated with the true one (cosine ≈ 0).

---

## Provenance notes
- v3 test/val numbers are post-shuffle-fix (`d68dfb7`).
- M1's FedAvg/typing/red-team experiments are **in-process placeholders** (size-weighted
  FedAvg, no Flower); the **production** federated result is M4's Flower + FedProx run (§4.2).
- PSI intersection counts and Dirichlet partition geometry are seed-42 deterministic and
  split-independent.
- Audit verify latency is environment-dependent: ~11 ms native-WSL vs ~147 ms host→WSL2.
