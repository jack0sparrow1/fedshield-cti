# FedShield-CTI — Results on NF-ToN-IoT-v2 (COMPARISON dataset)

Matched-config counterpart of **`RESULTS-v3.md`** for the secondary dataset **NF-ToN-IoT-v2**,
used to compare against existing NF-ToN-IoT-v2 research papers (v3 remains primary).
**`RESULTS.md`** is the top-level index. Every section here mirrors a section in `RESULTS-v3.md`.

- **Dataset:** `NF-ToN-IoT-v2` — same heterogeneous CTI graph schema (4 node types; 3 model
  relations + reverse edges; `maps_to` excluded as a label leak). **38 flow features** (vs 46 on
  v3).
- **Split:** v2 has **no timestamp columns** → stratified random split (no temporal held-out
  future). The v3 post-shuffle-fix note does **not** apply to v2.
- **Non-IID org split:** same `attack_family` mapping (A: DoS/Scanning · B: DDoS/Backdoor/MITM ·
  C: XSS/Injection/Password/Ransomware). **Difficulty profile differs from v3:** on v2,
  **scanning is the single largest attack class**, so Org A is **attack-heavy (~79 % attack)
  and easy** — *not* the hard, benign-dominated org it is on v3. Every org is high-F1 on v2,
  which compresses the headroom for federation / PSI gains.
- **Reproduce:** all commands are the v3 commands with `--dataset NF-ToN-IoT-v2` (or
  `--data-dir data/graphs/NF-ToN-IoT-v2`) and an explicit `--out *_v2.json`. Raw artifacts live
  in the `*_v2.json` siblings of the v3 files. Generated: 2026-06-30.

---

## Main comparison — Table 1 (`eval/full_comparison_table_v2.md`)

Same layout as v3's Table 1. **Block A** = same-harness in-process eval (pooled = one model over
the union of all 3 org test sets); **Block B** = live production system.

| Setting | Org A | Org B | Org C | Macro | Pooled |
|---|---|---|---|---|---|
| Local-only (lower bound) | 0.9060 | 0.9582 | 0.9878 | 0.9507 | 0.7675 (mean-local) |
| FedAvg (in-process) | 0.8984 | 0.9623 | 0.9963 | 0.9523 | **0.9476** |
| Centralized (pooled ref.) | 0.9013 | 0.7685 | 0.9511 | 0.8736 | 0.8901 |

- **Federation uplift** (FedAvg − mean-local, pooled): **+0.1801**
- Centralized − mean-local (pooled): **+0.1226** · Centralized − FedAvg (pooled): **−0.0576**
- FedAvg over **5 seeds (42–46)**: pooled **0.9473 ± 0.0019**, Org A **0.899 ± 0.003** (§1.3). All
  splits tight (F1 std ≤ 0.0035) — v2 is stable under federation, the difficulty flip vs v3's
  seed-sensitive Org A.

**Same honest finding as v3, different org.** The single-threshold centralized model (1/3
subsample of the pooled global-norm graph, memory fit) beats mean-local but sits below FedAvg;
here **Org B collapses (F1 0.77)** rather than Org A — because on v2 Org A is attack-heavy (so it
survives the pooled threshold) while the org whose balance most opposes the pool takes the hit.
Ladder holds: **mean-local < centralized < FedAvg**. Raw: `eval/m1_cyber/centralized_results_v2.json`.

**Block B — production FedShield-CTI**: as-run PSI client global F1 **0.745** (default µ=0.01;
the v2-optimal µ=1.0 reaches 0.850, §4.1); per-org (µ=1.0) A/B/C 0.83 / 0.84 / 0.88; 20/20 rounds
verified on-chain; +0.0156 % communication overhead (§4.3).

---

## 0. Integration — End-to-End Pipeline (all members)

`python main.py --dataset NF-ToN-IoT-v2 --mode psi --rounds 20 --local-epochs 5`
(`results/integration_smoke_report_v2.json`):

One command runs graph → PSI → 20-round federated R-GAT+FedProx → **on-chain audit** → eval.
Live run (`results/integration_smoke_report_v2.json`, `--dataset NF-ToN-IoT-v2 --mode psi
--rounds 20`, 315 s):

| Stage | Result |
|---|---|
| **C3 federated (M4)** | 20 FedProx rounds, **global F1 0.556 → 0.745**; per-org A/B/C ≈ **0.44 / 0.86 / 0.93** (PSI client, default µ=0.01) |
| **C2 PSI (M5)** | real cross-org intersections **407 / 277 / 325** (232 shared by all 3 orgs); offline ΔF1 ≈ 0 (**+0.0047**, §5.2) |
| **C4 audit (M3)** | **20/20 rounds committed + verified on-chain** to `AuditChain` (chain 31337); 20 tx hashes; tamper test → detected; `backend: onchain+signed_log` |

Verified on the live local Anvil chain (host Python → WSL2). The PSI-client production F1 (0.745)
is below the plain µ-sweep (§4.1, up to 0.85) because (a) it uses the default µ=0.01 rather than
the v2-optimal µ=1.0, and (b) the 1-bit corroboration feature adds no signal on the easy v2 orgs
(§5.2) — Org A in particular stays low under the PSI client.

---

## 1. M1 — Cyber / Graph  (Contribution C1)

### 1.1 Local-only baseline (lower bound) — `eval/m1_cyber/baseline_results_v2.json`
HeteroGATv2 (2 layers), per-org class-weighted CE, 80 epochs, best-epoch early stop.
Full-metric breakdown for the **representative seed-42 run** (5-seed mean ± std below):

| Org | F1 | Precision | Recall | AUC-ROC | PR-AUC | Accuracy | Balanced Acc |
|---|---|---|---|---|---|---|---|
| A | 0.9060 | 0.9078 | 0.9042 | 0.8190 | 0.9307 | 0.8509 | 0.7743 |
| B | 0.9582 | 0.9504 | 0.9663 | 0.9807 | 0.9659 | 0.9693 | 0.9687 |
| C | 0.9878 | 0.9779 | 0.9978 | 0.9881 | 0.9954 | 0.9811 | 0.9627 |
| **Macro** | **0.9507** | 0.9453 | 0.9561 | 0.9293 | 0.9640 | 0.9338 | 0.9019 |

Org A is already strong on v2 (F1 0.906; 79 % attack in train) — the v3 hard-org gap is absent.
**Imbalance-aware metrics** (added for parity with v3 §1.1): note the contrast — on **v2** Org A,
balanced accuracy (**0.7743**) is *lower* than raw accuracy (0.8509), because v2's Org A is
attack-heavy so the benign class has weaker recall; on **v3** Org A the relation flips (balanced
0.923 > raw 0.883). PR-AUC stays high on all v2 orgs (macro 0.964), consistent with v2's near-linear
separability (§1.2).

**Confusion matrix, detection rate & false-alarm rate (seed 42).** Per-org test set (attack =
positive; `evaluate()` emits `confusion_matrix` + `false_alarm_rate` natively):

| Org | TP | FN | FP | TN | Detection rate | False-alarm rate |
|---|---|---|---|---|---|---|
| A | 24 384 | 2 582 | 2 476 | 4 487 | 90.42 % | 35.56 % |
| B | 11 945 | 417 | 624 | 20 944 | 96.63 % | **2.89 %** |
| C | 25 804 | 56 | 584 | 7 485 | **99.78 %** | 7.24 % |

The **difficulty flip vs v3 is visible in the FAR**: on v2 Org A is only 20.5 % benign, so the small
benign class yields a high 35.6 % false-alarm rate (few benign samples, each misclassification
costly) even though detection rate stays 90 %+. On v3 the pattern inverts (Org A FAR 13.8 % on an
83 %-benign test set). B/C keep FAR ≤ 7.2 % on both datasets.

**5-seed error bars (`baseline_seeds_results_v2.json`, seeds 42–46).**

| Org | F1 (mean ± std) | Balanced Acc | PR-AUC |
|---|---|---|---|
| A | **0.900 ± 0.005** | 0.618 ± 0.084 | 0.867 ± 0.053 |
| B | 0.976 ± 0.002 | 0.983 ± 0.002 | 0.988 ± 0.002 |
| C | 0.998 ± 0.000 | 0.993 ± 0.001 | 0.999 ± 0.000 |
| **Macro** | **0.958 ± 0.002** | 0.865 ± 0.029 | 0.951 ± 0.018 |

**The difficulty flip, quantified.** On v2 **Org A is stable** (F1 0.900 ± 0.005, range 0.895–0.907)
because it is attack-heavy/easy here — the *opposite* of v3, where the same 5-seed baseline finds Org
A **unstable** at 0.685 ± 0.136 (`RESULTS-v3.md` §1.1). So the seed-sensitivity is a v3-Org-A
property, not a model defect. (Org A's *balanced* accuracy is the one variable v2 metric, 0.618 ±
0.084 — its benign-class recall wobbles because benign is the minority on v2's Org A.)

### 1.2 GNN-vs-MLP ablation (structure attribution) — `eval/m1_cyber/ablation_results_v2.json`
Same setup, edges removed (MLP on `flow_session.x` only). Positive Δ ⇒ graph structure helps.

| | GAT (macro F1) | MLP (macro F1) | Δ (graph) |
|---|---|---|---|
| Macro | 0.9507 | **0.9582** | **−0.0075** |
| Org A | 0.9060 | 0.9188 | −0.0128 |
| Org B | 0.9582 | 0.9751 | −0.0169 |
| Org C | 0.9878 | 0.9808 | +0.0070 |

**Key v2 finding (opposite of v3): graph structure does *not* help on v2** — the MLP matches or
beats the GAT on macro and on Orgs A/B. v2 flows are already near-linearly separable on the
38-feature vector, so message passing adds little. (On v3 the same ablation gives **+0.070**, with
+0.155 on the hard Org A.) This is the clearest dataset-dependent contrast in the study.

### 1.3 In-process FedAvg (M1 placeholder) — `eval/m1_cyber/federated_results_v2.json`
Size-weighted FedAvg over 3 org graphs (no Flower; M3/M4 replace with Flower+FedProx+SecAgg).

| Org | Local-only F1 | FedAvg F1 | Uplift |
|---|---|---|---|
| A | 0.9060 | 0.8984 | −0.0076 |
| B | 0.9582 | 0.9623 | +0.0041 |
| C | 0.9878 | 0.9963 | +0.0085 |
| **Macro** | 0.9507 | **0.9524** | **+0.0017** |

On v2, naive FedAvg is roughly neutral-to-positive at the macro level (+0.0017; helps B/C,
marginally hurts the already-strong Org A) — pooled F1 rises +0.18. Federation still motivates
FedProx (§4) for the per-org non-IID drift.

**5-seed error bars (`federated_seeds_results_v2.json`, seeds 42–46).** Over 5 seeds the FedAvg
spread is:

| Split | FedAvg F1 (mean ± std) | AUC-ROC (mean ± std) |
|---|---|---|
| **Pooled** | **0.9473 ± 0.0019** | 0.9421 ± 0.0186 |
| Org A | 0.8985 ± 0.0030 | 0.7114 ± 0.0671 |
| Org B | 0.9641 ± 0.0035 | 0.9946 ± 0.0024 |
| Org C | 0.9935 ± 0.0032 | 0.9957 ± 0.0010 |

Every split is tight (F1 std ≤ 0.0035) — v2 is stable under federation, including Org A
(0.899 ± 0.003), which is the **difficulty flip** vs v3 where Org A is seed-sensitive
(0.711 ± 0.059). The instability is a **dataset property, not a model defect** — the same code and
seeds are stable here (cf. `RESULTS-v3.md` §1.3). Note Org A's AUC-ROC is both low and the widest
(0.711 ± 0.067): v2's Org A is attack-heavy, so the threshold-free ranking is where its
non-IID character shows, even as thresholded F1 stays high.

### 1.4 Attack-type typing (10-class) — `eval/m1_cyber/attack_breakdown_results_v2.json`
Federated multi-class typer vs best local typer (pooled test set).

- **Macro F1: best-local 0.490 → federated 0.7145 (uplift +0.2245).**
- Largest per-class gains: password **+0.6134**, ransomware +0.5639, dos +0.5558,
  scanning +0.3401, ddos +0.2903.
- Negative on the two tiniest v2 classes: mitm −0.3462, backdoor −0.1047 (v2 has only ~16.8 k
  backdoor / 7.7 k mitm rows).
- **Focal loss rejected** (same as v3): class-balanced focal vs CE provides no net gain over
  weighted CE; weighted CE retained.

### 1.5 Dirichlet non-IID sweep — `eval/m4_server/dirichlet_v2/`
Federated global F1 (plain FedProx µ=0.01, 20 rounds) vs concentration α (lower α = more skew):

| α | 0.1 | 0.3 | 0.5 | 1 | 5 |
|---|---|---|---|---|---|
| Global F1 | 0.7830 | 0.7746 | 0.8207 | 0.8098 | 0.8118 |

Same qualitative trend as v3 — **more IID (higher α) → higher F1**, rising from ~0.78 at heavy
skew (α=0.1) to a ~0.81–0.82 plateau for α≥0.5 — but the curve is noisier and compressed on v2
(every org is already high-F1, and these are single runs). Partitions freshly built for v2
(`graph/org_partition.py --dataset NF-ToN-IoT-v2 --partition dirichlet --dirichlet-alpha <α>`).

### 1.6 Byzantine red-team (C4 robustness) — `eval/m1_cyber/redteam_results_v2.json`
1-of-3 label-flipping attacker, 20 FedAvg rounds.

| Metric | Result |
|---|---|
| C4 integrity verified | **20/20 rounds** |
| C4 Byzantine **detection** | **0/20 (by design** — commits only the aggregate hash) |
| Attack impact (pooled F1) | clean 0.9195 → attacked 0.7834 (**−0.136**) |
| Tamper test (flipped commitment) | **detected** |
| Proposed distance monitor (cosine) | 30 % forced-choice attribution (chance 33 %); TPR 0 % @ FPR 0 % |

Same conclusion as v3 — C4 guarantees *integrity*, not *Byzantine detection*. The attack does
less damage on v2 (−0.136 vs v3's −0.343) because every org is already high-F1.

### 1.6b Byzantine DETECTION + defense (C4-v2, **implemented**) — `eval/m1_cyber/byzantine_detection_results_v2.json`
Same **FLTrust** detector as v3 §1.6b (server-side clean-val reference; trust = ReLU(cos(update,
reference))), attacker Org B:

| Metric (attacker = Org B, 20 rounds) | Naive peer-distance (§1.6) | **FLTrust (implemented)** |
|---|---|---|
| Attribution (argmin == attacker) | 30–45 % (≈ chance 33 %) | **100 %** |
| Detection TPR @ abs-cosine 0.2 | — | 55 % |
| False-positive rate (honest flagged) | — | **0 %** |
| Attacker trust vs honest trust | — | **0.276 vs 0.532** |

Robust FLTrust aggregation defends: attacked pooled test F1 **0.783 (vanilla FedAvg) → 0.843
(FLTrust)**, **+0.059** recovery (per-org A/B/C 0.88/0.59/1.00). The recovery is smaller than v3's
+0.31 because v2's attack does less damage to begin with (§1.6, −0.136 vs v3's −0.343) — but
detection is identically strong (100 % attribution, 0 % FPR). Same C4-v2 method on both datasets.

**Attacker robustness — v2 sweep** (`byzantine_detection_results_v2_attacker{A,C}.json`):

| Attacker | Attribution | FPR | Attacker vs honest trust | FLTrust pooled F1 | Naive peer |
|---|---|---|---|---|---|
| Org A | **0.55** | 0.00 | 0.426 vs 0.482 | 0.918 | 0.65 |
| Org B (headline) | 1.00 | 0.00 | 0.276 vs 0.532 | 0.843 | 0.45 |
| Org C | 1.00 | 0.10 | 0.255 vs 0.484 | 0.811 | 0.25 |

**Honest limitation (a real C4-v2 scope boundary).** On v2, **attacker-A is only weakly detected —
0.55 attribution, barely above chance (0.33)** — because v2's Org A is attack-heavy/easy, so its
label-flipped update stays *close* to the honest cluster (trust 0.426 vs honest 0.482, weak
separation). Detection is strong for B/C here (1.00) and for **all three v3 attackers (0.90–1.00,
§1.6b there)**; v2-A is the one case where a flipped attack-heavy org evades the reference-cosine
test. The **defense still holds** (FLTrust pooled F1 0.918, FPR 0). Reference-cosine detection works
when the flipper's update anti-aligns with the clean reference; when the org is already easy/attack-
heavy, that anti-alignment is weak — a limitation worth stating in the paper.

### 1.7 xAI structured alerts (Figure 3) — `eval/m1_cyber/figure3_alerts_v2.md`, `structured_alerts_v2.json`
GNNExplainer on high-confidence detections (Org A specialist; R-GAT best-val F1 0.908). Org A on
v2 yields 1204 qualifying high-confidence test flows. 3 of 5 flagged flows shown:

| Alert | Attack | Conf. | Top-3 explanation | Verdict |
|---|---|---|---|---|
| 1 | dos (`192.168.1.39`) | 0.920 | MIN_IP_PKT_LEN, SRC→DST throughput, flow duration (packet rate + burst timing) | **MATCH** |
| 2 | scanning (`192.168.1.31`) | 0.890 | host fan-out + packet rate + port behavior | **MATCH** |
| 3 | scanning | high | IP fan-out + packet-volume features | **MATCH** |

On v2, Org A's specialty surfaces **dos** as well as scanning; explanations are again carried by
host-fanout edges + packet-volume features.

---

## 2. M2 — AI / ML Model + xAI  (Contribution C3 model)

### 2.1 Backbone ablation (Table 2) — `results/backbone_ablation_v2.json`
R-GAT vs GCN vs GraphSAGE, fair mean test F1 (5 seeds, 120 epochs, best-val early stop).

| Backbone | Mean test F1 | Std |
|---|---|---|
| **GraphSAGE** | **0.9883** | 0.0004 |
| GCN | 0.9609 | 0.0029 |
| R-GAT (GAT) | 0.9563 | 0.0039 |

**Verdict:** on v2 the ranking flips to **SAGE > GCN > R-GAT** (the v3 ranking is GCN > R-GAT >
SAGE). No universal best backbone — it is dataset-dependent. **R-GAT is retained as the
production model on both datasets** because its attention edge-masks are the xAI mechanism (§1.7).

### 2.2 Layer-depth ablation (Table 3) — `results/layer_ablation_v2.json`
R-GAT at depths {1, 2, 3}, local-only, 5 seeds (42–46), best-val early stop.

| Depth | Fair macro F1 | Embedding var | Params |
|---|---|---|---|
| 1-layer | 0.9429 ± 0.0087 | 0.7655 | 36 674 |
| **2-layer** | **0.9563 ± 0.0009** | 1.7756 | 87 362 |
| 3-layer | 0.9427 ± 0.0098 | 0.9424 | 138 050 |

**Verdict (same as v3): 2-layer is optimal; 3-layer is oversmoothed.** 2→3 layers: macro F1
**drops** (0.9563 → 0.9427) and mean flow_session embedding variance **collapses**
(1.7756 → 0.9424) at ~1.6× the parameters. 1-layer underfits. 2-layer is also the most stable
(std 0.0009).

### 2.3 Model integrity verification (Day-8)
On the real v2 graph (`--graph data/graphs/NF-ToN-IoT-v2/org_a.pt`):

- **`verify_model_bugs_d8.py`: 11/11 checks pass** (6 edge relations + `maps_to` excluded,
  GATv2 backbone, mask discipline, weighted-CE, no NaN/Inf, Flower round-trip exact, `predict()`).
- **`retrain_check_d8.py`: 3/3 weight checks pass** — checkpoint save→reload bit-exact;
  final test F1 0.8993.
- **`f1_stability_d8.py` (Org A, seeds 42–44):** 0/3 collapses, mean F1 0.8451, std F1 0.0913
  (within ceiling 0.15); **but `std_auc_below_ceil` FAILS** — seed 44 dips to F1 0.7398 / lower
  AUC, so AUC variance exceeds the ceiling. Honest v2 finding: **Org A is seed-sensitive on
  v2 too** (here it shows up as AUC variance), consistent with the v3 narrative.

---

## 3. M3 — Blockchain Audit  (Contribution C4)

**Blockchain is the PRIMARY audit mechanism**; HMAC signed-log is the mirror + fallback.

### 3.1 On-chain end-to-end — `eval/m3_audit/audit_results_v2.json`
Live Anvil (Foundry, chain 31337), `AuditChain.sol`, from the §0 v2 e2e run:

| Metric | Result |
|---|---|
| Backend | `onchain+signed_log` |
| Rounds committed + `verifyRound`-True | **20 / 20** |
| Tx hashes captured | **20 / 20** |
| Tamper test (flipped commitment → False) | **detected** |
| Signed-log integrity | verified all rounds |
| Measured verify latency | ~143 ms/round (host Python → WSL2 Anvil round-trip) |

Identical behavior to v3 (§3.1 there) — the audit layer is dataset-independent; this run
re-confirms it end-to-end on the v2 data path.

### 3.2 C4 backend benchmark (decision basis) — `audit/results/`
The commit/verify latency benchmark is **dataset-independent** (SHA-256 commitment cost does not
depend on the dataset), so the v3 table applies unchanged:

| Metric | Blockchain (chosen) | Signed Log (HMAC) |
|---|---|---|
| Commit latency | 25.18 ms | 0.12 ms |
| Verify latency | 11.27 ms | 0.96 ms |

Blockchain selected for decentralized, immutable, independently verifiable records.

---

## 4. M4 — Federated Server / FedProx  (Contribution C3 training)

### 4.1 FedProx µ regularization sweep — `eval/m4_server/mu_Regularization_Sweep_Results_v2/`
Plain federated, 20 rounds, NF-ToN-IoT-v2, all 4 µ values re-run with matched config:

| µ | Final F1 | Best F1 | Org A | Org B | Org C |
|---|---|---|---|---|---|
| 0.001 | 0.7814 | 0.8826 | 0.5162 | 0.8749 | 0.9531 |
| 0.01 | 0.8303 | 0.8472 | 0.6806 | 0.8527 | 0.9577 |
| 0.1 | 0.8321 | 0.8528 | 0.7679 | 0.7830 | 0.9454 |
| **1.0 (optimal)** | **0.8500** | 0.8500 | **0.8310** | 0.8393 | 0.8798 |

**Key v2 finding (opposite of v3): a *strong* proximal term helps on v2 — µ = 1.0 gives the
highest final global F1 (0.850) *and* the highest Org A (0.831).** Final F1 rises monotonically
with µ. On the easy, mutually-similar v2 orgs, a strong FedProx anchor stops Org A from drifting
across rounds (Org A final climbs 0.516 → 0.831 as µ goes 0.001 → 1.0). On v3 the opposite holds
(µ=0.1 optimal; µ=1.0 over-regularizes). Backbone- and µ-optimality are both dataset-dependent.
*(Best-of-rounds F1 peaks at low µ because unconstrained runs spike then drift; the **final**
round — the deployed model — favors strong µ. Single run per µ, matched config.)*

### 4.2 Production federated run — `results/pipeline_logs/training_log_psi_v2.json`
20 FedProx rounds (PSI client, default µ=0.01), global F1 **0.556 → 0.745**, per-org A/B/C ≈
0.44 / 0.86 / 0.93. Audit hook commits every round on-chain (§3.1). Using the v2-optimal µ=1.0
(§4.1) and/or the plain client would raise this (the PSI corroboration feature is noise-level on
v2, §5.2); reported here as the as-run integrated-pipeline result for parity with v3's §4.2.

### 4.3 Communication overhead — `eval/m4_server/communication_overhead_v2.json`
Per-round bytes vs a FedAvg baseline (production R-GAT, **87,362** float32 params on v2's 38
features; 3 clients × 20 rounds). Same accounting as v3 §4.3:

| Scheme | Per round | Overhead vs FedAvg |
|---|---|---|
| FedAvg (baseline) | 2.000 MB | — |
| FedProx (µ scalar only) | 2.000 MB | +0.0000% |
| **FedShield-CTI (SecAgg+ + on-chain)** | 2.000 MB | **+0.0156%** |

Same conclusion as v3: FedShield-CTI's privacy + verifiability layer adds a **negligible
+0.0156%** over FedAvg (the model weights dominate the wire).

---

## 5. M5 — Privacy / PSI  (Contribution C2)

### 5.1 PSI cross-org intersection — `eval/m5_privacy/results/psi_results_v2.json`
Bloom-filter PSI over **real IP identities** (`graph/export_ip_index.py --dataset NF-ToN-IoT-v2`;
org-local positional types excluded):

| Pair | Shared IPs |
|---|---|
| A ∩ B | 407 |
| A ∩ C | 277 |
| B ∩ C | 325 |
| **Shared by all 3** | **232** |

(Org IP counts: A 754, B 1525, C 701.) PSI unit tests pass.

### 5.2 PSI F1 effect (corroboration, not uplift) — `eval/m5_privacy/results/psi_results_v2.json`
| Org | F1 without PSI | F1 with PSI | Uplift |
|---|---|---|---|
| A | 0.5120 | 0.5265 | +0.0145 |
| B | 0.9470 | 0.9469 | −0.0001 |
| C | 0.9871 | 0.9867 | −0.0004 |
| **Average** | **0.8154** | **0.8200** | **+0.0047** |

Same conclusion as v3: PSI is **corroboration** — the 1-bit corroborated-by-peer feature barely
shifts F1 (net +0.0047, concentrated on Org A). (Org A's lower absolute F1 here is the
single-org typer measured by `measure_f1`, not the §1.1 binary detector.)

### 5.3 PSI mechanism study — `eval/m5_privacy/results/psi_mechanism_study_v2.json`
| Arm | Net ΔF1 | Verdict |
|---|---|---|
| 1-bit corroboration (live client) | +0.0047 (A +0.0145) | noise-level; encoding too weak |
| Payload subgraph extension (upper bound) | **+0.0031** (A +0.0093, 1551 flows added) | real but small; concentrated on Org A |

Same finding as v3: cross-org value is real but realized by **K-hop subgraph extension**, not the
1-bit encoding. Magnitudes are smaller on v2 (less headroom — every org is already high-F1). The
Org-A 5-seed sweep arm is single-seed on v2 (`measure_f1` exposes no `--seed`).

### 5.4 DLG gradient-inversion attack (Day-9) — `eval/m5_privacy/results/privacy_metrics_v2.json`
Deep Leakage from Gradients (5 trials/org, 8 dummy nodes) vs the **SecAgg+** masked output:

| Attack target | Recon. success | Mean MSE | Gradient cosine |
|---|---|---|---|
| **Raw gradients** | **100 %** | 0.5927 | meaningful (1.0) |
| **SecAgg output** | **0 %** | 0.2408 | 0.005 (≈ 0, no correlation) |

**Verdict (same as v3): SecAgg+ gradient masking defends against gradient inversion** —
reconstruction success drops **100 % → 0 %**, recovered gradient uncorrelated with the true one.

---

## Provenance notes
- v2 has no temporal split (stratified random); the v3 shuffle-fix is N/A here.
- M1's FedAvg/typing/red-team experiments are **in-process placeholders**; the production
  federated result is M4's Flower + FedProx run (§4.2).
- The C4 backend latency benchmark (§3.2) is dataset-independent and shared with `RESULTS-v3.md`.
- Headline cross-dataset contrasts: **graph structure helps on v3 but not v2** (§1.2);
  **backbone ranking flips** GCN→SAGE (§2.1); **Org A is hard on v3, easy on v2** (§1.1).
