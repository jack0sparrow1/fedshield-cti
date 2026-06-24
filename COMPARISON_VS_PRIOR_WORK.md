# FedShield-CTI vs Prior Work — Fact-Based Comparison

**As of Day 9. Every number below is read from a committed results file in this repo — no
targets, no projections.** Where a cross-paper comparison is not apples-to-apples, it is
labelled as *indicative only*. The point of this document is to be defensible to a
reviewer, so the places where we are **behind** or **unproven** are listed as plainly as
the places where we lead.

Dataset for all our numbers: **NF-ToN-IoT-v3**, 3 orgs (A/B/C), non-IID `attack_family`
partition, ~192.8k/27.5k/55k train/val/test nodes per org. CPU runs.

Source files:
`eval/m1_cyber/{baseline,federated,attack_breakdown,redteam}_results.json`,
`results/backbone_ablation_earlystop.json`, `eval/m3_audit/audit_results.json`,
`eval/m5_privacy/results/psi_results.json`.

---

## 1. The one defensible dataset-anchored head-to-head

**FedGATSage** (Termos et al., *Scientific Reports* 2025) is the closest published
FL+GNN IDS that reports numbers on the **same dataset family (NF-ToN-IoT)**: **78.58%
balanced accuracy**.

| Metric (pooled test, FedAvg global) | FedShield-CTI | FedGATSage (reported) |
|---|---|---|
| Accuracy | **0.913** | — |
| Balanced accuracy | not computed (see caveat) | **0.7858** |
| Macro/pooled F1 | **0.8996** | — |
| AUC-ROC | **0.9556** | — |

> **Caveat (must keep in the paper):** this is *indicative only*. Our graph construction,
> train/test split, and metric definition differ from FedGATSage. We report pooled F1 /
> accuracy / AUC; they report balanced accuracy. We have **not** yet computed balanced
> accuracy on an identical split, so we cannot claim a clean "we beat them" until that is
> done. What is factual today: on the same dataset family, our pooled accuracy (0.913) and
> AUC (0.956) are well above their reported 0.7858.

---

## 2. Internally-validated wins (these are clean facts — our own ablations)

These compare FedShield-CTI against **our own** controlled baselines, so there is no
cross-paper methodology gap. They are the strongest evidence we have.

| Claim | Measurement | Source |
|---|---|---|
| Federation beats siloed training | Pooled-test F1 **+0.1532** (0.8996 fed vs 0.7464 mean-local) | `federated_results.json` |
| Federation helps multi-class typing | Macro-F1 **+0.3299** (0.626 fed vs 0.2961 best local typer) | `attack_breakdown_results.json` |
| Federation lifts every attack class | Per-class F1 uplift positive for all 10 classes (scanning +0.53, ddos +0.49, dos +0.44, ransomware +0.40 …) | `attack_breakdown_results.json` |
| Heterogeneous GAT backbone justified | GAT/SAGE/GCN ablation run over 5 seeds × 3 orgs with val-only model selection | `backbone_ablation_earlystop.json` |
| Focal loss **rejected** on evidence | Focal macro-F1 0.4184 < CE 0.626 (−0.21); we kept CE | `attack_breakdown_results.json` |

> Note for honesty: the federation win is at the **pooled** level. Per-org uplift is
> slightly **negative** for the two strong specialists (A −0.05, B −0.02 F1) and positive
> for C (+0.03). Federation buys generalization across orgs, not a free lunch for every
> silo. State it that way.

---

## 3. Capability differentiation (presence vs absence — factual, not a "score beat")

This is the real novelty argument. It is **not** "our F1 is higher"; it is "we implement
and measure a layer the competitor does not have." Each cell below reflects what is
actually built and producing results in this repo.

| Capability | FedShield-CTI (built + measured) | FedHE-Graph | FedGATSage | TrustChain | HG-CTA | KAIROS |
|---|---|---|---|---|---|---|
| Heterogeneous **CTI** graph (ip / flow / service / mitre) | ✅ schema + real IPs | provenance graph | flow graph | ✗ (no GNN) | ✅ (not federated) | provenance |
| Federated, **non-IID** across orgs | ✅ 3-org attack-family split | ✅ | ✅ | ✅ | ✗ | ✗ |
| **PSI** cross-org node discovery | ✅ 426 IPs shared by all 3 orgs (Jaccard 0.28–0.32) | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Blockchain audit** of aggregation | ✅ on-chain + signed-log, 20/20 verified | ✗ | ✗ | ✅ | ✗ | ✗ |
| Tamper-evidence test | ✅ tamper detected | ✗ | ✗ | ✅ | ✗ | ✗ |

**Blockchain audit — measured facts** (`audit_results.json`):
- 20/20 rounds committed on-chain (Anvil, chain_id 31337) **and** to a signed log; all 20
  verify `true` on both backends.
- Tamper test: an altered commitment fails verification (`tamper_test_detected: true`).
- Verify latency: **signed-log 1.94 ms**, **on-chain 141 ms** (mean over 20 rounds).
- Differentiator vs the two closest *CTI/IDS* competitors (FedHE-Graph, FedGATSage):
  they have **no** verifiable aggregation audit at all. TrustChain has one, but is not a
  CTI/GNN system — so our contribution is the *integration* of audit into a heterogeneous
  CTI-GNN pipeline, not a faster hash.

---

## 4. Where we are **behind** or **unproven** (facts, stated plainly)

A reviewer will find these in five minutes, so we own them first.

| Area | Honest status | Number | Implication |
|---|---|---|---|
| **Byzantine robustness** | C4 cannot detect a label-flipping client — it is integrity-only by design | Detection **0/20**; offline distance-monitor attributes attacker **40%** of rounds (chance 33%); thresholded alarm TPR **0%** | FIDELIS / TrustChain perform real Byzantine *defense*; we currently do not. This is an open gap, not a win. |
| **Attack impact undefended** | A single 1-of-3 label-flipper degrades the global model badly | Pooled test F1 **0.9216 → 0.5146** (−0.407) | Motivates robust aggregation (not yet built). |
| **Multi-class typing** | 10-way macro-F1 below APT hetero-GNN literature | Ours **0.626** vs APT-HGNN (MDPI 2025) **0.84** | Different task/dataset, so not a clean loss — but do **not** claim we beat it. |
| **PSI utility** | PSI intersection is real, but adds no measurable F1 | PSI uplift **−0.005** pooled (≈ 0) | Mechanism works; utility benefit unproven. DP-FedRec's gain not yet reproduced. |
| **Differential privacy** | Not yet implemented | No (ε, δ) measured | The "privacy" claim currently rests on PSI + audit, not DP. |
| **Model variance** | R-GAT test-F1 is seed-sensitive on the weak org | Org A test-F1 std **0.208** over 5 seeds | Report mean±std, never best-of-N, or a reviewer will discount it. |

---

## 5. One-line summary per competitor

- **FedHE-Graph (core competitor):** they have HE; we have PSI + blockchain audit +
  heterogeneous CTI graph + non-IID FL. Different privacy philosophy; our differentiation
  is auditability + CTI-specific graph, **not** a head-to-head accuracy beat (different
  dataset/task).
- **FedGATSage (baseline numbers):** same dataset family; our pooled accuracy/AUC are
  higher, but balanced-accuracy parity is **not yet** measured — finish that to make the
  claim clean.
- **TrustChain (audit):** they audit aggregators in generic FL; we integrate audit into a
  CTI-GNN pipeline. We do **not** yet match their Byzantine scoring.
- **HG-CTA (CTI schema):** comparable heterogeneous schema, but not federated and not
  audited; our novelty is putting that schema under FL + audit.
- **KAIROS (provenance GNN):** strong centralized provenance IDS; orthogonal — we are
  cross-org federated, they are single-host.

---

## Bottom line (Day 9)

**Genuine, defensible-today claims:** (1) federation beats siloing on pooled detection
(+0.15 F1) and on every attack class in multi-class typing (+0.33 macro-F1); (2) a working
dual-backend blockchain audit with measured latency and a passing tamper test, which the
two closest CTI/IDS competitors lack; (3) a real PSI cross-org intersection over genuine
IP indicators; (4) higher pooled accuracy/AUC than FedGATSage on the same dataset family
(indicative).

**Not yet a win:** Byzantine defense, DP, PSI utility uplift, and balanced-accuracy parity
with FedGATSage. These are the items the remaining days must close before any of them can
be written as a result.
