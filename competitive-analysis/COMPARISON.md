# FedShield-CTI vs. Prior Work — Quantitative & Capability Comparison

> **Purpose.** A paper-facing comparison of FedShield-CTI against the reference systems in
> `downloads/research_papers/`. It pairs a **capability matrix** (what each system can/can't do) with
> a **quantitative table** (reported numbers, on each paper's own dataset) and a **same-dataset
> head-to-head** where one exists. It closes with a **dataset-compatibility analysis** answering
> "should we run FedShield-CTI on the competitors' datasets, and is that feasible?"
>
> **Honesty rules used here.** (1) Prior-work numbers are on *their* datasets and *their* task
> granularity — cross-dataset scalar comparisons are flagged as **not apples-to-apples**. (2) Our
> numbers are the shipped results (`RESULTS-v3.md` / `RESULTS-v2.md`), single-seed where noted,
> 5-seed mean ± std where available. (3) Competitor bibliographic detail still needs verification
> against primary sources before submission — see `paper/related_work.md`.

---

## 0. TL;DR — what we do better

1. **Only system that jointly delivers all five capabilities** (heterogeneous CTI graph +
   cryptographic *topology* privacy + relational federated GNN + trustless verifiable aggregation +
   SOC explainability). Every competitor is missing ≥ 3 of the five (§1).
2. **On the *same* dataset (NF-ToN-IoT) as our closest competitor FedGATSage**, we add real topology
   privacy (they share *reversible* Louvain community embeddings), on-chain verifiable aggregation
   (they have none), and per-alert explainability (none) — at a **fraction of the training cost**
   (CPU-minutes/round vs their ~7.5 GPU-hours) (§3).
3. **Privacy at zero accuracy cost.** PSI protects topology cryptographically with **ΔF1 ≈ 0**;
   FedGNNLDP's local-DP costs a **reported 15–30 % accuracy**. Our SecAgg+ defeats gradient
   inversion **100 % → 0 %** reconstruction at zero accuracy cost (§2, §4).
4. **Verifiable aggregation that is GDPR-safe and O(1).** 20/20 rounds committed + verified on-chain
   at **~25 ms/round and +0.0156 % comms**; TrustChain stores model vectors on-chain (GDPR-conflict)
   and runs heavy on-chain HSIC that flags honest non-IID clients as malicious (§4).
5. **Byzantine detection that survives non-IID.** FLTrust server-reference trust attributes a
   1-of-3 label-flipper with **0.90–1.00 accuracy in 5/6 attacker×dataset cases at 0 % false-alarm**
   and *recovers* pooled F1 **0.585 → 0.894**, where naive peer-distance detectors fail because the
   honest hard org is the update-space outlier (§4).
6. **Honest, imbalance-aware, error-barred reporting** (balanced accuracy, PR-AUC, per-org
   confusion matrix / detection-rate / false-alarm-rate, 5-seed mean ± std) — most competitors
   report a single accuracy/F1 scalar without variance or false-alarm cost (§2).

---

## 1. Capability matrix (qualitative — the core positioning)

| Capability | FedHE-Graph | FedGraphHE | FedGATSage | DP-FedRec | TrustChain | FedGNNLDP | FedGAT-ID | GraphFedAI | **FedShield-CTI** |
|---|---|---|---|---|---|---|---|---|---|
| Heterogeneous **CTI** graph | ✗ (provenance) | ✗ | ✗ (homog. flow) | ✗ (user–item) | ✗ | ✗ (citation) | ✗ (IP-only) | ✗ | **✓ (C1)** |
| Cryptographic **topology** privacy | ✗ (HE on weights) | ✗ (TPA) | ✗ (reversible Louvain) | ✗ | ✗ | ✗ (features only) | ✗ | ✗ | **✓ PSI (C2)** |
| Relational **edge-typed** GNN | ✗ | ✗ | partial (GAT+SAGE) | ✗ (GCN) | ✗ | ✗ (GCN) | ✗ (homog. GAT) | partial | **✓ R-GAT (C3)** |
| No server decryption of updates | ✗ (HE) | ✗ (TPA) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | **✓ SecAgg+ (C3)** |
| Trustless **verifiable aggregation** | ✗ | ✗ | ✗ | ✗ | partial (slow, on-chain HSIC) | ✗ | ✗ | ✗ | **✓ on-chain (C4)** |
| Byzantine **detection** under non-IID | ✗ | weak | ✗ | ✗ | ✗ (flags honest non-IID) | ✗ | ✗ | ✗ | **✓ FLTrust (C4-v2)** |
| Genuine non-IID eval | ✗ | ✗ | weak | ✗ | ✗ | ✗ | — | weak | **✓ attack-family + Dirichlet (JSD-quantified)** |
| SOC-facing explainability | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | **✓ GNNExplainer (xAI)** |

**No prior system fills more than two columns.** FedShield-CTI is the first to fill all eight.

---

## 2. FedShield-CTI headline numbers (shipped)

Binary intrusion detection (attack = positive), NF-ToN-IoT-**v3** primary / **v2** robustness.
Full detail + provenance in `RESULTS-v3.md` / `RESULTS-v2.md`.

| Metric | v3 (primary) | v2 (robustness) |
|---|---|---|
| Local-only macro F1 (5-seed) | 0.880 ± 0.045 | 0.958 ± 0.002 |
| **FedAvg pooled F1 (5-seed)** | **0.9187 ± 0.0161** | **0.9473 ± 0.0019** |
| Federation uplift (pooled, vs mean-local) | **+0.19** | +0.18 |
| Macro balanced accuracy (5-seed) | 0.939 ± 0.029 | 0.865 ± 0.029 |
| Macro AUC-ROC (seed 42) | 0.974 | 0.929 |
| Detection rate (recall) per org | 98.4 / 98.3 / 99.98 % | 90.4 / 96.6 / 99.8 % |
| False-alarm rate (FP/(FP+TN)) per org | 13.8 / 1.0 / 5.9 % | 35.6 / 2.9 / 7.2 % |
| Production system global F1 (Flower+FedProx+on-chain) | 0.777 | 0.850 |
| 10-class attack typing, federated macro F1 | 0.616 (+0.262 vs best-local) | see RESULTS §1.4 |
| **SecAgg+ vs DLG inversion** | 100 % → **0 %** reconstruction, 0 accuracy cost | — |
| **PSI cross-org** | 426 hosts shared by all 3 orgs, **zero topology disclosed**, ΔF1 ≈ 0 | — |
| **On-chain audit** | **20/20** rounds verified, ~25 ms commit, **+0.0156 %** comms | — |
| **Byzantine (FLTrust)** | attribution 0.90–1.00 (5/6 cases), FAR 0 %, defense **0.585 → 0.894** | see §1.6b |

We report **balanced accuracy, PR-AUC, the full confusion matrix (TP/TN/FP/FN), false-alarm rate,
and 5-seed error bars** — imbalance-aware and variance-aware metrics that most competitors omit.

---

## 3. Quantitative comparison (each system on its own dataset)

> Numbers are as reported by each paper on **its own** dataset/task. Because datasets and task
> granularity differ, the **rightmost column states whether the comparison is direct**. Only
> FedGATSage shares our dataset.

| System | Dataset(s) | Task | Reported headline | Privacy / topology | Verifiable agg | Explainable | Direct vs us? |
|---|---|---|---|---|---|---|---|
| **FedShield-CTI (ours)** | **NF-ToN-IoT v3 + v2** | binary IDS (+10-class typing) | **FedAvg pooled F1 0.919 ± 0.016 (v3) / 0.947 (v2)**; macro bal-acc 0.94 | **PSI (topology, crypto)** | **on-chain (20/20)** | **GNNExplainer** | — |
| **FedGATSage** (Sci. Reports 2024) | **NF-ToN-IoT** + CIC-ToN-IoT | multi-class IDS | **78.58 % balanced accuracy** (NF-ToN-IoT); per-attack F1 up to 0.994/0.996 | Louvain community embeddings — **reversible, not private** | none | none | **Same dataset** (task granularity differs — see §3.1) |
| **FedGAT-ID** | UNSW-NB15 | graph IDS (homog.) | accuracy 95.7 %, precision 94.8 %, **AUC-ROC 96.8** | none (homogeneous IP graph) | none | none | Different dataset (NF-UNSW-NB15 is drop-in — §5) |
| **GraphFedAI** | EdgeIIoTset, BoT-IoT, N-BaIoT, NSL-KDD, CICIDS2017 | FL-IDS | binary acc 99.76 %, **F1 99.85 %** (EdgeIIoTset); multiclass F1 98.56 % | none (federated params only) | none | none | Different (easier IoT datasets; no topology privacy) |
| **FedGNNLDP** | citation graphs + NF-* | private FL-GNN | "high accuracy under LDP"; **LDP costs a reported 15–30 % accuracy** | LDP on **features only**, not topology | none | none | Different task; our PSI = 0 accuracy cost |
| **FedHE-Graph** | DARPA E3 / provenance (APT) | APT node detection | precision up to **0.98**, F1 0.96, FPR 0.12–2 % | HE — **server decrypts** after aggregation | none | none | Different data (provenance graphs, not NetFlow) |
| **FedGraphHE** | Cora/Citeseer/PubMed/medical | FL-GNN w/ HE | (citation-graph accuracy) | HE + **trusted third party** | none | none | Different (non-CTI graphs) |
| **DP-FedRec** | MovieLens / recommendation | FL recommendation | (recommendation metrics) | DP, honest-aggregator | none | none | Not IDS |
| **TrustChain** | UNSW / FL-generic | blockchain-audited FL | robust to Byzantine; **heavy on-chain HSIC** | — | **on-chain (slow; stores model vectors)** | none | Audit competitor — we are O(1)/GDPR-safe |
| **electronics-14-04597** (HG-CTA family) | APTNotes corpus (text) | CTI **actor attribution** | Macro-F1 **0.842**, accuracy 85 % | — | — | — | Different task (attribution from reports, not flow IDS) |

### 3.1 Same-dataset head-to-head: FedShield-CTI vs FedGATSage (NF-ToN-IoT)

This is the **only direct dataset overlap**, and the most important comparison.
**Full metric-by-metric breakdown: [`FEDGATSAGE_COMPARISON.md`](FEDGATSAGE_COMPARISON.md)** (every
number in the FedGATSage paper paired with our v2 value).

- **Same data**: both run NF-ToN-IoT with the same attack families (DoS, Scanning, DDoS, Backdoor,
  MITM, XSS, Injection, Password, Ransomware).
- **Task granularity differs**: FedGATSage's headline **78.58 % balanced accuracy is multi-class**
  (mean per-class recall over 8 attack classes); our binary headline (**0.94 macro balanced
  accuracy / 0.919 pooled F1**) is a *different, easier* task, so we do **not** claim "0.94 > 0.786"
  as a like-for-like win. The **matched comparison** is our multi-class typer on the same dataset
  (**v2**, `RESULTS-v2.md` §1.4): over the **same 8 classes** FedGATSage reports, our federated
  typer scores **macro-F1 0.772 vs their 0.619** and **accuracy 0.824 vs their 0.607** (both clear
  wins), at **balanced accuracy 0.776 vs 0.786** (essentially even), and misses fewer attacks at the
  detector level (**benign-vs-attack FNR 0.095 vs 0.223**). Their recall-first design inflates
  balanced accuracy but collapses precision (Scanning 0.105, DoS 0.390, XSS 0.420), which is what
  sinks their accuracy and macro-F1.
- **What we add that FedGATSage lacks** (all absent in their design):
  - **Real topology privacy.** They transmit Louvain community-level representations; that
    abstraction is mathematically **reversible**, so the server can infer client topology. We
    transmit **no embeddings** — PSI corroborates hashed host IDs (zero edges disclosed) and SecAgg+
    hides individual updates.
  - **Trustless verifiable aggregation** (on-chain, 20/20 rounds) — they have none.
  - **Per-alert explainability** (GNNExplainer top-3 edge/feature masks) — they have none.
  - **Cost.** FedGATSage reports ~**7.5 GPU-hours** training with a Louvain community-detection
    stage; our R-GAT trains full-batch in **CPU-minutes per round** with no community-detection
    pre-pass.
- **Where they are competitive**: their per-attack F1 on *structural* classes is very strong
  (Benign 0.994, Backdoor 0.975) — better than ours on those two (Benign 0.883, Backdoor 0.635,
  the latter hurt because only one org sees backdoor under our attack-family split). We more than
  make up for it on the classes their design sacrifices to recall — **Scanning, DoS, XSS, Password
  precision is +0.4 to +0.8 over theirs** (see `FEDGATSAGE_COMPARISON.md` Panel B). (Note the v3
  typer macro-F1 is lower at 0.616 — v3's temporal split is harder than v2's; v2 is the matched
  FedGATSage dataset.)

---

## 4. What we do better, contribution by contribution (grounded in numbers)

- **C1 (graph)** — Only heterogeneous *CTI* graph among all competitors (4 node types, edge-typed).
  Graph structure is *shown to help*: **+0.070 macro-F1 GNN−MLP on v3** (+0.155 on the hard Org A).
  FedGATSage/FedGAT-ID use homogeneous/flow-only graphs.
- **C2 (privacy)** — PSI protects **topology** cryptographically at **ΔF1 ≈ 0**. FedGNNLDP's LDP is
  features-only at a reported **15–30 % accuracy cost**; FedGATSage's Louvain sharing is reversible;
  FedHE-Graph/FedGraphHE decrypt at the server / rely on a TPA. Our SecAgg+ empirically defeats DLG
  gradient inversion **100 % → 0 %**.
- **C3 (federated R-GAT)** — Edge-typed relational attention + FedProx for non-IID, **+0.19 pooled-F1
  uplift**, with a **5-seed error-barred** ranking and a depth ablation (2-layer optimal). Federation
  also **stabilizes** the hard org (Org A local 0.685 ± 0.136 → FedAvg 0.711 ± 0.059).
- **C4 (verifiable aggregation)** — **20/20** rounds on-chain, tamper-detected, at **~25 ms** and
  **+0.0156 %** comms, **hash-only (GDPR-safe)**. TrustChain stores model vectors on-chain (GDPR
  conflict) and its on-chain HSIC is slow and **flags honest non-IID orgs as malicious** — the exact
  failure our FLTrust detector avoids (attribution 0.90–1.00 at 0 % FAR, defense 0.585 → 0.894).
- **xAI** — GNNExplainer per-alert top-3 edge/feature masks (scanning explained by host fan-out +
  packet volume, not port entropy). **No competitor offers SOC-facing explanations.**

---

## 5. Should we run FedShield-CTI on the competitors' datasets? (compatibility analysis)

**Short answer: yes for the NetFlow "NF-" family — it is drop-in — and it would materially
strengthen the paper. Non-NetFlow datasets need a new graph builder and are not worth it.**

Our pipeline is built on the **standardized NetFlow (NF-) schema** (Sarhan et al.). The graph
builder keys off *dataset-independent* NetFlow columns — `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`,
`L4_DST_PORT`, `PROTOCOL`, `L7_PROTO`, `Label`, `Attack` (`graph/graph_schema.py`) — and the 38 (v2)
/ 46 (v3) flow features are **identical across the whole NF-* family by construction**. So:

| Competitor dataset | Compatible with our code? | Effort | Notes |
|---|---|---|---|
| **NF-ToN-IoT v2/v3** | ✅ already run | — | our primary + robustness datasets |
| **NF-UNSW-NB15 v2/v3** | ✅ **drop-in** | **Low** | same NF columns/features → same builder + model; enables **head-to-head with FedGAT-ID** |
| **NF-BoT-IoT v2/v3** | ✅ **drop-in** | **Low** | same NF schema; overlaps GraphFedAI/FedGATSage attack space |
| **NF-CSE-CIC-IDS2018 v2/v3** | ✅ **drop-in** | **Low** | same NF schema; the NetFlow rendering of CIC-IDS2018 |
| CIC-ToN-IoT (FedGATSage 2nd set) | ⚠️ partial | Medium | **CICFlowMeter** ~80-feature schema, not NF — needs a feature-mapping/builder variant |
| NSL-KDD / raw CIC-IDS2017 | ⚠️ | Medium–High | different columns (KDD/CICFlowMeter); new feature map + builder |
| EdgeIIoTset / N-BaIoT / BoT-IoT (raw) | ⚠️ | Medium | if an NF rendering exists, drop-in; else new builder |
| DARPA / provenance (FedHE-Graph, MAGIC) | ❌ | High | provenance graphs, not flows — entirely different entities/builder |
| Cora / Citeseer / PubMed / MovieLens | ❌ | n/a | not CTI/IDS — out of scope |

**What a drop-in NF-* run needs** (only three small additions, no model change):
1. A `DatasetConfig` registry entry in `graph/graph_schema.py` (CSV path, row/col counts, feature
   list — reuse `FLOW_FEATURE_COLS_V2`/`_V3`).
2. A partition choice: the current `ATTACK_TO_ORG` map is ToN-IoT-specific (DoS/Scanning/…), so for a
   new attack taxonomy either define a new attack→org map **or** use the existing dataset-agnostic
   `--partition dirichlet` mode.
3. (Optional) extend `ATTACK_TO_MITRE` for the new attack names — only affects the auxiliary
   `mitre_technique` node, **not** binary detection (`maps_to` is excluded as a label leak).

**Recommendation.** Run **NF-UNSW-NB15-v3** and **NF-BoT-IoT-v3** (both low-effort, same code path).
Payoff: (a) a **cross-dataset generalization** claim across 3–4 NF datasets — reviewers expect it;
(b) a **head-to-head vs FedGAT-ID** on UNSW-NB15 and **vs GraphFedAI/FedGATSage** on the BoT-IoT/
ToN-IoT attack space; (c) it stresses the non-IID partition on new attack taxonomies. It is
**additive** — the current v3+v2 result already stands on its own; treat NF-UNSW/NF-BoT as a
"generalization" section, not a dependency. Skip the non-NetFlow datasets (provenance, KDD,
citation) — the builder cost isn't justified for a comparison the capability matrix already wins.

---

*Sources: `downloads/research_papers/*.pdf` (FedGATSage, FedGAT-ID, GraphFedAI, FedGNNLDP,
FedHE-Graph, FedGraphHE, DP-FedRec, TrustChain, electronics-14-04597/HG-CTA), team gap analysis
(`downloads/Updated_Gap_Analysis.docx`), and our shipped results (`RESULTS-v3.md`, `RESULTS-v2.md`,
`eval/`). Competitor citation/venue detail must be verified against primary sources before
submission (`paper/related_work.md`).*
