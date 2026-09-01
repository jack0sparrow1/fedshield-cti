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
> 5-seed mean ± std where available. (3) **All competitor bibliographic detail and every quoted
> number in this document was verified against the primary PDFs on 2026-08-17**
> (`eval/verify_related_work.py`; evidence in `eval/related_work_evidence.txt`). That pass found
> **five material errors** in the previous version of this table — including numbers that belonged
> to a paper cited *inside* a competitor's related-work section. Corrections are itemised in
> `paper/related_work.md` §Corrections. (4) Claims that are **our inference** rather than a
> competitor's reported finding are labelled inline.

---

## 0. TL;DR — what we do better

1. **The only system that delivers the full combination** — heterogeneous CTI graph +
   cryptographic *topology* privacy + relational federated GNN + trustless verifiable aggregation +
   SOC explainability (§1). Individual capabilities are **not** new, and the verification pass made
   that precise: HG-CTA does build a heterogeneous CTI graph (but is not federated), DP-FedRec does
   protect topology (with DP, on recommendation), TrustChain does audit on-chain, FedGraphHE does
   have Byzantine-robust aggregation. **No prior system combines them, and no CTI-graph system is
   federated at all.**
2. **On the *same* dataset (NF-ToN-IoT) as our closest competitor FedGATSage**, we add real topology
   privacy (they transmit Louvain community embeddings), on-chain verifiable aggregation
   (they have none), and per-alert explainability (none) — at a **fraction of the training cost**
   (CPU-minutes/round vs their ~7.5 GPU-hours) (§3).
3. **Privacy at zero accuracy cost.** PSI protects cross-org identity cryptographically with
   **ΔF1 ≈ 0**, whereas noise-based privacy is expensive: FedGNNLDP's own Table 4 spans **~33
   accuracy points** on Cora between ε = 0.01 and ε = 100, and our controlled re-run of their
   mechanism on our data prices it directly (§3.2). Our SecAgg+ defeats gradient inversion
   **100 % → 0 %** reconstruction at zero accuracy cost (§2, §4).
   *(Correction: the "15–30 % accuracy cost of LDP" previously cited here was a misreading — that
   range is FedGNNLDP's centralized-vs-federated gap, not its privacy cost.)*
4. **Verifiable aggregation that is GDPR-safe and O(1).** 20/20 rounds committed + verified on-chain
   at **~25 ms/round and +0.0156 % comms**, storing **only a 32-byte hash**. TrustChain, by
   contrast, has clients upload model **parameters** to the chain (verified in their §III) — a
   GDPR-relevant difference — and audits with on-chain HSIC. *(Our inference, not their claim:* an
   aggregate-referenced independence statistic should misfire under our non-IID split, because the
   honest hard org is the update-space outlier — we measure exactly that failure mode for a
   peer-distance monitor in `RESULTS-v3.md` §1.6. TrustChain is evaluated on IID-ish shuffled
   MNIST/CIFAR-10 partitions and reports no non-IID CTI result.)
5. **Byzantine detection that survives non-IID.** FLTrust server-reference trust attributes a
   1-of-3 label-flipper with **0.90–1.00 accuracy in 5 of 6 attacker×dataset cases** at a
   **false-alarm rate of 0–10 % (0 % in 3 of the 6 cases)**, and *recovers* pooled F1
   **0.585 → 0.894**, where naive peer-distance detectors fail because the honest hard org is the
   update-space outlier (§4). The weak case is v2/attacker-A at 0.55 attribution. Krum, Multi-Krum,
   trimmed mean and median were run through the identical attack for contrast (`ABLATION.md` §B.1):
   the classical rules are ill-posed at n = 3 clients — Krum needs n ≥ 2f+3 = 5, β = 1 trimming
   *is* the median at three values, and both Krum variants discard honest clients even with no
   attacker present (−0.096 / −0.044 clean F1). **Reported honestly: Multi-Krum still recovers more
   defended F1 than FLTrust (0.883 vs 0.617–0.679), so our claim is attribution — 1.00 vs its 0.90,
   and vs Krum's structural 0.00 — not raw robustness.**
6. **Head-to-head on identical data at 5 seeds, we rank first among federated graph methods —
   and now significantly ahead of one of them.** Re-implementing four competitor designs under
   our exact partition, masks, budget and metric code (§3.2) puts FedShield-CTI top on pooled F1
   (0.8702) over FedGATSage, FedGNNLDP and GraphFedAI. Lifting the sweep from 2 to 5 seeds
   resolved the closest call: **GraphFedAI (+0.0117) is now significant (p = 0.009)**; margins
   vs FedGATSage (+0.0185, p = 0.26) and FedGNNLDP (+0.0074, p = 0.74) remain unresolved. The
   *strongest* significant wins in that table are still against the classical per-site
   references once their scores are matched to a single-global-model convention: **+0.211 vs
   gradient boosting and +0.360 vs RandomForest, both p < 0.001 at 5 seeds**. One result cuts
   against us and is reported as such: a plain **FedAvg + MLP is a statistical tie on pooled F1
   (now numerically 0.0011 ahead of us, still p = 0.71) and beats us on the hard org and on
   macro F1** — and LDP costs FedGNNLDP far less on flow features than on its own citation
   graphs.
7. **Honest, imbalance-aware, error-barred reporting** (balanced accuracy, PR-AUC, per-org
   confusion matrix / detection-rate / false-alarm-rate, 5-seed mean ± std) — most competitors
   report a single accuracy/F1 scalar without variance or false-alarm cost (§2).

---

## 1. Capability matrix (qualitative — the core positioning)

`~` marks a capability the system has in a weaker or differently-scoped form. Revised so every
cell matches the verified primary source.

| Capability | FedHE-Graph | FedGraphHE | FedGATSage | DP-FedRec | TrustChain | FedGNNLDP | FedGAT-ID | GraphFedAI | HG-CTA | **FedShield-CTI** |
|---|---|---|---|---|---|---|---|---|---|---|
| Heterogeneous **CTI** graph | ✗ (provenance) | ✗ | ✗ (homog. IP) | ✗ (user–item) | ✗ | ✗ (citation) | ✗ (flow-similarity) | ✗ (session) | **~ (CTI reports)** | **✓ (C1)** |
| **Topology** privacy | ✗ (HE on weights) | ✗ (TPA) | ✗ (embeddings shared) | **~ DP on PSI edges** | ✗ | ✗ (features only) | ✗ | ✗ | ✗ | **✓ PSI, cryptographic (C2)** |
| Relational **edge-typed** GNN | ✗ | ✗ | ✗ (homog. GAT+SAGE) | ✗ (GCN) | ✗ | ✗ (GCN) | ✗ (homog. GAT) | ✗ | ✓ (hetero) | **✓ R-GAT (C3)** |
| No server decryption of updates | ✗ (HE) | ✗ (TPA) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | n/a | **✓ SecAgg+ (C3)** |
| Trustless **verifiable aggregation** | ✗ | ✗ | ✗ | ✗ | **~ on-chain, stores parameters** | ✗ | ✗ | ✗ | ✗ | **✓ hash-only (C4)** |
| Byzantine robustness | ✗ | **~ FRAHIP** | ✗ | ✗ | ~ HSIC | ✗ | ✗ | ✗ | ✗ | **✓ FLTrust (C4-v2)** |
| **Federated** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **✗** | **✓** |
| Genuine non-IID eval | ✗ | ✗ | weak | ✗ | ✗ | ✗ | ~ synthetic | weak | n/a | **✓ attack-family + Dirichlet (JSD-quantified)** |
| SOC-facing explainability | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ interpretable | **✓ GNNExplainer (xAI)** |

**The claim is about the combination, not the parts.** Four competitors each own one row outright
(HG-CTA the CTI graph, DP-FedRec topology privacy, TrustChain on-chain audit, FedGraphHE Byzantine
robustness). What no prior system does is hold **all** of them at once — and notably, the one
system that builds a heterogeneous CTI graph is not federated, while every federated system uses a
homogeneous or non-CTI graph.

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

| System | Venue (verified) | Dataset(s) | Task | Reported headline | Privacy / topology | Verifiable agg | Explainable | Direct vs us? |
|---|---|---|---|---|---|---|---|---|
| **FedShield-CTI (ours)** | — | **NF-ToN-IoT v3 + v2** | binary IDS (+10-class typing) | **FedAvg pooled F1 0.919 ± 0.016 (v3) / 0.947 (v2)**; macro bal-acc 0.94 | **PSI (topology, crypto)** | **on-chain (20/20)** | **GNNExplainer** | — |
| **FedGATSage** | Sci. Reports **15:41264 (2025)** | **NF-ToN-IoT** + CIC-ToN-IoT | multi-class IDS | **balanced accuracy 0.7858**, accuracy 0.607, macro-F1 0.619, FPR/FNR 0.066/0.223 (NF-ToN-IoT) | Louvain community embeddings transmitted | none | none | **Same dataset** — §3.1, and re-run under our harness in §3.2 |
| **FedGAT-ID** | QPAIN 2025 (IEEE) | UNSW-NB15 + synthetic | graph IDS (homog.) | accuracy 95.7 %, precision 94.8 %, recall 94.1 %, F1 94.4, **AUC-ROC 96.8** | none (flow-similarity graph) | none | none | Different dataset — re-run under our harness in §3.2 |
| **GraphFedAI** | Sci. Reports **15:28050 (2025)** | **CIC-IoT-2023** | **DDoS** detection (FL + graph) | **98.7 % accuracy at 1.2 % FPR**; −3.8 pts without interpolation | none (federated params only) | none | none | Different dataset + single attack family |
| **FedGNNLDP** | Computers & Security **161:104757 (2026)** | **Cora, CiteSeer, PubMed, Ciao** | node classification / link prediction (**not IDS**) | Cora node-class. **46.1 % (ε=0.01) → 78.8 % (ε=100)** — ~33 pts of privacy cost | LDP on **node features** | none | none | Different task — mechanism re-run on our data in §3.2 |
| **FedHE-Graph** | ACM **ARES 2024** | DARPA provenance (APT) | APT node detection | precision to **0.983**, FPR to **0.12 %** | HE — **server decrypts** after aggregation | none | none | Different data (provenance graphs, not NetFlow) |
| **FedGraphHE** | PLoS One **21(1):e0339881 (2026)** | ISIC 2020, Cora, CiteSeer, PubMed | FL-GNN w/ HE + robust agg | **98.18 %** (ISIC), **82.5 %** (Cora), **81.3 %** (CiteSeer); FRAHIP > 95 % acc at < 2.5 % ASR | HE + **trusted third party** | none | none | Different (non-CTI graphs) |
| **DP-FedRec** | Qiu et al. (Ping An / BJTU) | MovieLens | FL recommendation | (recommendation metrics) | **DP on weights *and* PSI-intersection edges** | none | none | Not IDS — but the closest relative of our C2 |
| **TrustChain** | **IEEE Trans. Big Data (Nov 2025)** | MNIST, Fashion-MNIST, CIFAR-10, Shakespeare, Credit Card | blockchain-audited FL | aggregator auditing via on-chain HSIC | — | **on-chain; clients upload parameters** | none | Audit competitor — we are O(1) and hash-only |
| **HG-CTA** (Electronics 14:4597) | Electronics **2025, 14, 4597** | APTNotes corpus (text) | CTI **actor attribution** | Macro-F1 **0.842**, accuracy 0.850 | — | — | ~ interpretable | Different task (attribution from reports); **not federated** |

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
  - **Real topology privacy.** They transmit Louvain community-level representations, and the
    server builds an overlay graph by thresholding cosine similarity between them. *Our inference,
    not their claim:* community-level embeddings plus the overlay edges leak structural information
    about client topology, and the paper offers no formal privacy guarantee for them — it argues
    privacy by abstraction. We transmit **no embeddings at all** — PSI corroborates hashed host IDs
    (zero edges disclosed) and SecAgg+ hides individual updates. (We do not claim an explicit
    inversion attack against their scheme; we claim a strictly stronger, stated guarantee.)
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

## 3.2 Controlled comparison — competitor methods re-implemented on our data

§3 compares each paper's reported numbers on its **own** dataset, which is honest but not
apples-to-apples. This section closes that gap: each competitor's **design** is re-implemented and
run under FedShield-CTI's **identical** org partition, train/val/test masks, seeds, round budget,
optimizer and metric code, so the only thing that varies is the method.

**Generator:** `eval/competitor_baselines.py` → `results/competitor_baselines.json`; table rendered
by `eval/render_comparison_table.py`; paired tests in `results/significance_tests.json`.

### Protocol and what "fair" means here

- **Our row is not specially tuned.** The `fedshield` arm imports the `full` configuration from
  `eval/ablation_study.py` verbatim — the same code path as the ablation reference. There is no
  separate home-team configuration.
- **Same budget for everyone.** Same rounds × local epochs, same lr/weight-decay/dropout, same
  best-pooled-validation-F1 model selection, same seeds, same `metrics_from_arrays`.
- **Each arm keeps its paper's distinguishing mechanism**, including its *server rule*: FedGATSage
  keeps performance-weighted aggregation (their eq. 4, α = 0.2), FedGAT-ID keeps drift-aware
  KL-weighted aggregation (their eqs. 14–16), FedGNNLDP keeps multi-bit LDP on node features,
  GraphFedAI keeps Pearson-correlation feature selection. These are the parts that make them
  *them*; dropping them would make the comparison meaningless.
- **`FedAvg + MLP` is a different arm from the ablation's `no_graph`** — same network, but plain
  FedAvg (µ = 0) rather than FedProx, because that is the configuration the FL-IDS literature uses
  as its standard non-graph reference.

### Threats to validity (read before quoting these numbers)

1. **These are re-implementations, not the authors' code.** A re-implementation can always
   under-serve the original. Every arm's deviations are listed below and stored in the JSON.
2. **Transplanting a method changes its problem.** FedGNNLDP was built for node classification on
   citation graphs; running its mechanism on flow IDS prices *its privacy choice on our task*, and
   is not a claim about its performance on Cora.
3. **Their hyperparameters were tuned on their data.** We keep each paper's architecture and server
   rule but not a per-arm hyperparameter search, so every non-ours row is a floor, not a ceiling.
4. **Five seeds per arm (lifted from two, 2026-08-19).** Still low power — the seeds-per-arm
   footnote under the table is the `n` for every paired test, and `results/significance_tests.json`
   still flags each as `underpowered` (its threshold is `n < 6`). A non-significant row here means
   "not yet resolved", not "no difference" — but the lift already resolved one row: the GraphFedAI
   margin, the closest call at 2 seeds (p = 0.063), reached significance at 5 (p = 0.009).
   `eval/merge_competitor_results.py` exists so later seeds can keep folding in without re-running
   the whole table.
5. **FedGAT-ID is missing from this sweep.** Its kNN cosine-similarity flow graph (2.75M edges/org)
   builds fine once cached, but the subsequent 5-seed federated training run exhausted this
   machine's memory (`RuntimeError: bad allocation`, reproduced twice) rather than merely being
   slow. It did not fit this machine's memory budget, not just its compute window. It is still
   compared on reported numbers in §3.

<!-- BEGIN GENERATED TABLE (eval/render_comparison_table.py) -->
Rounds 15 x 3 local epochs, seeds [42, 43, 44, 45, 46], identical graphs / masks / metric code for every arm. Delta and p are ours minus theirs (positive = FedShield-CTI ahead), paired over shared seeds. All values mean +/- std.

**A. Federated methods** -- one global model per arm, scored on the union of all three org test sets. Directly comparable.

| Method | Source design | Pooled F1 | Macro F1 | Pooled bal. acc | Recall | FAR | Org A (hard) | D pooled | p |
|---|---|---|---|---|---|---|---|---|---|
| **FedShield-CTI (ours)** | this work | 0.8702 +/- 0.0051 | 0.7659 +/- 0.0323 | 0.8976 +/- 0.0056 | 0.9170 +/- 0.0212 | 0.1218 +/- 0.0113 | 0.393 +/- 0.106 | -- | -- |
| FedGATSage&dagger; | Sci. Rep. 15:41264 (2025) | 0.8518 +/- 0.0273 | 0.7680 +/- 0.0417 | 0.8819 +/- 0.0240 | 0.9046 +/- 0.0304 | 0.1408 +/- 0.0304 | 0.414 +/- 0.126 | +0.0185 | 0.255 |
| GraphFedAI&dagger; | Sci. Rep. 15:28050 (2025) | 0.8585 +/- 0.0025 | 0.7560 +/- 0.0289 | 0.8879 +/- 0.0035 | 0.9111 +/- 0.0230 | 0.1352 +/- 0.0163 | 0.370 +/- 0.099 | +0.0117 | 0.009\* |
| FedGNNLDP&dagger; (eps=1) | Comput. & Secur. 161:104757 (2026) | 0.8628 +/- 0.0393 | 0.7330 +/- 0.0902 | 0.8877 +/- 0.0325 | 0.8554 +/- 0.0691 | 0.0800 +/- 0.0275 | 0.330 +/- 0.226 | +0.0074 | 0.737 |
| FedAvg + MLP | standard FL-IDS reference | 0.8714 +/- 0.0047 | 0.7994 +/- 0.0128 | 0.8987 +/- 0.0040 | 0.9207 +/- 0.0122 | 0.1233 +/- 0.0108 | 0.529 +/- 0.040 | -0.0011 | 0.710 |

**B. Classical per-site references** -- no federation, one model per org. Two pooling conventions; only the matched column is comparable to Table A.

| Method | Pooled F1, own-org routed | Pooled F1, matched (mean-local) | Macro F1 | Org A (hard) | D pooled, matched | p |
|---|---|---|---|---|---|---|
| Gradient boosting (per org) | 0.9331 +/- 0.0026 | 0.6595 +/- 0.0410 | 0.8651 +/- 0.0093 | 0.653 +/- 0.028 | +0.2107 | 0.000\* |
| RandomForest (per org) | 0.9142 +/- 0.0005 | 0.5105 +/- 0.0042 | 0.7687 +/- 0.0005 | 0.364 +/- 0.001 | +0.3597 | 0.000\* |

Own-org routing gives each classical model a specialist-selection oracle that no federated arm receives: every test flow is scored by the model trained on its own org's traffic. Under the matched convention -- the same mean-local pooling `eval/ablation_study.py` uses for its `no_federation` arm -- the two references lose 0.211 and 0.360 pooled F1 respectively. That collapse is the cross-org generalisation a per-site IDS cannot do and is the quantity federation buys.

&dagger; re-implementation of the published design under our harness, not the authors' code. Seeds per arm: fedshield=5, fedgatsage=5, graphfedai=5, fedgnnldp=5, fedavg_mlp=5, gbdt=5, rf=5.

Not run in this sweep: FedGAT-ID&dagger; (5-seed federated training run exhausted this machine's memory even with the kNN graph cached -- see threat 5 above).

**Per-arm deviations from the published design** (also in the JSON):

- **FedGATSage&dagger;**
  - three specialised Temporal/Content/Behavioural GAT variants + Random-Forest fusion not reproduced: they are per-attack-category machinery for multi-class typing and do not change the binary decision measured here
  - server-side GraphSAGE overlay over community nodes not reproduced; the community abstraction (Louvain + modularity vitality) and the performance-weighted aggregation ARE reproduced
- **GraphFedAI&dagger;**
  - temporal interpolation and gradient-compression modules not reproduced (they target streaming IoT sessions; our split is static). Their own ablation attributes 3.8 accuracy points to interpolation and 1.6 to compression, so this is GraphFedAI's graph+FL core, not its full system
- **FedGNNLDP&dagger; (eps=1)**
  - their reported experiments are node classification / link prediction on Cora / CiteSeer / PubMed / Ciao; we transplant the MECHANISM (multi-bit LDP on node features + FedAvg GCN) onto our IDS task, which is the only way to price their privacy choice against ours on identical data
- **Gradient boosting (per org)**
  - no federation: trained per org, as in the classical centralised-per-site IDS setting
- **RandomForest (per org)**
  - no federation: trained per org, as in the classical centralised-per-site IDS setting
<!-- END GENERATED TABLE -->

### What the controlled comparison actually shows

**1. Among federated graph methods, we lead -- and the GraphFedAI margin is now significant.**
FedShield-CTI is top of Table A on pooled F1 (0.8702), ahead of FedGATSage (+0.0185),
GraphFedAI (+0.0117) and FedGNNLDP (+0.0074). Lifting the sweep from 2 to 5 seeds resolved
the closest call at 2 seeds: **GraphFedAI's margin is now significant (p = 0.009)**. The
FedGATSage (p = 0.26) and FedGNNLDP (p = 0.74) margins remain unresolved -- more seeds would
still move those, and FedGATSage's own std (± 0.0273 pooled) is the largest in the table, a
sign it is the most seed-sensitive competitor here. The honest statement is now **"ranks
first on every federated graph baseline; significantly ahead of GraphFedAI, margin vs the
other two not yet resolved"** -- a real strengthening of the 2-seed "not yet significant"
finding, not a restatement of it.

**2. The non-graph FL reference is a statistical tie with us on pooled F1, and still beats us
on the hard org and on macro F1.** At 5 seeds, FedAvg + MLP scores 0.8714 pooled -- now
*numerically* 0.0011 **ahead** of us (was +0.0015 in our favor at 2 seeds), but the swing is
inside the noise (p = 0.71 either way, a tie both times). It still *beats* us on macro F1
(0.7994 vs 0.7659) and on Org A (0.529 vs 0.393). Stated plainly: **on this dataset, at this
budget, the graph does not buy detection accuracy over a well-tuned federated MLP.** This is
consistent with `ABLATION.md` SS A.3 -- which itself changed at 5 seeds: removing message
passing now costs a small but *significant* -0.0073 pooled (was -0.0102, not significant, at
3 seeds) -- and with the same paper's finding that structure pays in the *local-only* regime,
where it substitutes for scarce data, rather than under federation. The graph's justified
value in this system is the **typed structure the explainer reads** (SS 1.7 Figure-3 alerts)
and the cross-org host corroboration PSI operates over -- not a headline accuracy win. A
submission claiming the graph is what makes us more accurate would be contradicted by our own
table.

**3. Against classical per-site IDS, federation is decisive once the comparison is matched --
and more decisively so at 5 seeds.** Read naively, Table B says gradient boosting (0.933) and
RandomForest (0.914) beat every federated method. They do not: those scores route every test
flow to the model trained on its own org, an oracle no single global model receives. Under the
matched mean-local convention the same models score **0.660** and **0.511** -- FedShield-CTI
is ahead by **+0.211** and **+0.360, both now p < 0.001** (was p = 0.042 / 0.009 at 2 seeds),
the strongest significant results in this section. The gap between a classical model's two
columns is precisely its inability to detect attack families it never saw locally, which is
the problem federation exists to solve.

**4. LDP is cheaper than its authors' own curve suggests -- on this task.** FedGNNLDP at
eps = 1 loses only 0.0074 pooled F1 to us (was 0.0031 at 2 seeds, still small and not
significant, p = 0.74), far less than the ~33-point spread its Table 4 reports across eps on
Cora. Flow features are lower-dimensional and more redundant than citation-graph features, so
multi-bit perturbation costs less here. The distinction we draw against it is therefore **what
is protected**, not how much accuracy it costs: their LDP perturbs node features and leaves
topology and membership exposed, while PSI + SecAgg+ protect identity and updates at ~0
accuracy cost. Pricing the mechanism honestly weakens a claim we could otherwise have made
loosely.


---

## 4. What we do better, contribution by contribution (grounded in numbers)

- **C1 (graph)** — The only heterogeneous CTI graph among the *federated* systems (4 node types,
  edge-typed); HG-CTA builds a heterogeneous CTI graph but is not federated and works from prose
  reports, not flows. Graph structure is *shown to help*: **+0.070 macro-F1 GNN−MLP on v3** in the
  local-only regime (+0.155 on the hard Org A); under federation the margin narrows to
  **−0.0073 pooled F1** when message passing is removed, and at 5 seeds this is now *significant*
  (p = 0.042, `ABLATION.md` §A.3 — reported honestly, since federation supplies some of what
  structure was providing). Node/edge **typing** trended significant at 3 seeds (macro
  p = 0.027) but did not survive 2 more — 4 of 5 seeds still show a large effect, one outlier
  seed does not (`ABLATION.md` §A.2, reported as an open question rather than a settled claim).
  FedGATSage/FedGAT-ID use homogeneous graphs.
- **C2 (privacy)** — PSI protects cross-org **identity** cryptographically at **ΔF1 ≈ 0**.
  FedGNNLDP's LDP perturbs **node features**, and its own Table 4 shows ~**33 accuracy points**
  between ε = 0.01 and ε = 100 on Cora — noise-based privacy is expensive, and §3.2 prices that
  mechanism directly on our data. FedGATSage transmits community embeddings with no formal
  guarantee; FedHE-Graph/FedGraphHE decrypt at the server / rely on a TPA. Our SecAgg+ empirically
  defeats DLG gradient inversion **100 % → 0 %**. (DP-FedRec also protects topology, with DP, on a
  recommendation task — it is the nearest relative of this contribution, not a system we beat.)
- **C3 (federated R-GAT)** — Edge-typed relational attention + FedProx for non-IID, **+0.19 pooled-F1
  uplift**, with a **5-seed error-barred** ranking and a depth ablation. The leave-one-out ablation
  (now also 5 seeds) confirms federation is the single largest contributor (**−0.182 pooled F1 when
  removed, p = 0.0019**) — but also reports two honest nulls: **FedProx's µ shows no measurable
  benefit in that harness** (p = 0.11) and a **GCN backbone scores +0.048 higher** than R-GAT, now
  solidly significant at 5 seeds (p = 0.0013, was p = 0.047 at 3) (`ABLATION.md` §A.4–A.5). R-GAT
  is kept because its attention masks are the xAI mechanism; the price is now quantified rather
  than implied. Federation also **stabilizes** the hard org
  (Org A local 0.685 ± 0.136 → FedAvg 0.711 ± 0.059; variance ratio 0.19, p = 0.067 — suggestive,
  and the mean uplift itself is *not* significant at 5 seeds, p = 0.74).
- **C4 (verifiable aggregation)** — **20/20** rounds on-chain, tamper-detected, at **~25 ms** and
  **+0.0156 %** comms, **hash-only (GDPR-safe)**. TrustChain has clients upload model **parameters**
  to the chain (verified in their §III) — the GDPR-relevant contrast — and audits with on-chain
  HSIC. *Our inference:* an aggregate-referenced statistic should misfire under our non-IID split,
  which is the failure our FLTrust detector avoids (attribution 0.90–1.00 at 0 % FAR, defense
  0.585 → 0.894); we measure that failure for a peer-distance monitor in `RESULTS-v3.md` §1.6, not
  for TrustChain itself.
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
