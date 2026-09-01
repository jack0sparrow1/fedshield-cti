# Related Work

> **Status: verified against primary sources (2026-08-17).** Every citation, venue, dataset and
> quantitative claim below was checked against the PDFs in `downloads/research_papers/` using
> `eval/verify_related_work.py` (evidence digest: `eval/related_work_evidence.txt`). The earlier
> draft was distilled from the team gap analysis (`downloads/Updated_Gap_Analysis.docx`) and
> contained **five material errors**, all corrected here and listed in §Corrections. Claims that
> remain *our inference* rather than a reported result are labelled inline as such.

Federated learning over graphs for intrusion detection sits at the intersection of three lines of
work: (i) federated graph neural networks, (ii) privacy mechanisms for FL (homomorphic encryption,
differential privacy, secure aggregation, PSI), and (iii) verifiable/robust aggregation. We survey
nine representative systems and show that **none jointly** provides a heterogeneous CTI graph,
cryptographic topology privacy, a relational federated GNN, and trustless verifiable aggregation
with SOC-facing explanations.

---

## Per-system summary (verified)

- **FedGATSage** — Al Tfaily, Ghalmane, Brahmia, Hazimeh, Jaber & Zghal, *Graph-based federated
  learning approach for intrusion detection in IoT networks*, **Scientific Reports 15:41264 (2025)**,
  doi:10.1038/s41598-025-25175-1. Client-side GAT over an IP-node graph, Louvain community
  abstraction, server-side GraphSAGE over a community overlay; performance-weighted aggregation
  (α = 0.2). Datasets **NF-ToN-IoT and CIC-ToN-IoT** — the only dataset overlap with us.
  Reported on NF-ToN-IoT: accuracy 0.607, **balanced accuracy 0.7858**, macro-F1 0.619,
  FPR/FNR 0.066/0.223; their centralized references reach 0.811 (GAT) / 0.814 (GraphSAGE) accuracy;
  federated LSTM baseline 0.713 balanced accuracy. Communication overhead reduced ~85 %.
  *Gaps:* community embeddings are transmitted, and that abstraction is invertible enough for the
  server to infer client topology (**our inference**, not a claim they make); precision collapses on
  the classes their recall-first design sacrifices (Scanning 0.105, Password 0.389, DoS 0.390,
  XSS 0.420); no verifiable aggregation; no explainability.
  *We close:* PSI + SecAgg+ transmit **no** embeddings; on-chain audit; GNNExplainer alerts.

- **FedGAT-ID** — Alom, Ullah, Islam, Niloy, Islam & Firdaus, *FedGAT-ID: Federated Graph Attention
  Network with Client Drift-Aware Aggregation for Distributed Cyber Threat Detection*, **QPAIN 2025
  (IEEE)**, doi:10.1109/QPAIN66474.2025.11172169. Flow-as-node graph with cosine-similarity edges
  (S_ij ≥ τ), GAT (8 heads × 64 → 1 head × 128) + dense 128→64→32→1, weighted BCE, and
  **drift-aware aggregation** ω_k = 1/(1 + KL(P_k‖P_g)). 60 033 parameters.
  Datasets **UNSW-NB15 + a synthetic federated set**. Reported: accuracy 95.7 %, precision 94.8 %,
  recall 94.1 %, F1 94.4 %, AUC-ROC 96.8. Their own ablation: GAT 94.1 → FedGAT 91.8 →
  FedGAT+Drift 93.2 → full 95.7 accuracy.
  *Gaps:* homogeneous flow-similarity graph (no CTI entity types); no cryptographic privacy; no
  verifiable aggregation; no explainability.
  *We close:* the typed CTI graph (C1), PSI (C2), the C4 audit, xAI.

- **GraphFedAI** — Anjum, Dutta, Elrashidi, Shahab, Aldrees, Shaikh & Aljohani, *GraphFedAI
  framework for DDoS attack detection in IoT systems…*, **Scientific Reports 15:28050 (2025)**,
  doi:10.1038/s41598-025-10826-0. Session-based dynamic graph modelling, Pearson-correlation feature
  selection, interpolation-aware GNN training, FedAvg. Dataset **CIC-IoT-2023**; task **DDoS
  detection** (not general IDS). Reported: **98.7 % accuracy at 1.2 % FPR**; their ablation gives
  −3.8 accuracy points without the interpolation module and −1.6 without compression.
  *Gaps:* single attack family (DDoS); no topology privacy; no verifiable aggregation; no
  explainability.

- **FedGNNLDP** — Liu, Zhang, He & Fang, *FedGNNLDP: Federated graph neural network with locally
  differential privacy*, **Computers & Security 161:104757 (2026)**, doi:10.1016/j.cose.2025.104757.
  Local DP applied to **node feature vectors** via the multi-bit mechanism of Sajadmanesh &
  Gatica-Perez (2021), contrasted against NbAFL parameter perturbation; 2-layer GCN (hidden 16),
  3 clients, 400 rounds, ε ∈ {0.01, 0.1, 1, 2}. Datasets **Cora, CiteSeer, PubMed, Ciao** — citation
  and social graphs. Tasks **node classification and link prediction**; this is **not an IDS paper**.
  Privacy cost, read from their Table 4: Cora node-classification accuracy runs 46.1 % (ε = 0.01) →
  78.8 % (ε = 100), i.e. roughly **33 accuracy points** between strong and negligible privacy.
  *Gaps:* noise-based privacy with a large accuracy price; no CTI graph; no verifiable aggregation.
  *We close:* PSI protects cross-org identity **cryptographically at ΔF1 ≈ 0**, and we price their
  mechanism directly on our data (`results/competitor_baselines.json`, arm `fedgnnldp`).

- **DP-FedRec** — Qiu, Huang, Wang, Huang & Xiao, *A Privacy-Preserving Subgraph-Level Federated
  Graph Neural Network via Differential Privacy* (Ping An Technology / Beijing Jiaotong University).
  Dataset **MovieLens**; task recommendation. **Uses PSI to extend each client's local graph** and
  applies DP to the weights *and to the edges of the PSI intersection graph*.
  *Note (correction):* DP-FedRec therefore **does** protect topology — via noise, on a
  recommendation task. It is the closest published relative of our C2 design and the acknowledged
  blueprint for the K-hop subgraph extension in `RESULTS-v3.md` §5.3. Our differentiation is that
  the protection is cryptographic rather than noisy (ΔF1 ≈ 0) and the domain is CTI, **not** that
  they lack topology privacy.

- **FedHE-Graph** — Mansour Bahar, Ferrahi, Messai, Seba & Amrouche, *FedHE-Graph: Federated
  Learning with Hybrid Encryption on Graph Neural Networks for Advanced Persistent Threat
  Detection*, **ACM ARES 2024**, doi:10.1145/3664476.3670466. Dataset **DARPA provenance graphs**
  (APT detection). Reported: improves MAGIC's precision to **0.983** and reduces FPR to **0.12 %**
  (elsewhere 0.945 precision, FPR 0.19 % vs 0.2 %).
  *Gaps:* the server decrypts after aggregation, so individual updates are recoverable at the
  server; provenance graphs, not NetFlow; no explainability.
  *We close:* SecAgg+ (no individual update is ever visible), plus an empirical DLG inversion test.

- **FedGraphHE** — Zuo, Feng, Ping, Tao, Sun & Chen, *FedGraphHE: A privacy-preserving federated
  graph neural network framework with dynamic homomorphic encryption and robust aggregation*,
  **PLoS One 21(1):e0339881 (2026)**, doi:10.1371/journal.pone.0339881. Three modules: DAPHE
  (partitioned HE), HMAGT (graph transformer), **FRAHIP (Byzantine-resilient aggregation)**.
  Datasets **ISIC 2020 (medical imaging), Cora, CiteSeer, PubMed**. Reported: 98.18 % (ISIC),
  82.5 % (Cora), 81.3 % (CiteSeer); FRAHIP holds accuracy above 95 % with attack success < 2.5 %.
  *Note (correction):* FedGraphHE has an explicit, evaluated Byzantine-robust aggregator — the
  earlier "weak Byzantine threat model" characterisation was wrong. The honest gaps are its
  reliance on a trusted third party for decryption and that it is never evaluated on CTI/network
  data.

- **TrustChain** — Hallaji, Razavi-Far & Saif, *TrustChain: A Blockchain Framework for Auditing and
  Verifying Aggregators in Decentralized Federated Learning*, **IEEE Transactions on Big Data,
  November 2025** (arXiv:2502.16406v2). Scores aggregators before selection and audits them after,
  monitoring statistical independence between client updates and the aggregate via **HSIC**.
  Datasets **MNIST, Fashion-MNIST, CIFAR-10, Shakespeare, Credit Card** — no IDS dataset.
  *Verified:* each node "uploads its parameters θ_i to the blockchain" — so **model vectors, not
  hashes, go on-chain**, which is the GDPR-relevant difference from our commit-a-hash design.
  *Our inference (not their claim):* an aggregate-referenced independence statistic is structurally
  fragile under our kind of non-IID split, because the honest hard org is itself the update-space
  outlier — we measure exactly this failure for a peer-distance monitor in `RESULTS-v3.md` §1.6
  (≈40 % attribution, ~55 % false-positive rate). TrustChain is evaluated on shuffled IID-ish
  partitions and reports no non-IID CTI result, so this is a reasoned expectation, not a reported
  weakness of their system.
  *We close:* O(1) SHA-256 commitment (no on-chain matrix algebra), hash-only storage, and a
  server-reference FLTrust detector that survives our non-IID split.

- **HG-CTA (Electronics 14:4597)** — Mead & Arabo, *APT Attribution Using Heterogeneous Graph Neural
  Networks with Contextual Threat Intelligence*, **Electronics 2025, 14, 4597**,
  doi:10.3390/electronics14234597. Tripartite graph of APT groups, contextualised TTPs and Cyber
  Kill Chain stages, SBERT-embedded TTP nodes. Dataset **APTNotes**. Reported **Macro-F1 0.842,
  accuracy 0.850**.
  *Note (correction):* this **is** a heterogeneous CTI graph — the earlier claim that no competitor
  builds one is false as stated. The accurate claim is narrower and still holds: it attributes
  actors from prose CTI reports, is **not federated**, has no privacy mechanism, and does not do
  flow-level intrusion detection.

- **FedProx** (Li et al., MLSys 2020) — the aggregation strategy we build on: a proximal term to
  control client drift. Generic; no gradient privacy, no topology protection, no aggregator audit,
  no CTI schema, and manual µ tuning. *We close:* SecAgg+ (C3), PSI (C2), the C4 audit, the C1 CTI
  graph, and an empirical µ sweep — FedShield-CTI is FedProx *hardened* for cross-org CTI.

---

## Consolidated gap table

Revised so every cell matches the verified source. `~` marks a capability the system has in a
weaker or differently-scoped form.

| Capability | FedHE-Graph | FedGraphHE | FedGATSage | DP-FedRec | TrustChain | FedGNNLDP | FedGAT-ID | GraphFedAI | HG-CTA | **FedShield-CTI** |
|---|---|---|---|---|---|---|---|---|---|---|
| Heterogeneous **CTI** graph | ✗ (provenance) | ✗ | ✗ (homog. IP) | ✗ (user–item) | ✗ | ✗ (citation) | ✗ (flow-sim.) | ✗ (session) | **~ (CTI, but reports)** | **✓ (C1)** |
| **Topology** privacy | ✗ | ✗ | ✗ (embeddings shared) | **~ DP on edges** | ✗ | ✗ (features) | ✗ | ✗ | ✗ | **✓ PSI, crypto (C2)** |
| Relational **edge-typed** GNN | ✗ | ✗ | ✗ | ✗ (GCN) | ✗ | ✗ (GCN) | ✗ (homog. GAT) | ✗ | ✓ (hetero) | **✓ R-GAT (C3)** |
| No server decryption of updates | ✗ (HE) | ✗ (TPA) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | n/a | **✓ SecAgg+ (C3)** |
| Trustless **verifiable aggregation** | ✗ | ✗ | ✗ | ✗ | **~ (on-chain, stores params)** | ✗ | ✗ | ✗ | ✗ | **✓ hash-only (C4)** |
| Byzantine robustness | ✗ | **~ FRAHIP** | ✗ | ✗ | ~ HSIC | ✗ | ✗ | ✗ | ✗ | **✓ FLTrust (C4-v2)** |
| Federated | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **✗** | **✓** |
| Genuine non-IID eval | ✗ | ✗ | weak | ✗ | ✗ | ✗ | ~ synthetic | weak | n/a | **✓ attack-family + Dirichlet** |
| SOC-facing explainability | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ interpretable | **✓ GNNExplainer** |

**Positioning (revised and defensible).** Individual capabilities in this table are not new: HG-CTA
builds a heterogeneous CTI graph, DP-FedRec protects topology with DP, TrustChain audits
aggregation on-chain, FedGraphHE resists Byzantine clients. **What is new in FedShield-CTI is the
combination**: no prior system delivers a heterogeneous CTI graph *and* cryptographic (zero-cost)
topology privacy *and* a relational federated GNN *and* hash-only trustless verifiable aggregation
*and* per-alert explanations — and none of the CTI-graph systems is federated at all.

---

## Corrections applied (2026-08-17)

Errors found in the previous draft and in `competitive-analysis/COMPARISON.md`, all traced to the
gap-analysis document rather than the papers:

1. **GraphFedAI's reported numbers were another paper's.** "Binary accuracy 99.76 %, F1 99.85 %,
   multiclass F1 98.56 % on EdgeIIoTset" belongs to **Abdul Mazid et al.** (PCA + CNN, Edge-IIoTset /
   NSL-KDD), quoted inside GraphFedAI's related-work section. GraphFedAI's own result is **98.7 %
   accuracy at 1.2 % FPR on CIC-IoT-2023**, and its dataset list (EdgeIIoTset, BoT-IoT, N-BaIoT,
   NSL-KDD, CICIDS2017) was wrong — it uses **CIC-IoT-2023**.
2. **FedGNNLDP's "15–30 % accuracy cost of LDP" was a misattribution.** That range is the paper's
   *centralized-vs-federated* gap (§4.2.1), not the price of LDP. The LDP cost is separate and
   larger (~33 points on Cora between ε = 0.01 and ε = 100). Its datasets were also wrong: **Cora /
   CiteSeer / PubMed / Ciao**, with **no NF-\*** dataset and no IDS task.
3. **TrustChain's datasets were wrong** — MNIST, Fashion-MNIST, CIFAR-10, Shakespeare and Credit
   Card, **not UNSW**. Its on-chain storage of model parameters is **confirmed**. Its "flags honest
   non-IID clients as malicious" was **our inference**, now labelled as such.
4. **DP-FedRec does protect topology** (DP on the PSI intersection graph's edges); marking it ✗ was
   wrong. Our differentiator is cryptographic-vs-noisy, not presence-vs-absence.
5. **FedGATSage's year** was 2024 in the draft; it is **2025** (Sci. Rep. 15:41264). Its reported
   metrics were otherwise accurate. Additionally **FedGraphHE's Byzantine robustness** was
   understated ("weak"), and **HG-CTA does build a heterogeneous CTI graph**, so the blanket claim
   that no competitor does was false as written.

Reproduce the evidence with `python eval/verify_related_work.py`.
