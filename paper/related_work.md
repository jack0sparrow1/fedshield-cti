# Related Work

> **Draft — Day 13 (M3 + M5).** Summaries and the gap table are distilled from the team's gap
> analysis (`downloads/Updated_Gap_Analysis.docx`). **Citations, venues, and any quantitative claims
> attributed to prior work must be verified against the primary sources before submission** — this
> draft captures the *argument structure*, not verified bibliographic detail. FedGAT-ID is included
> from the reading list but had no detailed gap row; describe it from its primary source.

Federated learning over graphs for intrusion detection sits at the intersection of three lines of
work: (i) federated graph neural networks, (ii) privacy mechanisms for FL (homomorphic encryption,
differential privacy, secure aggregation, PSI), and (iii) verifiable/robust aggregation. We survey
eight representative systems and show that **none jointly** provides a heterogeneous CTI graph,
cryptographic topology privacy, a relational federated GNN, and trustless verifiable aggregation.

## Per-system summary and the gap FedShield-CTI closes

- **FedHE-Graph** — federated GNN with homomorphic-encryption-secured transmission. *Gaps:* the
  server still sees plaintext gradients after decryption (no protection against gradient leakage);
  centralized server is a single point of failure; simulated FL on one partitioned dataset; no
  explainability for SOC analysts. *We close:* SecAgg+ (server never decrypts an individual update),
  the C4 verifiable-aggregation layer, a genuine 3-org non-IID split, and GNNExplainer alerts.

- **FedGraphHE** — federated graph learning with HE and a trusted third party (TPA) for decryption.
  *Gaps:* relies on a TPA (unavailable in adversarial settings); no measured gradient-reconstruction
  analysis; weak Byzantine threat model; evaluated only on citation/medical/image graphs, never on
  CTI/network data. *We close:* SecAgg+ removes any TPA; we run a DLG/iDLG inversion attack as an
  empirical privacy proof (100 %→0 % reconstruction); a 1-of-3 label-flipping Byzantine red-team;
  and evaluation on NF-ToN-IoT CTI graphs.

- **FedGATSage** — hybrid GAT + GraphSAGE with Louvain community abstraction. *Gaps:* the community
  abstraction is mathematically reversible (no real privacy) and lets the server infer client
  topology; poor rare-attack (scanning) detection; high training cost (~7.5 h/GPU); tested on few
  mildly-non-IID clients. *We close:* PSI + SecAgg replace the reversible abstraction (no embeddings
  transmitted); relational edge-typed attention; a lighter R-GAT (no community-detection stage); and
  a quantified non-IID split (Jensen–Shannon divergence between org label distributions).

- **DP-FedRec** — federated recommendation over user–item graphs with an honest-aggregator
  assumption. *Gaps:* recommendation graphs cannot represent CTI entities; GCN treats all neighbours
  equally; FedAvg diverges under non-IID; aggregation integrity is unverified. *We close:* the
  heterogeneous CTI graph (C1), the relational edge-typed GAT (C3), FedProx for non-IID, and the C4
  audit layer.

- **TrustChain** — blockchain-audited FL using on-chain HSIC anomaly detection. *Gaps:* HSIC flags
  legitimate non-IID organizations as malicious; heavy on-chain matrix operations are too slow for
  real-time response; storing model vectors on-chain conflicts with GDPR. *We close:* FedProx
  handles non-IID *natively* (aggregation separated from audit); C4 uses an O(1), sub-millisecond
  SHA-256 hash commitment (no on-chain matrix ops); and only **hashes** are stored on-chain
  (GDPR-compatible, unlinkable).

- **FedGNNLDP** — federated GNN with local differential privacy. *Gaps:* LDP perturbs node features
  but not edge/topology structure, and injects 15–30 % accuracy loss. *We close:* PSI protects
  topology cryptographically with **zero** noise/accuracy cost; graph structure is shown to *help*
  detection on v3 (§Evaluation) rather than being degraded by privacy noise.

- **FedGAT-ID** — federated graph-attention intrusion detection (homogeneous). *Gap (from reading
  list — verify against source):* homogeneous IP-only graph, no cryptographic topology protection,
  no trustless verifiable aggregation. *We close:* heterogeneous typed graph + PSI + C4.

- **FedProx** (Li et al., 2020) — the aggregation strategy we build on. It solves non-IID client
  drift via a proximal term but is a **generic** framework with: no gradient privacy (server sees
  all updates), no topology protection, no aggregator audit, no CTI-specific schema, and manual µ
  tuning. *We close:* SecAgg+ (C3), PSI (C2), the C4 audit, the C1 CTI graph, and an empirical µ
  sweep — i.e. FedShield-CTI is FedProx *hardened* for cross-org threat intelligence.

## Consolidated gap table

| Capability | FedHE-Graph | FedGraphHE | FedGATSage | DP-FedRec | TrustChain | FedGNNLDP | FedGAT-ID | FedProx | **FedShield-CTI** |
|---|---|---|---|---|---|---|---|---|---|
| Heterogeneous CTI graph | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | **✓ (C1)** |
| Cryptographic **topology** privacy | ✗ | ✗ | ✗ (reversible) | ✗ | ✗ | ✗ (features only) | ✗ | ✗ | **✓ PSI (C2)** |
| Relational edge-typed GNN | ✗ | ✗ | partial | ✗ (GCN) | ✗ | ✗ (GCN) | ✗ (homog.) | ✗ | **✓ R-GAT (C3)** |
| No server decryption of updates | ✗ (HE) | ✗ (TPA) | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | **✓ SecAgg+ (C3)** |
| Trustless verifiable aggregation | ✗ | ✗ | ✗ | ✗ | partial (slow) | ✗ | ✗ | ✗ | **✓ on-chain (C4)** |
| Genuine non-IID eval | ✗ | ✗ | weak | ✗ | ✗ | ✗ | — | ✓ | **✓ attack-family + Dirichlet** |
| SOC-facing explainability | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | **✓ GNNExplainer (xAI)** |

**Positioning.** FedShield-CTI is, to our knowledge, the first federated IDS to jointly deliver a
heterogeneous CTI graph, cryptographic cross-org topology privacy, a relational federated GNN, and
trustless verifiable aggregation, with explainable alerts — validated end-to-end on two CTI datasets.
