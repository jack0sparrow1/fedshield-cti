# Contributions

> **Draft — Day 14 (M3 + M5).** The four core contributions (C1–C4) plus the xAI utility layer, each
> stated as *what we did · what the gap was · what we demonstrated*. Numbers from
> `paper/evaluation.md`.

**C1 — Heterogeneous CTI graph construction.** We convert raw NetFlow telemetry into a per-org typed
heterogeneous graph (`ip`, `flow_session`, `service`, `mitre_technique`; three modelled relations +
reverses; `maps_to` excluded as a label leak) with a `flow_session`-level detection task and a
non-IID attack-family organization split. *Gap:* prior FL-IDS use flat or homogeneous IP-only graphs.
*Demonstrated:* graph structure yields **+0.070 macro-F1** over a feature-only MLP on v3 (+0.155 on
the hard Org A), and the typed graph supports a 10-class attack typer that gains **+0.262 macro-F1**
under federation.

**C2 — Privacy-preserving cross-org corroboration via PSI.** Organizations run Bloom-filter Private
Set Intersection over SHA-256-hashed **real host identities**, revealing only shared indicators —
**no edges, no adjacency, no features**. *Gap:* no federated GNN applies cryptographic *topology*
protection to graph sharing; LDP protects features only, at 15–30 % accuracy cost. *Demonstrated:*
real cross-org intersections (426 hosts shared by all three orgs on v3) with **zero topology
disclosure** and **zero accuracy cost**; we honestly report that the direct 1-bit corroboration
ΔF1 ≈ 0 and that the realizable value lies in K-hop subgraph extension (+0.009 upper bound).

**C3 — Federated relational GAT with FedProx + secure aggregation.** A 2-layer edge-typed R-GAT
(GATv2, per-relation attention) trained across three real Flower clients with FedProx (dataset-
optimal µ = 0.1 on v3, 1.0 on v2) and SecAgg+ masking. *Gap:* prior work uses homogeneous GNNs, HE
that decrypts at the server, or LDP noise. *Demonstrated:* **+0.19 pooled-F1** federation uplift; a
principled backbone/depth ablation (2-layer optimal; oversmoothing at 3); and SecAgg+ that defeats
gradient inversion (**100 %→0 %** reconstruction) at **zero** accuracy cost.

**C4 — Verifiable aggregation without a trusted aggregator.** A per-round SHA-256 commitment is
written on-chain to `AuditChain.sol` (Foundry/Anvil, primary) with an HMAC signed-log fallback;
organizations verify before installing the global model. *Gap:* prior FL-IDS assume an honest
aggregator or use expensive/GDPR-conflicting on-chain computation. *Demonstrated:* **20/20** rounds
committed + verified on-chain, tamper **detected**, at **O(1) / ~25 ms** commit and **+0.0156 %**
communication overhead; only hashes are stored (GDPR-compatible). We honestly delimit the guarantee:
hash-commitment provides tamper-evident **integrity**, not Byzantine anomaly detection
(detection 0/20 by design), motivating per-client on-chain commitment as future work.

**xAI (utility layer) — explainable alerts.** Post-hoc GNNExplainer on high-confidence detections
emits top-3 edge/feature attributions per alert. *Gap:* prior FL-IDS give no SOC-facing
justification. *Demonstrated:* scanning alerts explained by **host fan-out structure + packet
volume** (not port entropy), delivered as structured Figure-3 alerts.
