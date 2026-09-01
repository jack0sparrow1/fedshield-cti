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
**no edges, no adjacency, no features**. *Gap:* no federated **IDS** applies cryptographic
protection to cross-org graph sharing; LDP protects node features at substantial accuracy cost
(FedGNNLDP's own Table 4 spans ~33 points on Cora between ε = 0.01 and ε = 100), and the closest
relative — DP-FedRec — protects PSI-intersection edges with *noise*, on recommendation rather than
CTI. *Demonstrated:*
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
hash-commitment provides tamper-evident **integrity**, not Byzantine anomaly detection (0/20 by
design). We then *close that gap* with **C4-v2**: an FLTrust-style server-referenced trust score
(trust = ReLU(cos(update, clean-reference))) that **detects** a 1-of-3 label-flipper with **0.90–1.00
attribution in 5 of 6 attacker×dataset cases** and low FPR where naive peer-distance fails (chance),
and whose robust aggregation **defends** — recovering pooled F1 from 0.585 to 0.894 (+0.31). We
report the honest boundary: the one weak case (v2 attacker-A, 0.55) is where the compromised org is
already attack-heavy so its flipped update barely anti-aligns with the reference. Per-client on-chain
commitment of the trust score is the natural C4 integration.

**xAI (utility layer) — explainable alerts.** Post-hoc GNNExplainer on high-confidence detections
emits top-3 edge/feature attributions per alert. *Gap:* prior FL-IDS give no SOC-facing
justification. *Demonstrated:* scanning alerts explained by **host fan-out structure + packet
volume** (not port entropy), delivered as structured Figure-3 alerts.
