# Abstract (draft)

> **Draft — Day 14 (M1).** ~230 words. Numbers from `paper/evaluation.md`. Tighten to the venue's
> word limit before submission.

Organizations defending large networks each see only a fragment of the global threat landscape yet
cannot pool raw telemetry due to regulatory, competitive, and legal constraints — an asymmetry that
favours attackers who operate across organizational boundaries. Existing federated intrusion
detection systems fail to exploit this setting on three fronts: they discard the relational
structure of cyber-threat intelligence (CTI), they leak private graph topology during
neighbourhood sharing, and they require organizations to trust a central aggregator. We present
**FedShield-CTI**, a federated IDS that closes all three gaps at once. Each organization builds a
**heterogeneous CTI graph** (typed hosts, flow-sessions, services, and MITRE techniques) and trains
a 2-layer **edge-typed relational GAT** across three non-IID organizations with FedProx and secure
aggregation. Cross-organization corroboration uses **Private Set Intersection** over hashed host
identities, revealing shared indicators but **zero edge topology**, and a per-round SHA-256
commitment to an **on-chain audit ledger** lets any organization verify aggregation integrity
without a trusted aggregator. On NF-ToN-IoT-v3 and NF-ToN-IoT-v2, federation lifts pooled detection
F1 by **+0.19** over isolated local training; graph structure adds **+0.07** F1 on v3; secure
aggregation drops gradient-inversion success from **100 % to 0 %**; and **20/20** aggregation rounds
are verified on-chain at **+0.0156 %** communication overhead. GNNExplainer attributes scanning
alerts to host fan-out structure rather than port entropy. We report honest negatives — PSI's direct
ΔF1 ≈ 0, hash-commitment integrity is not Byzantine detection — that sharpen the design's scope.
