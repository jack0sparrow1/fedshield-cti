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

Not run in this sweep: FedGAT-ID&dagger;.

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