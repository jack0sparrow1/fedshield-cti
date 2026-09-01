# FedShield-CTI vs FedGATSage - full metric-by-metric comparison (NF-ToN-IoT v2)

> **What this is.** A direct, metric-by-metric comparison of **FedShield-CTI** against **FedGATSage**

## 0. Overview

**Setup differences (stated up front, not controlled for):**

| | FedGATSage | FedShield-CTI (v2) |
|---|---|---|
| Task | 8-class multi-class typing | 10-class typing (compared on the shared 8) |
| Clients / partition | 5 clients, balanced-ish (up to 40% size / 25% class skew) | 3 orgs, **non-IID by attack family** (each org a specialist) |
| Federation | GAT-local + GraphSAGE-global, adaptive-weight, **15 rounds** | edge-typed R-GAT, size-weighted FedAvg, **30 rounds** |
| Model width | 256 hidden, 8 heads | 64 hidden, 4 heads |
| Hardware | NVIDIA GPU (PyTorch 1.8 / PyG 2.0.1) | CPU (conda base, torch 2.6 / PyG) |

## 1. Overall multi-class metrics

| Metric | FedGATSage | **Ours - 8-class (matched)** | Ours - 10-class | Verdict (matched) |
|---|---|---|---|---|
| Accuracy | 0.607 | **0.824** | 0.8244 | **Ours +0.217** |
| Balanced accuracy | 0.7858 | 0.7755 | 0.8094 | ~even (-0.010) |
| Macro-F1 | 0.6193 | **0.7718** | 0.7145 | **Ours +0.153** |
| Macro-precision | not reported | 0.8152 | 0.7498 | n/a |
| FPR (benign-vs-attack) | 0.066 | 0.0752 | 0.0752 | ~even (-0.009) |
| FNR (benign-vs-attack) | 0.2234 | **0.0952** | 0.0952 | **Ours -0.128 (misses <half as many attacks)** |

### Baselines reported alongside

| System | Balanced acc | Macro-F1 | Accuracy | Notes |
|---|---|---|---|---|
| FedGATSage Centralized GAT | - (0.8115 in T3) | 0.797 / 0.7975 | 0.811 | their upper bound |
| FedGATSage Centralized GraphSAGE | - (0.8141 in T3) | 0.800 / 0.8003 | 0.814 | their upper bound |
| FedGATSage FedLSTM baseline | 0.713 | 0.6105 | 0.637 | their FL baseline |
| **FedGATSage (federated)** | **0.7858** | **0.6193** | **0.607** | their headline |
| **Ours - typer (8-class)** | **0.7755** | **0.7718** | **~0.824** | matched task |
| Ours - Centralized ref. (binary, pooled) | - | 0.8901 | - | `RESULTS-v2.md` Table 1 [3] |

## 2. Per-attack metrics


| Attack | FedGATSage P / R / F1 / FNR | **Ours P / R / F1 / FNR** | Precision delta |
|---|---|---|---|
| Benign | 0.9986 / 0.9944 / 0.9942 / 0.0056 | 0.8450 / 0.9248 / 0.8831 / 0.0752 | -0.154 |
| Backdoor | 0.9451 / 0.9942 / 0.9750 / 0.0058 | 0.4676 / 0.9902 / 0.6352 / 0.0098 | -0.478 |
| DDoS | 0.8939 / 0.5322 / 0.6354 / 0.4678 | 0.9786 / 0.5795 / 0.7279 / 0.4205 | **+0.085** |
| DoS | 0.3896 / 1.0000 / 0.5721 / 0.0000 | 0.9801 / 0.8742 / 0.9241 / 0.1258 | **+0.591** |
| Injection | 0.9760 / 0.3412 / - / 0.6588 | 0.6752 / 0.3987 / 0.5014 / 0.6013 | -0.301 |
| Password | 0.3890 / 0.6226 / - / 0.3774 | 0.7941 / 0.7122 / 0.7509 / 0.2878 | **+0.405** |
| Scanning | 0.1050 / 0.8029 / - / 0.1971 | 0.8810 / 0.8818 / 0.8814 / 0.1182 | **+0.776** |
| XSS | 0.4197 / 0.9990 / - / 0.0010 | 0.9000 / 0.8424 / 0.8703 / 0.1576 | **+0.480** |

**Classes FedGATSage omits but we report** (footnote): MITM P 0.019 / R 0.980 / F1 0.037 (support
101) and Ransomware P 0.958 / R 0.910 / F1 0.933 (support 100).

## 3. Efficiency and configuration

| Aspect | FedGATSage | FedShield-CTI (v2) | Note |
|---|---|---|---|
| Federation rounds | 15 | 30 | we run longer/cheaper rounds |
| Clients | 5 (balanced-ish) | 3 orgs (attack-family non-IID) | our split is harder |
| Model width | 256 hidden, 8 heads | 64 hidden, 4 heads | we use a ~14x smaller head budget |


## 4. Capability differences

| Capability | FedGATSage | FedShield-CTI |
|---|---|---|
| Topology privacy | Louvain **community embeddings transmitted**, plus a server-built similarity overlay over them; **no formal privacy guarantee** is claimed or proven (privacy by abstraction). *Our reading:* structural information about client topology is exposed; we do not demonstrate an inversion attack | **PSI** over hashed host IDs - zero edges/embeddings transmitted, guarantee stated cryptographically (C2) |
| No server decryption of updates | shares embeddings + params | **SecAgg+** - defeats DLG gradient inversion 100% -> 0%, 0 accuracy cost (`RESULTS-v2.md` S5.4) |
| Verifiable aggregation | none | **on-chain 20/20 rounds** verified, tamper-detected, +0.0156% comms (C4) |
| Byzantine detection under non-IID | none | **FLTrust** (C4-v2): 100% attribution / 0% FAR on the v2 headline attacker (`RESULTS-v2.md` S1.6b) |
| SOC-facing explainability | none | **GNNExplainer** per-alert edge/feature masks (`RESULTS-v2.md` S1.7) |

## 5. SECONDARY: our binary detector (NOT like-for-like)

FedGATSage does not report a binary benign-vs-attack detector, so this panel has **no FedGATSage counterpart** 

| Metric (binary, pooled) | Value |
|---|---|
| Macro-F1 (across orgs) | 0.958 (5-seed 0.958 +/- 0.002) |
| Detection rate (recall) | 95.31% (TP 62133 / (TP+FN 65188)) |
| False-negative rate | 4.69% |
| False-alarm rate (FPR) | 10.07% (FP 3684 / (FP+TN 36600)) |
| FedAvg pooled F1 (5-seed) | 0.9473 +/- 0.0019 |