# FedShield-CTI

**Federated Intrusion Detection via Heterogeneous CTI Graphs, Cryptographic Privacy, Verifiable Aggregation, and Explainable Alerts**

> Targeting ICDCN 2027 — 28th International Conference on Distributed Computing and Networking, NITK Surathkal, Jan 4–7, 2027

---

## Overview

Organizations such as banks, ISPs, and government agencies each observe a fragment of the global threat landscape — but cannot share raw network logs, intrusion indicators, or forensic artifacts due to regulatory, competitive, and legal constraints. This forces each organization to train isolated detection models on incomplete data, while coordinated attackers operate freely across organizational boundaries.

FedShield-CTI addresses this with four core, independently evaluable contributions:

| Contribution | What it does |
|---|---|
| **C1 — Heterogeneous CTI Graph** | Converts raw telemetry into typed threat graphs (5 node types, 5 edge types) using NF-ToN-IoT-v2 |
| **C2 — PSI Cross-Org Privacy** | Bloom-filter PSI over hashed node IDs extends local subgraphs without disclosing any edge/topology |
| **C3 — Federated R-GAT + FedProx** | Edge-typed relational GAT trained across orgs via FedProx; SecAgg+ masks all gradients from the server |
| **C4 — Verifiable Aggregation** | SHA-256 hash commitment per round (blockchain or signed log); orgs verify before installing global model |
| **xAI — Explainable Alerts** *(conditional)* | GNNExplainer on high-confidence detections outputs top-3 edge masks + feature importances per alert |

---

## Team

| Member | Role | Focus |
|--------|------|-------|
| M1 | Cybersecurity | CTI Graph Schema, Org Partitioning, Attack Evaluation |
| M2 | AI/ML | R-GAT Model, Local Training, xAI (GNNExplainer) |
| M3 | Blockchain | AuditChain.sol, Signed Log, C4 Experiments |
| M4 | Blockchain + AI | Flower Server, FedProx, System Integration |
| M5 | Blockchain | PSI Protocol, Flower Client, Privacy Metrics |

---

## Repository Structure

```
fedshield-cti/
├── graph/                   # C1: Heterogeneous CTI Graph Construction (M1)
│   ├── graph_schema.py      # Node/edge taxonomy definitions
│   ├── graph_builder.py     # NF-ToN-IoT-v2 → PyG HeteroData
│   └── org_partition.py     # Non-IID split into 3 org partitions
│
├── model/                   # C3: R-GAT Model + Local Training (M2)
│   ├── model.py             # 2-layer edge-typed R-GAT (HeteroConv)
│   └── local_train.py       # FedProx-regularized local training loop
│
├── federated/
│   ├── server/              # Flower Server + FedProx Aggregator (M4)
│   │   └── server.py
│   ├── client/              # Flower Org Client (M4)
│   │   └── org_client.py
│   └── flower_client.py     # PSI-Integrated Client (M5)
│
├── privacy/                 # C2: PSI Protocol (M5)
│   └── psi.py               # SHA-256 Bloom-filter PSI
│
├── audit/                   # C4: Verifiable Aggregation (M3)
│   ├── AuditChain.sol       # Experiment A: Solidity smart contract
│   ├── contract_wrapper.py  # Web3.py interface
│   └── signed_log.py        # Experiment B: HMAC-SHA256 append-only log
│
├── eval/                    # All Evaluation Scripts
│   ├── m1_cyber/            # Baseline eval, attack category breakdown (M1)
│   ├── m2_aiml/             # Figures, ablation tables (M2)
│   ├── m3_audit/            # C4 blockchain vs. signed log comparison (M3)
│   ├── m4_server/           # Centralized baseline, overhead (M4)
│   └── m5_privacy/          # Privacy metrics, DLG gradient attack (M5)
│
├── results/                 # JSON outputs + figures
├── paper/                   # ICDCN 2027 paper draft (LaTeX)
└── requirements.txt
```

---

## Dataset

**NF-ToN-IoT-v2** — 16.9M NetFlow records across 9 IoT device types, 43 features, 10 labeled attack categories (DoS, scanning, backdoor, injection, MITM, password, ransomware, XSS, DDoS, fuzzing). Class distribution: 63.99% attack / 36.01% benign.

Org partitioning is **non-IID by device category**:

| Org | Devices | Dominant Attacks |
|-----|---------|-----------------|
| Org A | IoT sensors (cameras, thermostats, motion sensors, weather stations) | DoS, Scanning |
| Org B | Network devices (routers, modems) | MITM, Backdoor, DDoS |
| Org C | General compute (phones, watches, smart TVs) | Injection, XSS, Password |

---

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/jack0sparrow1/fedshield-cti.git
cd fedshield-cti
pip install -r requirements.txt
```

### 2. Build CTI graphs

```bash
python graph/graph_builder.py
# Outputs: org_a.pt, org_b.pt, org_c.pt
```

### 3. Start the Flower server (M4)

```bash
cd federated/server
python server.py
```

### 4. Start 3 org clients (separate terminals)

```bash
# Terminal 1 — Org A
ORG_ID=A python federated/client/org_client.py

# Terminal 2 — Org B
ORG_ID=B python federated/client/org_client.py

# Terminal 3 — Org C
ORG_ID=C python federated/client/org_client.py
```

Federated training runs for 20 rounds with FedProx (µ=0.01 default) and SecAgg+ active. Logs are written to `results/` after each round.

---

## Model Architecture

- **2-layer edge-typed Relational GAT** via PyG `HeteroConv`
- Layer 1: 4 attention heads, 64 hidden dims, ELU activation, 0.3 dropout
- Layer 2: 1 head, 32 hidden dims, residual connection
- Separate `W_r` and attention vector `a_r` per edge type (5 sets)
- **Loss**: Focal loss (γ=2, α=0.25) for class imbalance
- **Sampler**: `NeighborLoader` with `num_neighbors=[10, 5]`
- **Optimizer**: Adam, lr=0.001, weight_decay=5e-4

---

## Federated Protocol

| Parameter | Value |
|-----------|-------|
| Framework | Flower 1.8 (`flwr`) |
| Aggregation | FedProx (µ ∈ {0.001, 0.01, 0.1, 1} — swept on validation) |
| Privacy | SecAgg+ (server sees only masked gradient sum) |
| Rounds | 20 federated rounds, 5 local epochs per round |
| Clients | 3 Flower processes (one per org) |

---

## C4 — Verifiable Aggregation (Two Experiments)

After each aggregation round, the server commits `SHA-256(gradient_sum ‖ model_hash ‖ round_id ‖ timestamp)` to an audit record. Org clients call `verifyRound()` before installing the global model.

| | Experiment A — Blockchain | Experiment B — Signed Log |
|---|---|---|
| **Mechanism** | `AuditChain.sol` on Ganache | HMAC-SHA256 append-only chain |
| **Trust model** | Decentralized | Centralized (trusted log location) |
| **Latency** | ~50–200ms (block time) | < 1ms (file I/O) |
| **Complexity** | Solidity + Truffle + Web3.py | Python only |
| **GDPR** | Hash-only — compatible | Hash-only — compatible |

Start Ganache before running Experiment A:

```bash
npm install -g ganache
ganache
cd audit && truffle migrate
```

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Global F1 (malicious class) | Primary detection metric |
| Per-org F1 | Fairness across 3 orgs |
| Federated uplift | F1(FedShield-CTI) − F1(local only) |
| AUC-ROC | Threshold-independent detection |
| Per-attack-category F1 | 10 categories × 3 orgs |
| PSI contribution (ΔF1) | F1 with PSI − F1 without PSI |
| SecAgg privacy | DLG gradient reconstruction rate (target: ~0%) |
| C4 latency | `commitRound()` + `verifyRound()` in ms |
| Byzantine detection rate | C4 flagging of label-flipping client over 20 rounds |
| Communication overhead | MB per round vs. FedAvg baseline |

Run all evaluations:

```bash
python eval/m4_server/full_comparison.py   # Table 1: main results
python eval/m5_privacy/privacy_eval.py     # Table 3: privacy metrics
python eval/m3_audit/audit_comparison.py   # Table 2: C4 comparison
```

---

## Branch Strategy

| Branch | Purpose |
|--------|---------|
| `main` | Stable tagged releases (protected) |
| `develop` | Integration branch |
| `feature/m1-graph` | M1 — CTI graph construction |
| `feature/m2-model` | M2 — R-GAT model and training |
| `feature/m3-audit` | M3 — AuditChain and signed log |
| `feature/m4-server` | M4 — Flower server and FedProx |
| `feature/m5-psi` | M5 — PSI protocol and privacy metrics |

---

## Timeline

| Period | Goal |
|--------|------|
| Jun 14–27, 2026 | 14-day implementation sprint (C1 → C2 → C3 → C4 → eval) |
| Jun 28–30 | Buffer: bug fixes, result cleanup, figure polish |
| Jul 1–10 | Full paper draft |
| Jul 11–20 | Revision round — professor review, sharpen novelty claims |
| Jul 21–28 | Final polish, IEEE citation formatting, EasyChair prep |
| **Jul 30** | **ICDCN 2027 submission deadline (AoE)** |

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the day-by-day breakdown.

---

## Critical Path

> C1 (graph construction) must be complete by Day 5. C3 (federated training) must produce results by Day 8. If either slips by more than 1 day, xAI is deferred and M2 redirects to fix the blocker. The paper can be written without xAI — it cannot be written without federated uplift results.

---

## License

MIT