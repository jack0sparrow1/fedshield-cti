```markdown
# FedShield-CTI

Federated Intrusion Detection via Heterogeneous CTI Graphs, Cryptographic Privacy, Verifiable Aggregation, and Explainable Alerts

## Team Members

| Member | Role | Focus |
|--------|------|-------|
| M1 | Cybersecurity | CTI Graph Schema, Partitioning, Evaluation |
| M2 | AI/ML | R-GAT Model, Local Training, xAI |
| M3 | Blockchain | AuditChain.sol, Signed Log, C4 |
| M4 | Blockchain+AI | Flower Server, FedProx, Integration |
| M5 | Blockchain | PSI Privacy, Flower Client, Privacy Metrics |

## Repository Structure

```
fedshield-cti/
├── graph/                      # C1: Heterogeneous CTI Graph Construction (M1)
├── model/                      # C3: R-GAT Model + Training (M2)
├── federated/
│   ├── server/                 # Flower Server + FedProx (M4)
│   ├── client/                 # Flower Client SDK (M4)
│   └── flower_client.py        # PSI-Integrated Client (M5)
├── privacy/                    # C2: PSI Protocol (M5)
├── audit/                      # C4: Verifiable Aggregation (M3)
├── eval/                       # All Evaluation Scripts
│   ├── m1_cyber/              # Baseline, Attack categories (M1)
│   ├── m2_aiml/               # Figures, Ablations (M2)
│   ├── m3_audit/              # C4 comparison (M3)
│   ├── m4_server/             # Centralized baseline, overhead (M4)
│   └── m5_privacy/            # Privacy metrics, DLG attack (M5)
├── results/                    # JSON outputs + figures
└── paper/                      # ICDCN 2027 paper draft
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Server (M4)

```bash
cd federated/server
python server.py
```

### 3. Start Clients (3 terminals)

```bash
# Terminal 1 - Org A
ORG_ID=A python federated/client/org_client.py

# Terminal 2 - Org B  
ORG_ID=B python federated/client/org_client.py

# Terminal 3 - Org C
ORG_ID=C python federated/client/org_client.py
```

## Branch Strategy

- `main` - Stable, tagged releases (protected)
- `develop` - Integration branch
- `feature/m1-graph` - M1 work
- `feature/m2-model` - M2 work
- `feature/m3-audit` - M3 work
- `feature/m4-server` - M4 work
- `feature/m5-psi` - M5 work

## Day-by-Day Progress

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)

## License

MIT
```
