# FedShield-CTI

**Federated Intrusion Detection via Heterogeneous CTI Graphs, Cryptographic Privacy, Verifiable Aggregation, and Explainable Alerts**

> Targeting ICDCN 2027 — 28th International Conference on Distributed Computing and Networking, NITK Surathkal, Jan 4–7, 2027

![status](https://img.shields.io/badge/status-paper--ready%20(5--seed%20error%20bars)-brightgreen)
![python](https://img.shields.io/badge/python-3.10-blue)
![pytorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)
![pyg](https://img.shields.io/badge/PyG-2.8-3c8dbc)
![flower](https://img.shields.io/badge/Flower-1.31-orange)
![audit](https://img.shields.io/badge/audit-on--chain%20(Foundry%2FAnvil)-627eea)
![datasets](https://img.shields.io/badge/data-NF--ToN--IoT%20v3%20%2B%20v2-informational)
![license](https://img.shields.io/badge/license-MIT-green)

**Headline:** federation uplift **+0.19** pooled F1 · gradient-inversion defense **100%→0%** ·
**20/20** rounds verified on-chain at **+0.0156%** comms overhead. Results:
[`RESULTS.md`](RESULTS.md) (index) · [`RESULTS-v3.md`](RESULTS-v3.md) (primary) ·
[`RESULTS-v2.md`](RESULTS-v2.md) (comparison) ·
[`eval/full_comparison_table.md`](eval/full_comparison_table.md) (Table 1) ·
[`ABLATION.md`](ABLATION.md) (leave-one-out component ablation) ·
[`competitive-analysis/COMPARISON.md`](competitive-analysis/COMPARISON.md) (vs prior work,
including competitor methods re-implemented on our data) · paper drafts in [`paper/`](paper/).

---

## Overview

Organizations such as banks, ISPs, and government agencies each observe a fragment of the global threat landscape — but cannot share raw network logs, intrusion indicators, or forensic artifacts due to regulatory, competitive, and legal constraints. This forces each organization to train isolated detection models on incomplete data, while coordinated attackers operate freely across organizational boundaries.

FedShield-CTI addresses this with four core, independently evaluable contributions:

| Contribution | What it does |
|---|---|
| **C1 — Heterogeneous CTI Graph** | Converts raw telemetry into typed threat graphs (4 node types, 3 relation types + reverse edges) from NF-ToN-IoT-v3 (v2 for robustness) |
| **C2 — PSI Cross-Org Privacy** | Bloom-filter PSI over hashed node IDs extends local subgraphs without disclosing any edge/topology |
| **C3 — Federated R-GAT + FedProx** | Edge-typed relational GAT trained across orgs via FedProx; SecAgg+ gradient masking defends against gradient-inversion (DLG) |
| **C4 — Verifiable Aggregation** | SHA-256 hash commitment per round committed **on-chain** to `AuditChain` (primary, immutable ledger; HMAC signed-log as mirror/fallback); orgs verify before installing global model |
| **xAI — Explainable Alerts** *(conditional)* | GNNExplainer on high-confidence detections outputs top-3 edge masks + feature importances per alert |

---

## Status (integration milestone)

All five members' **Day 1–11** deliverables (implementation + results, both datasets) are
integrated into one runnable tree and exercised by `python main.py`
(graph → PSI → 20-round federated → audit → eval). Verified on a clean end-to-end run
(NF-ToN-IoT-v3):

- **C3 federated:** 20 FedProx rounds, global F1 **0.37 → 0.777**; per-org A/B/C ≈ 0.52 / 0.90 / 0.91.
- **C2 PSI:** real cross-org intersections **496 / 520 / 460** (426 shared by all 3 orgs).
  Offline corroboration **ΔF1 ≈ 0** (+0.0005, corroboration) — set membership crosses orgs but
  does not by itself lift F1.
- **C4 audit:** **20/20 rounds committed + verified on-chain** to `AuditChain` (primary; local
  Anvil, chain 31337; 20 tx hashes + on-chain timestamps in `eval/m3_audit/audit_results.json`),
  with a tamper test (flipped commitment → `False`) detected. The HMAC signed-log mirrors every
  round as the automatic fallback.

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the day-by-day mapping and the
latest `results/integration_smoke_report.json`.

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
├── main.py                  # single entry point → scripts/run_pipeline.py
├── scripts/
│   ├── run_pipeline.py      # end-to-end orchestrator (graph→PSI→fed→audit→eval)
│   └── start_local_chain.sh # WSL: Anvil + deploy AuditChain (on-chain audit)
│
├── graph/                   # C1: Heterogeneous CTI Graph Construction (M1)
│   ├── graph_schema.py      # Node/edge taxonomy definitions
│   ├── graph_builder.py     # raw NetFlow → PyG HeteroData
│   └── org_partition.py     # Non-IID split into 3 org partitions
│
├── model/                   # C3: R-GAT Model + Local Training (M2)
│   ├── model.py             # 2-layer edge-typed R-GAT (HeteroConv, GATv2)
│   ├── local_train.py       # FedProx training + best-epoch-on-val early stopping
│   └── early_stopping.py
│
├── federated/
│   ├── server/server.py     # Flower Server + FedProx + per-round audit hook (M4)
│   └── client/
│       ├── org_client.py    # plain Flower org client (M4)
│       └── flower_client.py # PSI-integrated client (M5)
│
├── privacy/                 # C2: PSI Protocol (M5)
│   ├── psi.py               # SHA-256 Bloom-filter PSI
│   ├── real_identity.py     # real cross-org IP identity + corroboration flag
│   └── measure_intersections.py, measure_f1_with_vs_without_psi.py
│
├── audit/                   # C4: Verifiable Aggregation (M3) — Foundry project
│   ├── src/AuditChain.sol   # Solidity contract: commitRound/verifyRound/getRound
│   ├── backend/             # contract_wrapper.py (Web3) + signed_log.py (HMAC) + config.py
│   └── .env                 # on-chain RPC/contract/key (git-ignored)
│
├── eval/                    # Evaluation scripts + results, per member
│   ├── m1_cyber/            # Baseline + federated eval, attack breakdown (M1)
│   ├── m2_aiml/             # Backbone ablation (Table 2), figures (M2)
│   ├── m3_audit/            # audit_results.json: on-chain (primary) + signed-log mirror (M3)
│   ├── m4_server/           # Training logs, µ-sweep (M4)
│   └── m5_privacy/          # PSI intersections + ΔF1 (M5)
│
├── results/                 # JSON outputs, e2e_run_<ts>/, figures
├── paper/                   # ICDCN 2027 paper draft (LaTeX)
├── IMPLEMENTATION_PLAN.md   # day-by-day plan + Day 1–7 status
└── requirements.txt
```

---

## Dataset

**NF-ToN-IoT-v3** (primary) — 27.5M NetFlow records, 46 flow features plus
timestamps, 9 attack categories + benign (backdoor, DDoS, DoS, injection, MITM,
password, ransomware, scanning, XSS). **NF-ToN-IoT-v2** (16.9M records, 38
features) is kept as a robustness/confirmation run on the same code path
(`--dataset NF-ToN-IoT-v2`). Both are sampled stratified by `Attack` (3%, with a
500-row floor per class so rare types — MITM, ransomware — stay above ~100 test
rows), then split 70/10/20 (v3 per-class temporal, v2 stratified-random).

Org partitioning is **non-IID by attack family** (`attack_family` mode); a
Dirichlet mode (`--partition dirichlet --dirichlet-alpha <a>`) ships a controlled
non-IID severity sweep. Under `attack_family`, benign flows are split across all
orgs and attack types are specialized per org:

| Org | Attack types |
|-----|-------------|
| Org A | DoS, Scanning |
| Org B | DDoS, Backdoor, MITM |
| Org C | XSS, Injection, Password, Ransomware |

Non-IID is reported as attack-class JSD (family level: A/B 0.59, A/C 0.62, B/C
0.71) and binary-label JSD (benign-vs-attack). See
[`graph/NF-ToN-IoT-v3_graph_handoff.md`](graph/NF-ToN-IoT-v3_graph_handoff.md)
for the full data card.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt   # run in the conda `base` env (torch 2.6, PyG, flwr 1.31, web3)
```

### 2. Run the whole pipeline end-to-end (one command)

```bash
# graph → PSI → 20-round federated R-GAT+FedProx → on-chain audit → eval
python main.py --mode psi --rounds 20 --local-epochs 5
```

This verifies the v3 graphs, publishes PSI blooms + measures real cross-org
intersections, launches a Flower server + 3 org clients (subprocesses — no Ray
needed), commits every round to the audit layer, and writes a consolidated report to
`results/integration_smoke_report.json` plus a preserved `results/e2e_run_<ts>/`.
Useful flags: `--mode plain`, `--skip-f1`, `--rounds N`,
`--stages graph,psi,fed,audit,eval`.

### 3. Live on-chain audit (primary backend)

On-chain `AuditChain` is the **primary** audit backend (the source of truth). Bring the
chain up first; every round is then committed on-chain and the audit stage cross-verifies
each commitment. If no chain is running the audit layer **degrades gracefully** to the HMAC
signed-log mirror so training never breaks. Foundry/Anvil run in WSL/Ubuntu:

```bash
# in WSL: start Anvil + deploy AuditChain to the audit/.env address
bash scripts/start_local_chain.sh
# then, on the host, run with on-chain commits every round:
python main.py --mode psi --rounds 20 --warmup-rounds 0 --local-epochs 5 --skip-f1
```

### Manual (per-component) run

```bash
python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --format pyg --save
python -m federated.server.server --num-rounds 20 --min-clients 3 &
ORG_ID=A python -m federated.client.org_client &   # repeat for B and C
```

Federated training runs 20 rounds with FedProx (µ=0.01 default); per-round metrics
go to `eval/m4_server/training_log.json`.

---

## Model Architecture

- **2-layer edge-typed Relational GAT** via PyG `HeteroConv`
- Layer 1: 4 attention heads, 64 hidden dims, ELU activation, 0.3 dropout
- Layer 2: 1 head, 32 hidden dims, residual connection
- Separate `W_r` and attention vector `a_r` per edge type (6 directed edge types: 3 relations + reverse)
- **Loss**: per-org class-weighted cross-entropy for binary detection (each org computes its own inverse-frequency weights — no global α); class-balanced focal (γ=2) for multi-class attack typing
- **Training**: full-batch transductive on each org graph (the `NeighborLoader`
  mini-batch path auto-falls-back to full-batch when `pyg-lib`/`torch-sparse` are
  absent, as on the reference CPU env)
- **Optimizer**: Adam, lr=0.001, weight_decay=5e-4

> The M1 baseline/federated evaluation (`eval/m1_cyber/`) uses `to_hetero(GATv2Conv)` as a stand-in detector; the production R-GAT above is M2's.

---

## Federated Protocol

| Parameter | Value |
|-----------|-------|
| Framework | Flower `flwr` 1.31 (real socket server + 3 client processes; no Ray) |
| Aggregation | FedProx (µ ∈ {0.001, 0.01, 0.1, 1} — swept; server default µ=0.01; dataset-optimal µ=0.1 on v3, µ=1.0 on v2) |
| Privacy | PSI cross-org corroboration (C2) integrated; SecAgg+ gradient masking evaluated as a DLG defense (reconstruction 100%→0%, RESULTS §5.4) |
| Rounds | 20 federated rounds, 5 local epochs per round |
| Clients | 3 Flower processes (one per org) |

---

## C4 — Verifiable Aggregation (blockchain-primary)

After each aggregation round the server's audit hook commits a per-round commitment
(`keccak(SHA-256(model))`) to the audit layer. **On-chain `AuditChain` is the primary
backend and the source of truth** — chosen for decentralized, immutable, independently
verifiable records (see [`audit/results/C4_Evaluation_and_Final_Design_Decision.md`](audit/results/C4_Evaluation_and_Final_Design_Decision.md)).
The **HMAC signed-log is a local mirror + automatic fallback**: the wrapper builds the
chain lazily inside try/except, so a missing/flaky chain degrades gracefully to the
signed-log and never breaks training.

| | On-chain (`AuditChain.sol`) — **primary** | Signed Log — mirror / fallback |
|---|---|---|
| **Mechanism** | Solidity contract on a local **Anvil** node (Foundry) | HMAC-SHA256 append-only chain |
| **Trust model** | Decentralized, immutable, tamper-evident ledger; independently verifiable | Centralized (trusted log location, shared secret) |
| **Commit / verify latency** | ~25 ms / ~11 ms (C4 benchmark, native WSL) | ~0.1 ms / ~1 ms (file I/O) |
| **Toolchain** | Foundry (`forge`/`anvil`/`cast`) + Web3.py | Python only |
| **GDPR** | Hash-only — compatible | Hash-only — compatible |

The blockchain's per-round overhead (~25 ms commit) is negligible against a federated
round (seconds–minutes), so the trade buys the stronger trust guarantees. Verified
end-to-end: **20/20 rounds committed and `verifyRound`-True on-chain** (20 tx hashes +
on-chain timestamps), with a tamper test (flipped hash → `False`) detected. (The
integrated run measures ~147 ms/round verify because the host's Python reaches Anvil
across the WSL2 boundary; the C4 benchmark's ~11 ms is the native-WSL figure.) Foundry
lives in WSL/Ubuntu; `audit/.env` holds the RPC / contract address / key (git-ignored).
Bring the chain up with:

```bash
bash scripts/start_local_chain.sh   # in WSL: starts Anvil + deploys AuditChain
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

Run evaluations:

```bash
python main.py --mode psi --rounds 20                                            # end-to-end: global/per-org F1, PSI, audit → results/
python eval/m2_aiml/backbone_ablation.py --epochs 120 --patience 20 --seeds 5    # Table 2: backbone ablation (R-GAT vs SAGE vs GCN)
python -m privacy.measure_f1_with_vs_without_psi --dataset NF-ToN-IoT-v3         # PSI ΔF1 (with vs without corroboration)

# Paper-facing cross-cutting evaluations (one shared harness, v3 primary)
python eval/ablation_study.py --arms all --seeds 42,43,44 --rounds 15            # → ABLATION.md (leave-one-out, Panel A)
python eval/competitor_baselines.py --methods all --seeds 42,43 --rounds 15      # → COMPARISON.md §3.2 (competitors on our data)
python eval/robust_aggregation_baselines.py --rules all --rounds 10              # Krum/Multi-Krum/median vs FLTrust, same attack
python eval/significance_tests.py                                                # paired tests + effect sizes for all of the above
python eval/verify_related_work.py                                               # citation/number evidence from the source PDFs
python eval/merge_competitor_results.py <shards> --out results/competitor_baselines.json  # fold in extra seeds
python eval/render_comparison_table.py                                           # regenerate the §3.2 table from JSON
python eval/generate_paper_figures.py                                            # → results/figures/*.png
```

> **Machine note:** these evaluations are **memory-bandwidth-bound, not core-bound**. Running them
> 3-way parallel was measurably *slower* than sequential (22 s/round → 2.4 min/round). Run one at a
> time with `--threads 4`.

> **Backbone ablation note:** report the **mean ± std over seeds** (the script's PRIMARY
> table), not best-of-N. On v3 the fair ranking is GCN (0.884) > R-GAT (0.829) > SAGE (0.813);
> on v2 (easier, drift-free) SAGE (0.988) leads — backbone choice is dataset-dependent. R-GAT
> is kept as the production model (its attention is the xAI mechanism). See `eval/m2_aiml/VERIFICATION.md`.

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