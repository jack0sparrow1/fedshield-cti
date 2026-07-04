# Methodology (System Design)

> **Draft — Day 13 (M2).** Describes the **shipped** system as implemented and measured, not the
> Day-1 aspirational design. Notable divergences from the original plan are flagged inline (they are
> deliberate, empirically-driven choices). Config values match `CLAUDE.md` and the eval scripts.

FedShield-CTI is a four-contribution pipeline (C1–C4) plus an explainability layer (xAI). C1 and C2
run at initialization; C3 and C4 run every federated round. The integrated system is driven by
`main.py` (stages: graph → PSI → federated → audit → eval).

## C1 — Heterogeneous CTI Graph Construction (`graph/`)

Each organization converts its raw NetFlow telemetry into a **typed heterogeneous graph**
(`torch_geometric.data.HeteroData`) with **four node types** and **three modelled relations plus
their reverses**:

- **Nodes:** `ip` (host, 2 features: log1p-degree + z-scored aggregates), `flow_session`
  (the classification target; **46 NetFlow features** on v3 / 38 on v2, log1p + train-mask z-scored),
  `service` (`[port, protocol, L7_PROTO]`, z-scored), and `mitre_technique` (auxiliary, dropped
  before message passing).
- **Relations (+ `rev_*`):** `ip —communicates_with→ ip`, `ip —generates→ flow_session`,
  `flow_session —uses→ service`. The `flow_session —maps_to→ mitre_technique` edge is **excluded
  from the model as a label leak**.

> *Divergence from plan:* the Day-1 design proposed five node types (IP/domain/hash/CVE/user) and a
> `triggers` edge; the shipped schema is the four types above with `flow_session` as the detection
> unit (not IP nodes), because NF-ToN-IoT telemetry cleanly instantiates hosts, flows, and services,
> and per-flow labels give a well-posed, leak-free detection task.

**Non-IID organization split.** Flows are partitioned across three organizations by **attack
family** (Org A: DoS/Scanning · Org B: DDoS/Backdoor/MITM · Org C: XSS/Injection/Password/
Ransomware), producing genuine label-distribution skew. A **Dirichlet** partition mode
(`α ∈ {0.1,0.3,0.5,1,5}`) provides a controlled non-IID-severity sweep. Each organization's flows
carry a `train/val/test` split (70/10/20); on v3 the held-out 30 % is a temporally-drifting future
window (post-"shuffle-fix" i.i.d. val/test cut), on v2 it is stratified random.

## C2 — Privacy-Preserving Cross-Org Corroboration via PSI (`privacy/`)

Before training, organizations run a **Bloom-filter Private Set Intersection** over **SHA-256-hashed
real host identities** (`ip:<address>`). The protocol reveals only the *intersection* of host
identifiers shared between organizations — **no edges, no adjacency, no neighbour lists, no
features**. Each org annotates its local graph with a 1-bit "corroborated-by-peer" signal for shared
hosts.

> *Divergence from plan:* the plan hashed *positional* node IDs (`ip:0`); this was found to produce
> spurious ~100 % overlap (every org has an `ip:0`), so the shipped protocol hashes **real IP
> strings** and excludes positional-only node types. An offline **payload/K-hop subgraph-extension**
> arm is provided as an upper bound (shares shared-host flows) but is *not* in the live path.

## C3 — Federated Relational GAT with FedProx + Secure Aggregation (`model/`, `federated/`)

**Model.** A **2-layer edge-typed relational GAT** (R-GAT): two `GATv2Conv` layers lifted to the
heterogeneous graph via `HeteroConv`, with **separate attention/weight parameters per edge type**
(`W_r`, `a_r`), 4 heads, hidden 64, dropout 0.5, ELU (≈ 87.9 k parameters). Attention is conditioned
on edge type, so a `communicates_with` edge and a `generates` edge contribute differently to a
flow's embedding. The reverse relations let signal flow both ways (host↔flow↔service).

**Loss.** **Per-organization class-weighted cross-entropy** (each org computes its own
inverse-frequency weights). *Divergence from plan:* focal loss (γ=2) was the Day-1 default but was
**empirically tested and rejected** — class-balanced focal collapsed the mid-frequency scanning
class without improving macro-F1; weighted CE is retained.

**Federation.** Real **Flower** deployment — a socket server plus **three org client subprocesses**
(not simulation) — using the **FedProx** strategy. The proximal coefficient µ is swept over
{0.001, 0.01, 0.1, 1.0}; the dataset-optimal value is **µ = 0.1 on v3** and **µ = 1.0 on v2**
(0.01 is the server default). Training runs 20 rounds × 5 local epochs, full-batch transductive.

**Privacy of updates.** **SecAgg+** pairwise-masked aggregation is evaluated as the defense against
gradient inversion: the server sees only the masked sum, never an individual update. *Status:* the
DLG/iDLG gradient-inversion attack is run against raw vs. SecAgg-masked gradients as an empirical
privacy proof (C3 privacy metric).

## C4 — Verifiable Aggregation Layer (`audit/`)

After each aggregation round the server commits a per-round SHA-256 commitment
(`hash(model ‖ round ‖ …)`) to an audit record. Organizations call `verifyRound()` before installing
the global model; a hash mismatch is cryptographic proof of tampering. **On-chain `AuditChain.sol`
is the PRIMARY backend** (a Solidity contract on a local Foundry/Anvil node, chain 31337); the
**HMAC-SHA256 signed log is a local mirror and automatic fallback** — the Web3 chain object is built
lazily inside `try/except`, so a missing/flaky chain degrades gracefully and never crashes training.
*Divergence from plan:* the plan used Ganache; the shipped chain is Foundry/Anvil. The audit backend
label is `onchain+signed_log` when the chain was reachable, else `signed_log`.

Verification of C4's threat model (measured, §Evaluation): C4 provides tamper-evident **integrity**,
not Byzantine anomaly detection — because the server commits only the *aggregate* hash, a
label-flipping client produces a *valid* hash of a poisoned-but-untampered aggregate. Per-client
on-chain commitment + an update-distance monitor is proposed as C4-v2.

## xAI — GNNExplainer Alert Explanation (`eval/m2_aiml/`)

Post-hoc **GNNExplainer** (PyG native) runs on high-confidence (>0.85) true-positive malicious flows
from the held-out test set, emitting the top-3 edge masks and node-feature importances per alert,
mapped to CTI indicator categories (`eval/m1_cyber/structured_alerts.py` → Figure 3). xAI is
GAT-only by design — the attention edge-masks *are* the explanation mechanism, which is why the
R-GAT is retained as the production backbone even where a plain GCN scores marginally higher.

## Reproducibility

Conda `base` (PyTorch 2.6, PyG 2.8, Flower 1.31, web3), CPU, seed 42. End-to-end:
`python main.py --mode psi --rounds 20 --local-epochs 5`. Every stage writes JSON to `eval/m*/` and
`results/`; the on-chain audit requires a local Anvil node (WSL) and otherwise falls back to the
signed log.
