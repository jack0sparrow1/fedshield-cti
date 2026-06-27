# FedShield-CTI Federated Learning Pipeline (M4 — Blockchain + AI)

**Owner:** Flower Server · FedProx Aggregator · Client Integration (M4 · M5)  
**Status:** Integrated (Day 8). Runs via the repo orchestrator `python main.py`
(graph → PSI → 20-round federated → audit → eval). µ ablation done (µ=0.01 selected);
audit hook commits every round on-chain (primary) + signed-log mirror (verified 20/20).

---

## Files

| File                                  | Description                                                                       |
| ------------------------------------- | --------------------------------------------------------------------------------- |
| `federated/server/server.py`          | Flower server with FedProx strategy, round logging, and audit hook integration    |
| `federated/client/org_client.py`      | Flower client wrapper for graph loading, R-GAT training, and weight serialization |
| `federated/client/test_client.py`     | Lightweight test client for smoke testing                                         |
| `federated/FLOWER_CONTRACT.md`        | Interface contract for client ↔ server communication                              |
| `federated/INTERFACE_CONTRACTS_M4.md` | Consolidated M4 interface contracts                                               |

---

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

**Platform Note**

Windows:

```bash
set ORG_ID=A
```

macOS/Linux:

```bash
ORG_ID=A
```

---

## Running the Project

### Quick Smoke Test (1 round, 1 client)

**Terminal 1 — Server:**
```bash
set FEDSHIELD_NUM_ROUNDS=1 && python federated/server/server.py
```

**Terminal 2 — Org A client:**
```bash
set ORG_ID=A && set FEDSHIELD_LOCAL_EPOCHS=1 && python federated/client/org_client.py
```

Expected: Round completes in ~30 seconds. Logs saved to `eval/m4_server/training_log.json`.

### Full 3-Organization Federated Run (20 rounds, 3 clients)

**Terminal 1 — Server:**
```bash
set FEDSHIELD_NUM_ROUNDS=20 && set FEDSHIELD_MIN_CLIENTS=3 && python federated/server/server.py
```

**Terminal 2 — Org A:**
```bash
set ORG_ID=A && python federated/client/org_client.py
```

**Terminal 3 — Org B:**
```bash
set ORG_ID=B && python federated/client/org_client.py
```

**Terminal 4 — Org C:**
```bash
set ORG_ID=C && python federated/client/org_client.py
```

The server will wait for all 3 clients before starting training. Each round includes local training (5 epochs by default) + FedProx aggregation + evaluation.

---

## Status

### Day 6 Complete

* [x] `org_client.py` — Fully integrated with M2 model, graph loading, FedProx training
* [x] `server.py` — FedProx aggregation, per-round logging, configurable client thresholds
* [x] Weight serialization (numpy ↔ torch.Tensor) verified end-to-end
* [x] One-round smoke test passed: 1 server + 1 client → 1 complete round with F1 metrics
* [x] Logs written to `eval/m4_server/training_log.json`
* [x] Full 3-client 20-round federated training run successfully on `NF-ToN-IoT-v3`
* [x] Implemented adaptive focal loss alpha computation per-organization based on actual attack class distributions to prevent training collapse for highly skewed datasets (e.g., Org A with 17% attack rate)
* [x] Fixed evaluation reporting parsing issue in `read_results.py` to dynamically parse organization IDs (`org_A_f1`, `org_B_f1`, etc.) from logs

### Day 7 Complete

* [x] FedProx µ ablation sweep (µ ∈ {0.001, 0.01, 0.1, 1}); µ=0.01 selected
* [x] Backbone ablation (Table 2) — `eval/m2_aiml/backbone_ablation.py` (corrected: best-epoch early stop, mean±std)

### Day 8 — Integrated

* [x] End-to-end orchestrator `scripts/run_pipeline.py` (graph → PSI → fed → audit → eval)
* [x] PSI-integrated client (`flower_client.py`, M5) wired into the 20-round run
* [x] On-chain audit live & verified (20/20 rounds; `eval/m3_audit/audit_results.json`)

### Pending (Day 9+)

* [ ] `communication_overhead.py` — bytes per round
* [ ] `centralized_eval.py` — centralized upper-bound baseline
* [ ] SecAgg+ gradient masking

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `ORG_ID` | `A` | Organization identifier (A, B, or C) |
| `FEDSHIELD_SERVER_ADDRESS` | `127.0.0.1:8080` | Server address for clients |
| `FEDSHIELD_NUM_ROUNDS` | `20` | Number of federated rounds |
| `FEDSHIELD_LOCAL_EPOCHS` | `5` | Local training epochs per round |
| `FEDSHIELD_PROXIMAL_MU` | `0.01` | FedProx regularization coefficient µ |
| `FEDSHIELD_MIN_CLIENTS` | `1` | Minimum clients before starting training |

## Results

After training completes, check `eval/m4_server/training_log.json` for:
- Per-round F1 and loss per org
- Global F1 and average loss per round
- Federated training timeline

### FedProx $\mu$ Regularization Sweep (Day 7)

We conducted a sweep over the FedProx proximal regularization coefficient $\mu \in \{0.001, 0.01, 0.1, 1.0\}$ to find the optimal constraint strength under the highly non-IID class distributions of `NF-ToN-IoT-v3`. (Re-run on the post-shuffle-fix val/test partition, commit `d68dfb7`.)

| $\mu$ Value | Final Global F1 | Best Global F1 | Best Round | Org A F1 | Org B F1 | Org C F1 | Final Avg Loss |
|-------------|-----------------|----------------|------------|----------|----------|----------|----------------|
| **0.001**   | 0.7654          | 0.7746         | 17         | 0.5090   | 0.8708   | 0.9164   | 0.0337         |
| **0.01**    | 0.7669          | 0.7669         | 20         | 0.4840   | 0.8979   | 0.9187   | 0.0324         |
| **0.1** (Optimal) | **0.7783** | **0.7783** | **20** | **0.5248**| **0.9003**| **0.9098**| **0.0351** |
| **1.0**     | 0.7363          | 0.7473         | 17         | 0.4634   | 0.8546   | 0.8909   | 0.0396         |

![FedProx \mu Regularization Sweep Results](images/mu_sweep_results.png)

> **Note:** the chart above is the pre-shuffle-fix render (µ=0.01 era); the **table is
> authoritative** — it reflects the post-shuffle-fix (`d68dfb7`) re-run where µ=0.1 is optimal.
> No in-repo generator exists yet to re-plot it.

#### Key Observations
1. **Convergence Performance**: $\mu = 0.1$ reaches the highest Global F1 (**0.7783**) and the highest Org A F1 (**0.5248**) — moderate proximal regularization best balances the non-IID orgs on the shuffled partition. (The server default stays $\mu = 0.01$; $\mu = 0.1$ edges it out by ~0.01.)
2. **Over-regularization**: Setting $\mu = 1.0$ penalizes divergence from the global model too strongly, giving the slowest convergence and the lowest Global F1 (**0.7363**).
3. **Weak constraint**: At $\mu \le 0.01$ the client models drift more; F1 lands within ~0.01 of the $\mu = 0.1$ optimum but consistently below it — the sweep is flat across $\mu \le 0.1$, with the drop-off only at $\mu = 1.0$.

---

## Interface Contracts

### M1 → M4

Models provided as:

```python
org_{a,b,c}.pt
```

Loaded using:

```python
torch.load(...)
```

### M2 → M4

Expected interface:

```python
train_one_round()
```

Returns:

```python
{
    "loss": float,
    "f1": float,
    "num_examples": int
}
```

### M4 → M3

Post-aggregation audit hook:

```python
audit.commit_round(round_id, aggregated_model)
```

### M4 ↔ M5

Environment variable:

```bash
ORG_ID=A
```

Clients operate on PSI-extended graphs after integration.

---

## Architecture

```text
                  Flower Server
                     (FedProx)
                          |
          ---------------------------------
          |               |               |
          |               |               |
      Org A           Org B           Org C
      Client          Client          Client
          |               |               |
          ---------------------------------
                          |
                    Aggregation
                          |
                     Audit Hook
                          |
                     Blockchain
```

---

## Notes

* Graph data at `data/graphs/NF-ToN-IoT-v3/org_X.pt` (primary; v2 also supported via `--dataset`)
* M2's `model.py` and `local_train.py` must be importable from the `model/` package
* Flower 1.31.0: `start_server()` and `start_client()` are deprecated but functional
* Training logs: `eval/m4_server/training_log.json`
* Flower audit hook: **live** — calls `audit.backend.contract_wrapper.commit_round()` each round. **On-chain `AuditChain` is the primary record** (source of truth) when a local Anvil chain is up; the HMAC signed-log is the local mirror + automatic fallback. Verified 20/20 rounds.

---

## Next Steps (Day 6+)

1. **Day 6:** Run full 3-client 20-round training (use commands in Running the Project section)
2. **Day 7:** Ablation studies (FedProx µ sweep, backbone comparison, per-attack-category F1)
3. **Day 8:** Integration day + communication overhead measurement
4. **Day 9:** Privacy metrics (DLG attack, Byzantine detection, C4 latency)
