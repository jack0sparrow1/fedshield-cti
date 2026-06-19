# FedShield-CTI Federated Learning Pipeline (M4 — Blockchain + AI)

**Owner:** Flower Server · FedProx Aggregator · Client Integration (M4 · M5)  
**Status:** Day 5 Complete — End-to-end federated training verified with org_client.py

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

### Day 5 Complete

* [x] `org_client.py` — Fully integrated with M2 model, graph loading, FedProx training
* [x] `server.py` — FedProx aggregation, per-round logging, configurable client thresholds
* [x] Weight serialization (numpy ↔ torch.Tensor) verified end-to-end
* [x] One-round smoke test passed: 1 server + 1 client → 1 complete round with F1 metrics
* [x] Logs written to `eval/m4_server/training_log.json`

### Day 6 Ready

* [ ] Full 3-client 20-round training (just run the commands above)
* [ ] Monitor loss/F1 convergence across rounds

### Pending (Day 8+)

* [ ] `communication_overhead.py` — Log bytes per round (Day 8 deliverable)
* [ ] `centralized_eval.py` — Upper-bound baseline (Day 9 deliverable)
* [ ] SecAgg+ integration (M5 / blockchain)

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

* Graph data must be at `data/graphs/NF-ToN-IoT-v2/org_X.pt` (where X ∈ {a,b,c})
* M2's `model.py` and `local_train.py` must be importable from `model/` package
* Flower 1.31.0: `start_server()` and `start_client()` are deprecated but functional
* Training logs: `eval/m4_server/training_log.json`
* Flower blockchain audit hook: dormant until M3 implements `audit.backend.contract_wrapper`

---

## Next Steps (Day 6+)

1. **Day 6:** Run full 3-client 20-round training (use commands in Running the Project section)
2. **Day 7:** Ablation studies (FedProx µ sweep, backbone comparison, per-attack-category F1)
3. **Day 8:** Integration day + communication overhead measurement
4. **Day 9:** Privacy metrics (DLG attack, Byzantine detection, C4 latency)
