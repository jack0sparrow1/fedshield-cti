# M4 — Blockchain + AI

**Owner:** Flower Server · FedProx Aggregator · Client Integration (shared with M5)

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

### Server

```bash
python federated/server/server.py
```

The server waits for three clients before starting Round 1.

### Three-Organization Simulation

Terminal 1:

```bash
python federated/server/server.py
```

Terminal 2:

```bash
set ORG_ID=A && python federated/client/test_client.py
```

Terminal 3:

```bash
set ORG_ID=B && python federated/client/test_client.py
```

Terminal 4:

```bash
set ORG_ID=C && python federated/client/test_client.py
```

### Real Client

After M2 delivers the training implementation:

```bash
set ORG_ID=A && python federated/client/org_client.py
```

Replace `test_client.py` with `org_client.py` when using the actual training pipeline.

---

## Status

### Completed

* [x] `server.py` — FedProx strategy, round callbacks, aggregation logging
* [x] `test_client.py` — Smoke-test client
* [x] `org_client.py` — Integration skeleton
* [x] `FLOWER_CONTRACT.md` — Client ↔ server protocol specification
* [x] `INTERFACE_CONTRACTS_M4.md` — Centralized M4 contract definitions

### Pending

* [ ] SecAgg+ implementation (awaiting Flower version verification)
* [ ] `communication_overhead.py` (Day 8 deliverable)
* [ ] `centralized_eval.py` (Day 9 deliverable)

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

* `org_client.py` depends on M2 delivering `model.py` and `local_train.py`.
* `test_client.py` can be used independently for server validation.
* The Flower server is blockchain-agnostic.
* Blockchain interactions are delegated through M3's `contract_wrapper.py`.

---

## Current Focus

1. Complete integration with the M2 training pipeline.
2. Verify SecAgg+ compatibility with the selected Flower version.
3. Implement communication overhead measurement.
4. Add centralized evaluation and benchmarking.
5. Finalize blockchain audit integration with M3.
