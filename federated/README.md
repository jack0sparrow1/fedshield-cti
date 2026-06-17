# M4 — Blockchain + AI

**Owner:** Flower Server · FedProx Aggregator · Client Integration (shared with M5)

---

## Files I Own

| File | Description |
|------|-------------|
| `federated/server/server.py` | Flower server with FedProx strategy, round logging |
| `federated/client/test_client.py` | Lightweight test client for server smoke tests |

---

## Setup

```bash
pip install -r requirements.txt
```

> **Windows note:** commands below use `set ORG_ID=A`. On Mac/Linux use `ORG_ID=A` (no `set`).

---

## Running

### Server only

```bash
python federated/server/server.py
```

Server starts and waits for 3 clients before beginning Round 1.

### Full 3-org simulation (4 terminals)

```bash
# Terminal 1 — Server
python federated/server/server.py

# Terminal 2 — Org A
set ORG_ID=A && python federated/client/test_client.py

# Terminal 3 — Org B
set ORG_ID=B && python federated/client/test_client.py

# Terminal 4 — Org C
set ORG_ID=C && python federated/client/test_client.py
```

---

## Status

- [x] `server.py` — FedProx strategy, round callback, logging
- [x] `test_client.py` — smoke test client (no real training, fast)
- [ ] SecAgg+ — pending Flower version check
- [ ] `communication_overhead.py` — Day 8 deliverable