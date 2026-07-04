# Communication Overhead - FedShield-CTI vs FedAvg (NF-ToN-IoT-v2)

Model: production R-GAT, 87,362 float32 params (341.3 KB / direction / client). 3 clients, 20 rounds.

| Scheme | Per round | 20-round total | Overhead vs FedAvg |
|---|---|---|---|
| FedAvg (baseline) | 2.000 MB | 39.991 MB | - |
| FedProx (mu scalar only) | 2.000 MB | 39.991 MB | +0.0000% |
| **FedShield-CTI (SecAgg+ + on-chain)** | 2.000 MB | 39.997 MB | **+0.0156%** |

Added bytes/round: SecAgg pairwise seeds 96 B + on-chain commit 232 B = 328 B (0.0156% of the FedAvg round).

Takeaway: the model weights dominate the wire; FedShield-CTI's privacy (SecAgg+ additive masks are same-size) and verifiability (a single 32-byte SHA-256 commitment per round) add a negligible fraction over vanilla FedAvg.
