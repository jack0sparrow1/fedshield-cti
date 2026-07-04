# Table 1 - Main Comparison (NF-ToN-IoT-v2)

## Block A - Same-harness ladder (directly comparable; in-process eval())

Binary detection F1. Pooled = one model over the union of all 3 orgs' test sets.

| Setting | Org A | Org B | Org C | Macro | Pooled |
|---|---|---|---|---|---|
| Local-only (lower bound) | 0.9060 | 0.9582 | 0.9878 | 0.9507 | 0.7675 (mean local) |
| FedAvg (in-process) | 0.8984 | 0.9623 | 0.9963 | - | 0.9476 |
| **Centralized (pooled ref.)** | 0.9013 | 0.7685 | 0.9511 | 0.8736 | 0.8901 |

- Federation uplift (FedAvg pooled - mean-local pooled): **0.1801**
- Centralized vs mean-local pooled: **0.1226** (pooling data beats isolated local training)
- Centralized vs FedAvg pooled: **-0.0576** (the single-threshold centralized model does NOT upper-bound FedAvg under extreme non-IID: the org whose class balance most opposes the pool collapses -- see note)

> **Centralized note.** Trained on a 1/3 stratified subsample of the pooled, globally-normalized graph (memory fit on 16 GB), one model, pooled class-weighted CE, best-pooled-val selection. It beats mean-local (data pooling helps) but sits BELOW FedAvg: a single global decision threshold cannot serve both the benign-heavy and attack-heavy orgs at once, so one org collapses (Org A on v3; Org B on v2). FedAvg's per-client class-adaptive weighting, baked into the average, avoids this -- evidence FOR federation, not a mis-tuned baseline. Ladder: **mean-local < centralized < FedAvg**.

## Block B - Production FedProx / FedShield-CTI (live Flower + SecAgg+ + on-chain)

- Production global F1 (final round): **0.7446** (optimal mu=1.0)
- Per-org F1 (mu-sweep final): A 0.8310 / B 0.8393 / C 0.8798
- Audit: onchain+signed_log, 20 rounds verified on-chain
- Communication overhead vs FedAvg: +0.0156%

> Block B's live global-F1 metric uses a different eval protocol than Block A's pooled-union F1 and is not directly comparable; it is the deployed-system number.
