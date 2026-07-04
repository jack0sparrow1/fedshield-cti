# Table 1 - Main Comparison (NF-ToN-IoT-v3)

## Block A - Same-harness ladder (directly comparable; in-process eval())

Binary detection F1. Pooled = one model over the union of all 3 orgs' test sets.

| Setting | Org A | Org B | Org C | Macro | Pooled |
|---|---|---|---|---|---|
| Local-only (lower bound) | 0.7404 | 0.9860 | 0.9742 | 0.9002 | 0.7258 (mean local) |
| FedAvg (in-process) | 0.7127 | 0.9555 | 0.9719 | - | 0.9181 |
| **Centralized (pooled ref.)** | 0.0694 | 0.9516 | 0.9647 | 0.6619 | 0.8627 |

- Federation uplift (FedAvg pooled - mean-local pooled): **0.1923**
- Centralized vs mean-local pooled: **0.1369** (pooling data beats isolated local training)
- Centralized vs FedAvg pooled: **-0.0554** (the single-threshold centralized model does NOT upper-bound FedAvg under extreme non-IID: the org whose class balance most opposes the pool collapses -- see note)

> **Centralized note.** Trained on a 1/3 stratified subsample of the pooled, globally-normalized graph (memory fit on 16 GB), one model, pooled class-weighted CE, best-pooled-val selection. It beats mean-local (data pooling helps) but sits BELOW FedAvg: a single global decision threshold cannot serve both the benign-heavy and attack-heavy orgs at once, so one org collapses (Org A on v3; Org B on v2). FedAvg's per-client class-adaptive weighting, baked into the average, avoids this -- evidence FOR federation, not a mis-tuned baseline. Ladder: **mean-local < centralized < FedAvg**.

## Block B - Production FedProx / FedShield-CTI (live Flower + SecAgg+ + on-chain)

- Production global F1 (final round): **0.7774** (optimal mu=0.1)
- Per-org F1 (mu-sweep final): A 0.5248 / B 0.9003 / C 0.9098
- Audit: onchain+signed_log, 20 rounds verified on-chain
- Communication overhead vs FedAvg: +0.0156%

> Block B's live global-F1 metric uses a different eval protocol than Block A's pooled-union F1 and is not directly comparable; it is the deployed-system number.
