---
marp: true
title: FedShield-CTI
paginate: true
---

<!-- Day-14 10-slide deck. Renders with Marp (marp SLIDES.md -o slides.pdf) or any slide tool that
     splits on '---'. ~10 min talk. Numbers from paper/evaluation.md. -->

# FedShield-CTI
### Federated Intrusion Detection over Heterogeneous CTI Graphs
Cryptographic privacy · verifiable aggregation · explainable alerts
**ICDCN 2027** · M1–M5

---

## 1. Problem (1 min)
- Banks, ISPs, agencies each see **a fragment** of the threat landscape.
- Cannot pool raw logs (regulatory / competitive / legal) → **isolated models on incomplete data**.
- Attackers cross org boundaries freely; defenders don't.
- Federated learning is the fix — but existing **FL-IDS** fall short.

---

## 2. Gap analysis (1 min)
Existing FL-IDS fail on three measurable fronts:
1. **Discard relational structure** — flat / IP-only graphs.
2. **Leak graph topology** — shared embeddings expose *which entities connect*; LDP protects
   node features, and pays for it: FedGNNLDP's own results span ~33 accuracy points between
   strong and negligible privacy.
3. **Trust the aggregator** — no independent verification of correct aggregation.

*No prior system solves all three jointly.*

---

## 3. System: C1–C4 + xAI (2 min)
- **C1** Heterogeneous CTI graph — `ip`/`flow_session`/`service`/`mitre`, edge-typed.
- **C2** PSI over hashed **real host IDs** — shared indicators, **zero topology**.
- **C3** Edge-typed **R-GAT** + **FedProx** + **SecAgg+** across 3 real Flower clients.
- **C4** Per-round SHA-256 commitment **on-chain** (AuditChain) — trustless verify.
- **xAI** GNNExplainer alerts for SOC analysts.

Pipeline: graph → PSI → federated → on-chain audit → eval (`main.py`).

---

## 4. Main result — Table 1 (2 min)
Binary detection F1, pooled = one model over all 3 org test sets (v3):

| Setting | Pooled F1 |
|---|---|
| Local-only (mean) | 0.726 |
| **FedAvg** (5 seeds) | **0.919 ± 0.016** |
| Centralized (pooled ref.) | 0.863 |
| Production FedShield-CTI (global) | 0.777 |

**Federation uplift +0.19.** Graph helps on v3 (+0.070 GNN−MLP). Federation also *stabilizes* the
hard org: Org A 0.685 ± 0.136 (local) → 0.711 ± 0.059 (FedAvg). Honest: centralized is *not* a
clean upper bound — a single global threshold collapses the opposite-balance org (Org A → 0.07).

---

## 5. xAI alert example (1 min)
- Org A scanning flow, confidence 0.97.
- GNNExplainer top-3: **IP host-fan-out edges + packet-volume features**.
- *Not* classic port-entropy — **relational structure carries the signal**.
- Delivered as a structured Figure-3 alert (node · confidence · top-3 cause).

---

## 6. Privacy (1 min)
- **PSI:** real cross-org intersections (426 hosts shared by all 3 orgs) — **zero edges disclosed**.
  Honest: direct 1-bit ΔF1 ≈ 0; value is in K-hop subgraph extension.
- **SecAgg+ vs DLG gradient inversion:** reconstruction **100% → 0%**, at **zero** accuracy cost.

---

## 7. Verifiability — C4 (1 min)
- **20/20** rounds committed + verified **on-chain** (AuditChain, Anvil).
- Tamper test → **detected**. Only hashes stored (GDPR-friendly).
- **+0.0156%** communication overhead vs FedAvg — security is ~free on the wire.
- Honest scope: hash-commitment = tamper-evident **integrity**, *not* Byzantine detection (0/20 by
  design) → per-client commitment is C4-v2.

---

## 8. Ablations (30 s)
- **Backbone** (5 seeds): dataset-dependent — GCN>R-GAT>SAGE (v3), SAGE>GCN>R-GAT (v2).
  R-GAT kept: attention *is* the xAI mechanism.
- **Depth:** 2-layer optimal; 3-layer oversmoothed (embedding var 2.0→0.76).
- **FedProx µ:** optimal flips 0.1 (v3) ↔ 1.0 (v2).

---

## 9. Byzantine detection + defense (C4-v2, done)
- Naive peer-distance fails under non-IID (honest Org A is the outlier).
- **FLTrust** server-reference trust: **0.90–1.00 attribution in 5/6 attacker cases**, low FPR
  (honest boundary: v2 attacker-A 0.55, an already-easy org).
- Robust aggregation **defends**: attacked F1 **0.585 → 0.894** (+0.31 recovery).

## Future work
- **Live SecAgg+** wiring; per-client on-chain trust commitment.
- PSI K-hop subgraph extension in the live path; larger client counts; temporal graphs.

---

## 10. Summary
- First FL-IDS to **jointly** deliver heterogeneous CTI graph + PSI topology privacy +
  relational federated GNN + trustless verifiable aggregation + explainable alerts.
- **+0.19** federation uplift · **100%→0%** inversion defense · **20/20** on-chain · **+0.0156%** overhead.
- Honest negatives reported throughout → sharp, defensible scope.

**Thank you.** · code + results: `RESULTS-v3.md` / `RESULTS-v2.md`
