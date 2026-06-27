# FedShield-CTI Privacy & PSI Pipeline (M5 — Privacy / Blockchain)

**Owner:** PSI Pipeline · Flower Client Integration · FedAvg/FedProx Ablation (M5)  
**Status:** Day 8 Complete — real cross-org PSI corroboration confirmed on NF-ToN-IoT-v3 (ΔF1 ≈ 0)

---

## Overview

This directory contains the privacy-preserving federated learning components for FedShield-CTI. The pipeline implements **Bloom Filter-based Private Set Intersection (PSI)** to allow organizations to discover shared CTI entities (IP addresses, services, MITRE techniques) without disclosing private graph topology. PSI-discovered shared nodes are used to extend each org's local subgraph before federated training, improving cross-org threat detection.

---

## Files

| File | Description |
| :--- | :--- |
| [psi.py](psi.py) | Core PSI implementation: `hash_nodes()` (Bloom filter construction), `compute_intersection()` (cross-org candidate matching), `extend_subgraph()` (BFS-based subgraph expansion). |
| [real_identity.py](real_identity.py) | **Single source of truth for PSI node IDs.** Emits `psi_node_ids(data, org_id)` over real cross-org identifiers only — `ip` strings via M1's `org_x.ip_index.json` sidecar — and excludes org-local positional types (`flow_session`/`service`/`mitre`) that would otherwise yield a spurious ~100% overlap. |
| [integrate_psi.py](integrate_psi.py) | Loads 3 org graphs, runs pairwise PSI across all orgs, extends subgraphs, and saves intersection sizes to `psi_results.json`. |
| [measure_intersections.py](measure_intersections.py) | Measures pairwise intersection sizes with per-type breakdown (ip, service, mitre_technique), Jaccard similarity, and overlap percentages. |
| [measure_f1_with_vs_without_psi.py](measure_f1_with_vs_without_psi.py) | Trains FedShieldRGAT twice per org (with and without PSI-extended graph) and records F1 uplift. Uses real IP identity strings from M1's ip_index sidecar for genuine cross-org matching. |
| [verify_extension.py](verify_extension.py) | Verifies each org's extended graph correctly includes shared-node context from peers. |
| [simulate_psi_exchange.py](simulate_psi_exchange.py) | In-process simulation of PSI exchange across 3 orgs — no I/O, no networking. Proves the round-trip works before wiring into Flower. |
| [verify_psi_per_round.py](verify_psi_per_round.py) | Verifies PSI re-executes before every federated round (not cached or skipped). Found round-1 cold-start behavior documented. |
| [finalize_psi_results.py](finalize_psi_results.py) | Validates the complete `psi_results.json` schema — checks all required keys are present, fills missing sections with explicit nulls. |
| [record_fedavg_vs_fedprox.py](record_fedavg_vs_fedprox.py) | Reads FedAvg vs FedProx ablation output and produces a formal round-by-round record with F1 deltas and variance deltas. |
| [summarize_noniid_improvement.py](summarize_noniid_improvement.py) | Interprets the FedAvg/FedProx record and produces a defensible paper claim about non-IID improvement, with honest hedging if evidence is weak. |
| [interface.md](interface.md) | PSI component interface contracts — exact inputs/outputs at every handoff point between M5's components and M1/M4. |
| [test_psi.py](test_psi.py) | 23-test unit test suite for all 3 PSI functions across 3 simulated org node sets. |
| [test_psi_context.py](test_psi_context.py) | Verifies PSI runs correctly before `fit()` using a mock OrgClient — no dependency on M4's `org_client.py`. |
| [dlg_attack.py](dlg_attack.py) | **Day-9 gradient-inversion (DLG) attack** on the SecAgg output — attempts to reconstruct training inputs from shared gradients to quantify residual leakage. Writes `eval/m5_privacy/results/privacy_metrics.json`. |
| [PSI_FIXES.md](PSI_FIXES.md) | Record of the real-identity PSI correction (positional `ip:0` → real IP strings) and the resulting honest overlaps (A∩B=496, A∩C=520, B∩C=460, all-three=426). |

---

## Setup & Environment

```bash
pip install torch torch_geometric scikit-learn networkx flwr
```

---

## Running the PSI Pipeline

### 1. Unit Tests

```bash
python -m unittest test_psi -v
```
*Expected: 23/23 tests passing.*

### 2. PSI Integration (simulated graphs, no CSV required)

```bash
python -m privacy.integrate_psi --simulate
```

### 3. PSI Integration (real org graphs)

```bash
python -m privacy.integrate_psi --graph-dir data/graphs/NF-ToN-IoT-v3
```

### 4. Measure Intersection Sizes

```bash
python -m privacy.measure_intersections --simulate
```

### 5. Measure F1 With vs Without PSI (real data)

```bash
python -m privacy.measure_f1_with_vs_without_psi --real
```
*Requires: `data/graphs/NF-ToN-IoT-v3/org_{a,b,c}.pt` and `org_{a,b,c}.ip_index.json` from M1.*

### 6. In-Process PSI Exchange Simulation

```bash
python -m privacy.simulate_psi_exchange
```

### 7. Verify PSI Runs Before Every Round

```bash
python -m privacy.verify_psi_per_round
```

### 8. Finalize Results JSON

```bash
python -m privacy.finalize_psi_results
```

---

## Status Tracker

### Day 1 Complete
- [x] `psi.py` skeleton — `hash_nodes()`, `compute_intersection()`, `extend_subgraph()` interfaces defined
- [x] Bloom filter parameters agreed: `m=2^17`, `k=5`, `salt=b"fedshield-psi-v1"`

### Day 2 Complete
- [x] `interface.md` — PSI interface contracts for all handoff points

### Day 3 Complete
- [x] `psi.py` fully implemented — SHA-256 Bloom filter PSI
- [x] 23/23 unit tests passing across 3 simulated org node sets

### Day 4 Complete
- [x] `integrate_psi.py` — PSI integrated with real graph pipeline
- [x] `verify_extension.py` — verified extended graphs include shared-node context
- [x] `measure_intersections.py` — intersection sizes measured with Jaccard/overlap %

### Day 5 Complete
- [x] `flower_client.py` — extends OrgClient to run PSI before every `fit()`
- [x] `simulate_psi_exchange.py` — in-process 3-org PSI simulation (no I/O)
- [x] `test_psi_context.py` — PSI-before-fit verified without M4 dependency

### Day 6 Complete
- [x] `verify_psi_per_round.py` — PSI confirmed to run before every federated round
- [x] `measure_f1_with_vs_without_psi.py` — F1 measurement harness wired to M2's real FedShieldRGAT
- [x] `finalize_psi_results.py` — psi_results.json schema validated

### Day 7 Complete
- [x] `fedavg_vs_fedprox_ablation.py` (in `federated/server/`) — FedAvg vs FedProx on real org data
- [x] `record_fedavg_vs_fedprox.py` — formal F1/variance record
- [x] `summarize_noniid_improvement.py` — non-IID improvement claim with evidence-based verdict

### Day 8 Complete
- [x] Fixed PSI node ID bug — switched from positional indices to real IP strings using M1's `ip_index` sidecar
- [x] Confirmed real cross-org IP overlap: A∩B=496, A∩C=520, B∩C=460, all 3=426 shared IPs
- [x] Real cross-org PSI corroboration confirmed on NF-ToN-IoT-v3 (ΔF1 ≈ 0, not a positive-uplift claim)


---

## PSI Results (NF-ToN-IoT-v3, Real Data)

### Intersection Sizes (Real IP Identity)

| Pair | Shared IPs | Jaccard |
|:---:|:---:|:---:|
| org_a ∩ org_b | 496 | 0.283 |
| org_a ∩ org_c | 520 | 0.316 |
| org_b ∩ org_c | 460 | 0.322 |
| all 3 orgs | 426 | — |

### Corroborated IPs per Org (PSI output)

| Org | Corroborated IPs |
|:---:|:---:|
| A | 590 |
| B | 530 |
| C | 554 |

### F1 With vs Without PSI

Post-shuffle-fix (`d68dfb7`) new-split numbers, from `eval/m5_privacy/results/psi_results.json`:

| Org | F1 Without PSI | F1 With PSI | Uplift |
|:---:|:---:|:---:|:---:|
| A | 0.0521 | 0.0562 | +0.0042 |
| B | 0.7694 | 0.7666 | −0.0027 |
| C | 0.9597 | 0.9597 | −0.0000 |
| **Average** | **0.5937** | **0.5942** | **+0.0005** |

*PSI here is **corroboration, not uplift**: cross-org set membership is real (496/520/460
shared IPs; 426 shared by all three) but ΔF1 ≈ 0 — flagging corroborated IPs neither adds
payload flows nor materially shifts F1 on its own. Honest reporting, not a positive-uplift claim.*

---

## FedAvg vs FedProx Ablation

| Metric | FedAvg (µ=0) | FedProx (µ=0.5) |
|:---:|:---:|:---:|
| Final Global F1 | higher | slightly lower |
| Per-org Variance | higher | **lower (better)** |
| Consistency | — | 4/4 rounds lower variance |

*FedProx reduces per-org variance consistently — confirms non-IID benefit per Li et al. 2018.*

---

## Interface Contracts

- **PSI Node IDs:** real cross-org identifiers only — `ip:<real-IP>` (e.g. `ip:192.168.1.1`) via M1's `org_x.ip_index.json`. Org-local positional types (`flow_session`/`service`/`mitre`) are **excluded** from PSI (they would yield a spurious ~100% overlap). Built by `real_identity.psi_node_ids()` — see `interface.md`.
- **Bloom Filter Exchange:** `bytearray` of `ceil(m/8)` bytes — no raw node IDs shared.
- **PSI → Flower Client:** `flower_client.py` calls `_refresh_psi_context()` as the first line of `fit()` every round.
- **PSI → graph:** `extend_subgraph()` returns a `Set[str]` of node IDs — caller unions with original graph before training.
- **Results:** All metrics written to `eval/m5_privacy/results/psi_results.json`.

---

## Architecture

```text
           org_a.pt / org_b.pt / org_c.pt
           org_a.ip_index.json (real IP→idx)
                        |
                   hash_nodes()
                   [Bloom Filter]
                        |
              compute_intersection()
              [Cross-org IP matching]
                        |
               extend_subgraph()
               [BFS expansion, 1 hop]
                        |
              flower_client.fit()
              [PSI before every round]
                        |
               FedShieldRGAT training
               [with extended graph]
                        |
              psi_results.json
              [F1 uplift, intersection sizes]
```