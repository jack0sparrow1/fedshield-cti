# FedShield-CTI — End-to-End Run 20260623_1543

Dataset **NF-ToN-IoT-v3** · PSI-integrated federated client · 20 rounds · FedProx µ=0.01 · 5 local epochs.

## Pipeline (all 5 stages, all 5 members)
graph (M1) -> PSI (M5) -> federated R-GAT+FedProx (M2/M4) -> blockchain audit (M3) -> eval

## Federated training (C3)
- Rounds logged: **20**
- Global F1: **0.2141 -> 0.7454**
- Final per-org F1: {'org_A_f1': 0.4527, 'org_B_f1': 0.8727, 'org_C_f1': 0.9108}

## PSI (C2)
- Intersection sizes (real IPs): org_a_b=496, org_a_c=520, org_b_c=460
- ΔF1 (with vs without PSI, **uncapped**): **Δ=-0.005** (with=0.6374 without=0.6424) — net-neutral; per-org A=-0.021, B=+0.006, C=0.000. PSI corroboration gives no offline F1 gain.

## Blockchain audit (C4) — LIVE on-chain
- Backend: **signed_log+onchain**, verified_all=**True**
- On-chain: 20 rounds, **20/20 tx committed**, all verified=**True**
- Tamper test detected: **True** · chain_id=31337 · contract=0x5FbDB2315678afecb367f032d93F642f64180aa3
- Mean on-chain verify latency: **141.448 ms** · signed-log verify: 1.943 ms

## Files
`training_log.json` (per-round F1) · `audit_results.json` (per-round on-chain verified + tx) ·
`psi_intersections.json` · `graph_summary.json` · `server.log` + `client_{A,B,C}.log` ·
`e2e_report.json` (master) · `pipeline_stdout.log`.
