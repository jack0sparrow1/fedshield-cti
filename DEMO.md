# FedShield-CTI — 5-Minute Demo Walkthrough

A scripted live demo of the full pipeline. Run everything in the conda **`base`** env from the repo
root. Total time ~5 minutes. Each step says **what to run** and **what to point at**.

> On-chain audit (Step 4) needs a local Anvil node in WSL; if it isn't up, the audit **degrades
> gracefully to the signed-log** and the demo still works — just narrate that C4 fell back.

---

## Step 0 (before the audience) — optional: bring up the chain
```bash
MSYS_NO_PATHCONV=1 wsl bash scripts/start_local_chain.sh   # vendors forge-std, builds, anvil + deploy
```

## Step 1 — Graph construction (C1) · ~45 s
**Run:**
```bash
python graph/graph_builder.py --dataset NF-ToN-IoT-v3 --org A --format pyg
```
**Show:** the printed node/edge type counts — `ip`, `flow_session`, `service`, `mitre_technique`;
3 relations + reverses; the **`Leakage check: ok (no maps_to in model graph)`** line. Point out this
is a *typed* threat graph, not a flat flow table.

## Step 2 — Federated training, live (C3) · ~90 s
**Run (short, plain mode, 2 rounds):**
```bash
python main.py --mode plain --rounds 2 --skip-f1
```
**Show:** the 5 pipeline stages (graph → PSI → federated → audit → eval); the **per-round global F1
climbing**; the real Flower **server + 3 org client** processes. Narrate: "the full 20-round run
reaches global F1 0.777 — see `RESULTS-v3.md` §4.2." (This run also refreshes local logs; the
committed 20-round results are the headline numbers.)

## Step 3 — Detection ladder + an explained alert (xAI) · ~60 s
**Show the comparison table (already computed):**
```bash
cat eval/full_comparison_table.md
```
Point at the ladder: **mean-local 0.726 < centralized 0.863 < FedAvg 0.918**, federation uplift
**+0.19**. Then the alert:
```bash
sed -n '1,40p' eval/m1_cyber/figure3_alerts.md
```
**Show:** an Org-A scanning alert, confidence 0.97, top-3 cause = **host fan-out edges + packet
volume** (not port entropy). "The relational structure explains the detection."

## Step 4 — Verifiable on-chain audit (C4) · ~45 s
**Show the audit record:**
```bash
python -c "import json;d=json.load(open('eval/m3_audit/audit_results.json'));print('backend:',d['backend']);print('rounds on-chain verified:',d['onchain']['num_rounds_onchain'],'/ 20');print('tamper detected:',d['onchain']['tamper_test_detected'])"
```
**Show:** `backend: onchain+signed_log`, **20/20** rounds verified on-chain, tamper test **detected**.
Narrate: "any org verifies aggregation integrity before installing the model — no trusted
aggregator, and only hashes go on-chain (GDPR-friendly), at +0.0156% comms overhead."

## Step 5 — Privacy proof (C2/C3) · ~30 s
```bash
python -c "import json;d=json.load(open('eval/m5_privacy/results/privacy_metrics.json'));print('DLG raw success:',d['raw']['reconstruction_success_rate_pct'],'%  | SecAgg success:',d['secagg']['reconstruction_success_rate_pct'],'%')"
```
**Show:** gradient-inversion reconstruction **100% → 0%** under SecAgg+. Close on: "cross-org PSI
shares indicators with **zero** topology disclosure."

---

## One-liner (if time is short)
```bash
python main.py --mode psi --rounds 20 --local-epochs 5   # full end-to-end (needs the chain for on-chain audit)
```
Then walk `RESULTS-v3.md` top-to-bottom: **Table 1** → §1 (graph) → §3 (audit) → §5 (privacy).

## Talking points / honest scope (keep these — they're strengths)
- PSI direct ΔF1 ≈ 0 → value is in K-hop subgraph extension (reported honestly).
- C4 = tamper-evident **integrity**, not Byzantine detection (0/20 by design) → C4-v2 future work.
- Centralized is **not** a clean upper bound under extreme non-IID (single global threshold collapses
  the opposite-balance org) → motivates federation.
