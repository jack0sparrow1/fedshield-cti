# FedShield-CTI — 14-Day Implementation Plan (with status)

**Sprint:** June 14–27, 2026 · Buffer: June 28–30 · Paper: July 1–30 ·
**Target:** ICDCN 2027 (submission deadline Jul 30).

This is the in-repo transcription of the authoritative day-by-day schedule
(`downloads/Implementation_Plan_14Day.docx`), annotated with completion status as of the
finalization pass. Members: **M1** Cyber/Graph · **M2** AI/ML · **M3** Blockchain ·
**M4** BC+AI (federated server) · **M5** Blockchain (PSI/privacy).

Contributions: **C1** Heterogeneous CTI Graph · **C2** PSI Cross-Org Privacy ·
**C3** Federated R-GAT + FedProx · **C4** Verifiable Aggregation Layer · **xAI** GNNExplainer.

Legend: **[x]** done · **[~]** partial · **[ ]** open · *(out)* out of scope for this repo pass.

---

## Phase 0 — Setup & Alignment

**Day 1** — [x] repo/branches/deps (M4); [x] `graph/graph_schema.py` + taxonomy (M1);
[x] `model/model.py` skeleton (M2); [x] `audit/src/AuditChain.sol` skeleton (M3);
[x] `privacy/psi.py` skeleton (M5). *(Ganache in the plan was upgraded to Foundry/Anvil.)*

**Day 2** — [x] `interface_contracts.md` (ALL); [x] `graph/org_partition.py` + partition stats (M1);
[x] `federated/server/server.py` + logging (M4).

## Phase 1 — C1 Heterogeneous CTI Graph

**Day 3** — [x] `graph/graph_builder.py` (M1); [x] full `model/model.py` forward pass (M2);
[x] `AuditChain.sol` + `audit/backend/contract_wrapper.py` deployed (M3);
[x] server waiting for clients (M4); [x] `psi.py` unit test (M5).

**Day 4** — [x] `data/graphs/**/org_{a,b,c}.pt` (M1); [x] 1 training epoch (M2);
[x] `audit/backend/signed_log.py` (M3); [x] `federated/client/org_client.py` (M4);
[x] PSI graph-extension e2e (M5).

**Day 5** — [x] `eval/m1_cyber/baseline_eval.py` + `baseline_results.json` (M1);
[x] `model/local_train.py` (M2); [x] blockchain round-commit test (M3);
[x] 1 federated round e2e (M4); [x] `federated/client/flower_client.py` w/ PSI (M5).

## Phase 2 — C3 Federated R-GAT + FedProx

**Day 6** — [x] 20 federated rounds, F1 logged (M4); [x] convergence confirmed (M2);
[x] `federated_eval.py` + `federated_results.json`, uplift (M1);
[x] Byzantine/tamper test (M3); [x] PSI contribution metric (M5).

**Day 7** — [x] FedProx µ-sweep {0.001,0.01,0.1,1} (M4); [x] backbone ablation Table 2 (M2);
[x] per-attack-category F1 (M1); [x] signed-log vs blockchain latency (M3);
[x] FedAvg vs FedProx ablation (M5).

**Day 8 — Integration** — [x] `scripts/run_pipeline.py` e2e (ALL); [x] F1 stability `_d8` checks (M2);
**[x] `federated/communication_overhead.py`** — *added in finalization pass (was the open M4 item);
FedShield adds +0.0156% bytes/round over FedAvg.*

## Phase 3 — C2 + C4 Privacy / Verifiability

**Day 9** — [x] DLG privacy attack `privacy/dlg_attack.py` + `privacy_metrics.json` (M5);
[x] C4 decision doc `audit/results/C4_Evaluation_and_Final_Design_Decision.md` (M3);
[x] `redteam.py` Byzantine rate (M1); [x] `layer_ablation.py` Table 3 (M2);
**[x] `eval/m1_cyber/centralized_eval.py`** — *added in finalization pass (was the open M4
"centralized upper bound" item); completes the Local < FedAvg < FedProx < Centralized ladder.*

**Day 10** — [x] GNNExplainer 5 alerts (M2); [x] `structured_alerts.py` + `figure3_alerts.md` (M1);
[x] C4 demo-ready (M3); **[x] `eval/full_comparison.py` Table 1** — *added in finalization pass*;
[x] privacy metrics Table 3 (M5).

## Phase 4 — Evaluation + Results

**Day 11** — [x] all results reviewed; [x] Fig 1–4 (`eval/m2_aiml/generate_figures_d11.py`);
[x] Fig 5–6 (`eval/m1_cyber/generate_figures_d11.py`); [x] C4 comparison table (M3);
[x] `eval/m5_privacy/results/results_summary.json` (regenerated post-shuffle-fix in finalization).

## Phase 5 — Paper Outline + Submission

**Day 12** — [x] code cleaned + READMEs verified; [x] **README badges** + headline; [x] **demo
walkthrough** (`DEMO.md`, 5-min, commands verified); [ ] git tag `v1.0-internship-results` *(the
user commits/tags)*.

**Day 13** — [x] **paper section drafts** written from the shipped results (for the author to
refine): `paper/{problem_statement,methodology,related_work,evaluation}.md` (+ `paper/README.md`
with accuracy notes). All numbers cross-checked against the RESULTS JSONs.

**Day 14** — [x] **abstract** (`paper/abstract.md`), **contributions** (`paper/contributions.md`),
**IEEE LaTeX skeleton** (`paper/paper_draft.tex`), **10-slide deck** (`paper/SLIDES.md`). Prose is a
draft base; the author fills bodies, inserts figure PDFs, and adds `refs.bib`.

---

## Status summary

- **Days 1–11: complete**, dual-dataset (NF-ToN-IoT-v3 primary + NF-ToN-IoT-v2 comparison).
  Results live in [`RESULTS-v3.md`](RESULTS-v3.md) / [`RESULTS-v2.md`](RESULTS-v2.md)
  (index: [`RESULTS.md`](RESULTS.md)).
- **Day 8/9/10 M4 items** (communication overhead, centralized upper bound, unified Table 1)
  were completed in the finalization pass.
- **Day 12–14** completed as drafts: README badges, `DEMO.md`, and the full `paper/` package
  (abstract, problem statement, methodology, related work, evaluation, contributions, IEEE LaTeX
  skeleton, slides). All numbers cross-checked against the RESULTS JSONs; prose is a draft base for
  the author to refine (see `paper/README.md`).
- **Only the `v1.0-internship-results` git tag remains** — the repo owner commits/tags.
