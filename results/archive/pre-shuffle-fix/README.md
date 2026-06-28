# Archive — pre-shuffle-fix artifacts (old v3 val/test split)

These files were generated **before commit `d68dfb7` (2026-06-25 21:49)**, which changed
the v3 temporal split so the held-out future window is **shuffled i.i.d. before the
val/test cut** (the old behaviour used contiguous val-then-test time slices). Train is
unchanged, so models are identical, but **every v3 test metric here reflects the old test
set** and is superseded by the regenerated results in `results/` and `eval/`.

v2 is unaffected by the fix (it always used a stratified-random split).

| File | What it is | Superseded by |
|---|---|---|
| `backbone_ablation_150-epochs_old.json` | v3 backbone ablation, 150 ep, **old split** (R-GAT 0.784 > GCN 0.770 > SAGE 0.720) | `results/backbone_ablation.json` (GCN 0.884 > R-GAT 0.829 > SAGE 0.813) |
| `backbone_ablation_earlystop.json` | v3 backbone ablation, 120 ep, old split | `results/backbone_ablation.json` |
| `e2e_run_20260623_1543/` | Full pipeline snapshot (graph→PSI→FedProx→**on-chain audit**→eval), old split. Global F1 0.214→0.745; per-org A/B/C 0.453/0.873/0.911; PSI ΔF1 −0.005; 20/20 on-chain tx verified. | fresh `results/e2e_run_<new>/` (signed-log audit) |
| `integration_smoke_report.json` | Root copy of the e2e integration smoke report, old split | fresh e2e run |
| `pipeline_logs/` | PSI payload + training logs from the old-split pipeline | fresh e2e run |

> The on-chain audit evidence in `e2e_run_20260623_1543/` (Anvil chain_id 31337, contract
> `0x5FbDB2…0aa3`, mean verify latency 141 ms) is retained here as the historical record of
> the live blockchain run; the post-fix re-run uses the signed-log backend (Anvil not
> available in the current environment).
