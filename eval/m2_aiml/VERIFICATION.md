# M2 Verification & Fixes (D8, 2026-06-22)

Audit of M2's D1–7 deliverables (`model/`, `eval/m2_aiml/`, `federated/server/`)
against the **current v3 graph pipeline**, plus the fixes applied. M1's files
(`graph/`, `eval/m1_cyber/`) were not modified.

## Verdict

The code was carefully engineered but **coded against the pre-D5 graph schema and
tested on a deleted NF-ToN-IoT-v2 graph**, with three real bugs. All are fixed and
smoke-verified on v3.

---

## Bugs found (evidence)

1. **Edge-wiring (critical).** `model/model.py` hardcoded `EDGE_TYPES` to the 3
   forward relations **+ the removed `maps_to`**, and **omitted the 3 `rev_*`
   edges** M1 added. `_make_conv_dict` only built convs for that list, so on the
   v3 graph the reverse edges were silently dropped → `flow_session` never
   received messages from its `service` (no `rev_uses`). M1's handoff: "most
   structural signal is in the flow↔service layer." This biased the ablation
   against R-GAT (whose attention is starved when flows have ~1 neighbor).
2. **`train_local_full.py` broken.** Called `model.reset_bn_stats()` — a method
   that doesn't exist in the current `model.py` (no BatchNorm) → `AttributeError`.
   Its `day5_*_model.pt` checkpoints are an old architecture
   (`input_proj.*.norm_layer.running_mean`, flow proj `(64,38)`=v2) and won't load.
3. **Stale data.** Defaults pointed at `data/graphs/NF-ToN-IoT-v2` (deleted; only
   v3 + v3-dirichlet exist). `backbone_ablation.json` showed SAGE 0.96 ≫ R-GAT
   0.80 — an artifact of bug #1 on the deleted v2 graph.

Secondary: M2 used auto-alpha focal (M1 uses per-org weighted CE); no train/val/
test mask usage (in-sample eval); `server_integration.py` had import-time side
effects and a metric-key contract (`org_a_f1`) that didn't match `server.py`
(`global_f1`); `server.py` `on_fit_config_fn` omitted `round`.

---

## Fixes applied

| File | Change |
|---|---|
| `model/model.py` | Build convs from the graph's **actual** edge types minus a leak-denylist (`LEAK_EDGE_RELATIONS={"maps_to"}`) → reverse edges now used, `maps_to` excluded automatically. `GATConv → GATv2Conv` (dynamic attention, matches M1). `EDGE_TYPES`→doc-only `MODEL_RELATIONS`; `__repr__`/docstring refreshed. |
| `model/local_train.py` | Default binary loss → **per-org class-weighted CE** (`_class_weight_vector` via `gs.class_weights`, mirroring `baseline_eval.class_weights_tensor`). `train_one_round` trains/scores on `train_mask` when present (no leakage); `num_examples` = train count (matches M1's "by train_n" weighting). `evaluate_one_org(model, data, mask=None)` defaults to `test_mask`. FocalLoss kept (not default). FedProx/warmup/grad-clip/grad-norm logging unchanged. |
| `eval/m2_aiml/backbone_ablation.py` | Default `--data-dir` → v3. Uses the graph's built-in `train/val/test_mask` (M1 per-class temporal), random split only as fallback. Weighted CE in `evaluate_on_mask`. Records `loss`/`split_source`/`data_dir` in output config. |
| `model/train_local_full.py` | Removed `reset_bn_stats()` + BatchNorm history; warmup is now a plain lazy-init forward. Loss → weighted CE. Default `--graph` → v3. **Auto full-batch fallback** when `pyg-lib`/`torch-sparse` (NeighborLoader's sampler) is missing — exact full-graph training like M1's `baseline_eval.py`. |
| `federated/server/server_integration.py` | No import-time side effects (factory `build_server_monitors()`, imports inside). Pseudo-code keys aligned to `server.py` (`global_f1`/`org_{a,b,c}_f1`). |
| `federated/server/server.py` *(M4's — needs M4 sign-off)* | `fit`/`evaluate` metric aggregation now **num_examples-weighted** with per-org keys; added `evaluate_metrics_aggregation_fn`; `on_fit_config_fn` sends `round` + `local_epochs`; `min_fit/evaluate_clients`=3 (fixed 3-org run). |
| `results/archive/pre-shuffle-fix/` | Quarantined the pre-`d68dfb7` (pre-shuffle-fix) results + the old e2e run (see its README). Never overwrite a regenerated new-split file from here. |

---

## Smoke verification (conda env `base`, v3 graphs)

- **Compile:** all six touched files `py_compile` clean.
- **Edge wiring:** on `org_a.pt`, the model builds all 6 edge types
  (`communicates_with`, `generates`, `uses` + 3 `rev_*`), **excludes `maps_to`**,
  uses `GATv2Conv`, logits `(275437, 2)`. Param count 30,626 → **87,874** (reverse
  edges now contribute).
- **Ablation** (`--epochs 8 --seeds 1`, smoke only): ran end-to-end, **0/9
  collapses**, `split_source = graph masks (M1 per-class temporal)`, loss =
  weighted CE, `org_a test_n = 55,091` (**exactly M1's baseline test split**).
  Macro-F1: **R-GAT 0.711 > GraphSAGE 0.681 > GCN 0.608** — the ranking **flipped
  vs the stale v2 result** (which had SAGE ≫ R-GAT), consistent with the
  reverse-edge fix restoring the flow↔service signal that attention needs.
- **train_local_full** (`--max-epochs 3`): full-batch fallback engaged, no
  `reset_bn_stats` error, loss 1.25→0.68, val AUC 0.66→0.75, no collapse.

> The 8-epoch/1-seed numbers above are a **smoke check, not Table 2.** They prove
> correctness, not the final result. Run the full ablation before reporting.

## Reproduce / regenerate the real results

```bash
# Full Table 2 (5 seeds x 3 orgs x 3 backbones x 120 epochs — hours on CPU):
conda run -n base python eval/m2_aiml/backbone_ablation.py --data-dir data/graphs/NF-ToN-IoT-v3

# Single-org local convergence (full-batch fallback on this env):
conda run -n base python model/train_local_full.py --graph data/graphs/NF-ToN-IoT-v3/org_a.pt --org A
```

## Open items (out of scope here)

- Final R-GAT vs SAGE verdict + GAT seed-stability — decide after the full v3 run.
- `server.py` edits are M4-owned — confirm with M4 before merge.
- NeighborLoader mini-batch path needs `pyg-lib`/`torch-sparse` installed; until
  then `train_local_full.py` uses the exact full-batch fallback.
- Flower end-to-end (real FedProx + SecAgg) is the M3/M4 integration phase.

---

## D8 follow-up — backbone ablation corrected (2026-06-23)

The full ablation surfaced a methodology bug: `train_one_round` trained a **fixed** number
of epochs and scored the **final-epoch** model (no early stopping), so the non-stationary
orgs (esp. Org A) overfit at 120 epochs and R-GAT looked worst. Fix: added opt-in
**best-epoch-on-validation early stopping** to `train_one_round` (`val_mask`/`patience`;
default-off so the federated path is unchanged), wired into `backbone_ablation.py` via
`--patience`. The script now prints the **fair mean ± std table as PRIMARY** and demotes
best-of-N to "reference only" (best-of-N amplifies Org A's val⊥test seed lottery and is
misleading).

- **v3 (primary), fair mean test F1 [pre-shuffle-fix, 2026-06-23 — SUPERSEDED]:**
  R-GAT 0.784 > GCN 0.770 > SAGE 0.720. This ranking was an artifact of the old
  *contiguous* val/test split (Org A's val⊥test seed lottery inflated R-GAT). See the
  2026-06-25 correction below — the current numbers are GCN > R-GAT > SAGE.
- **v2 (rebuilt, 38-feat, drift-free; unaffected by the fix):** SAGE **0.988** > GCN 0.961 > R-GAT 0.956.
- **Verdict:** no universal best backbone — it's dataset-dependent. **R-GAT** is kept as the
  **production** model (attention edge-masks are the xAI mechanism), reported as mean±std,
  not best-of-N. (Post-shuffle-fix, GCN leads the v3 fair mean — see below.)
- Org A's v3 difficulty is **intrinsic to the v3 dataset** (proven: same code/attack
  families solve Org A on v2) — a temporal-drift property, and the motivation for federation.

---

## 2026-06-25 update — val/test shuffle-split fix (commit `d68dfb7`) re-ranked v3

The v3 temporal split now **shuffles the held-out future window i.i.d. before the val/test
cut** (was: contiguous time slices). Train is unchanged, so models are identical, but the
test set is now an honest sample of the future window — this removed the Org-A val⊥test seed
lottery that had inflated R-GAT's apparent lead. Re-running the full ablation on the rebuilt
v3 graphs (`results/backbone_ablation.json`: 5 seeds × 3 orgs × 3 backbones, 120 epochs,
best-val early stopping):

- **v3 (primary), fair mean test F1:** GCN **0.884 ± 0.025** > R-GAT 0.829 ± 0.046 > SAGE 0.813 ± 0.030.
  GCN now leads **and** is the lowest-variance backbone; R-GAT's spread is driven by the hard
  Org A (best epoch as early as 13, test-F1 ≈ 0.74).
- **v2 (robustness, unaffected):** SAGE **0.988 ± 0.000** > GCN 0.961 ± 0.003 > R-GAT 0.956 ± 0.004.
- **Verdict (updated):** no universal best backbone — GCN leads the corrected v3 split, SAGE
  leads v2. **R-GAT is retained as the production model** because the attention edge-masks are
  the explainability (xAI) mechanism; results are reported transparently as mean±std with this
  caveat. (`results/backbone_ablation_150-epochs.json` confirms 120≈150 epochs — every run
  early-stops before 120.)
