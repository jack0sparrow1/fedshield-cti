# PSI fixes — making the uplift real and the pipeline integration-ready

## The problem we found

PSI showed **0 uplift** not because of a bug in `psi.py` (the Bloom-filter PSI is
correct), but for two compounding reasons:

1. **Spurious identity.** Node ids were positional (`ip:0`, `flow_session:0`). Every
   org numbers its nodes `0..N-1`, so PSI found a fake ~100% overlap. M1's
   `ip_index` sidecar fixes identity for `ip` nodes (real IP strings).
2. **PSI never reached training.** Both `measure_f1` arms and the live Flower client
   computed an "expanded node set" but trained on the org's own full graph anyway —
   so ΔF1 was structurally ~0, regardless of identity.

## What changed (M5 files only)

| File | Change |
|------|--------|
| `privacy/real_identity.py` (NEW) | Single source of truth for cross-org identity (real IPs via sidecar) + `apply_corroboration_flag()` (the privacy-faithful PSI signal). |
| `privacy/measure_f1_with_vs_without_psi.py` | Rewritten. `--mode corroboration` (default) flips a `corroborated_by_peer` {0,1} feature on shared `ip` nodes; `--mode payload` (bounded ablation) merges peer flows for shared IPs. Both arms = same model + masks; F1 on held-out `test_mask`. |
| `privacy/measure_intersections.py` | Now loads real `.pt` graphs and reports real IP overlap (496/520/460); `--simulate` kept for the toy demo. |
| `privacy/integrate_psi.py`, `verify_extension.py`, `test_psi.py` | Import style standardized to `from privacy.X import …` so everything runs as `python -m privacy.X` from the repo root. |
| `privacy/__init__.py` (NEW) | Makes `privacy` a proper package. |
| `federated/client/flower_client.py` | Uses real-IP PSI and **applies the corroboration flag to `self.data`** before `super().fit()`, so PSI actually influences federated training. Adds the flag column at init (all-zero) so every client's model has the same input dim. |
| `privacy/interface.md` | Updated node-ID convention. |

## The uplift mechanism (privacy note)

- **Corroboration (headline, used in the live client):** only PSI **set-membership**
  crosses orgs — the one bit PSI already reveals. No raw features/labels leave the
  org. The flag marks "this IP is also seen by a peer"; the GNN propagates it to the
  flows that IP generates.
- **Payload (offline upper bound only):** sends shared IPs' flows + labels across
  orgs. Bounded (`max_per_ip`, `total_budget`, degenerate IPs skipped) so it doesn't
  flood. Reports an upper bound; **not** used in the live federated path.

Caveat for the paper: this is one ToN-IoT testbed split into orgs, so a shared IP is
literally the same host. Corroboration is defensible (membership only); payload is an
upper bound that shares labels.

## How to run (from the unified repo root)

```bash
python graph/export_ip_index.py                                  # (M1) ensure sidecars exist
python -m privacy.measure_intersections                          # real intersection table
python -m privacy.measure_f1_with_vs_without_psi --max-flow-nodes 5000   # fast uplift check
python -m privacy.measure_f1_with_vs_without_psi                 # full-graph paper numbers
python -m privacy.measure_f1_with_vs_without_psi --mode payload  # upper-bound ablation
```

## Smoke results (capped, 8 epochs — NOT paper numbers)
- Intersections: A∩B 496, A∩C 520, B∩C 460, all-3 426 ✓ (matches sidecar)
- Corroboration uplift Δ ≈ +0.02 avg (org A +0.055, C +0.006, B noise)
- Payload uplift Δ ≈ +0.03 avg (bounded). Ordering payload ≥ corroboration ≥ 0 ✓
- `flower_client._refresh_psi_context`: 590 shared IPs flagged on org A ✓

Magnitude is empirical; run full-graph multi-epoch for the real table.

## Integration notes for whoever assembles the unified repo
- Keep ONE canonical copy of each shared package: `graph/` (M1), `model/` (M2),
  `federated/` (M4), `privacy/` (M5). The staging folders each carry duplicate
  `model/` / `federated/server/server.py` copies that are stale — drop them; M5 must
  import M2's real `model` and M4's real `federated`, not its own copies.
- M5's code targets these canonical APIs: `model.model.FedShieldRGAT`,
  `model.local_train.{train_one_round,evaluate_one_org,ensure_initialized}`,
  `federated.client.org_client.OrgClient`, `federated.server.server.build_strategy`.
- Cross-member items observed (not M5's to fix): M4's `org_client.fit()` passes
  `loss_fn=` to `train_one_round` — now supported again after M2's `local_train`
  restored that optional param.
