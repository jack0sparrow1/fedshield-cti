# `results/paper/` — Artifact Inventory

This directory contains the frozen evidence for the `paper-finalization-v1`
campaign and several clearly separated non-final artifacts. The authoritative
protocol is [`../../paper/PROTOCOL.md`](../../paper/PROTOCOL.md).

**Do not overwrite the final JSON files.** They are the source for
`comparison.json` and `paper/tables/table1_detection.tex`.

---

## 1. Final evidence (authoritative)

These JSON files are tracked and describe the completed five-seed CUDA campaign. The
two run logs are local, untracked console captures; they are not inputs to any
analysis.

| File | Status | Description |
|---|---|---|
| `preflight.json` | Final supporting evidence | Dataset/partition/split/coverage preflight, raw CSV path and hash, selected scope |
| `split_audit.json` | Final supporting evidence | Class-conditional sequential split audit; per-organization/per-class chronology and coverage |
| `gate1_report.json` | Final supporting evidence | Gate 1 acceptance report |
| `local_only_5seed.json` | **Final result** | Five local-only seeds (42–46) |
| `fedavg_5seed.json` | **Final result** | Five FedAvg seeds (42–46) |
| `campaign_manifest.json` | **Final provenance** | One complete CUDA attempt; commands, environment, outputs, arm status |
| `graph_provenance.json` | **Final provenance** | Nine graph fingerprints and file SHA-256 values |
| `comparison.json` | **Final analysis** | Paired statistics, per-organization metrics, provenance checks |
| `gpu_full_campaign.log` | Local run log (untracked) | Campaign stdout; not an input to analysis |
| `gpu_full_campaign.err` | Local run log (untracked) | Warnings only (PyTorch `torch.jit.script` deprecation) |

### Result-file hashes

Recorded in `comparison.json` under `generated_from`:

| File | SHA-256 |
|---|---|
| `local_only_5seed.json` | `e8a0d9d9ebdb197809c684be4da1242518c774c7a5bbe014293daf15fa85ee7b` |
| `fedavg_5seed.json` | `78ecd0ece072998e790b669f9def63c69877a1fedc6c253800e22e2e3b8277ab` |
| `campaign_manifest.json` | `a471411fa17d72539bb5c5beb8410640402b474e0c9af83dae43d48d291a2024` |

### Final protocol in brief

- Dataset: NF-ToN-IoT-v3, 3% stratified sample, 826,309 rows.
- Partition: synthetic attack-family partition, organizations A/B/C.
- Split: class-conditional sequential temporal, 70/10/20.
- Graphs: nine split-isolated PyG HeteroData files, train-only preprocessing.
- Model: 2-layer heterogeneous GATv2, 256,130 parameters.
- Arms: local-only (90 epochs, one persistent Adam per organization) and FedAvg
  (30 rounds × 3 local epochs, fresh Adam per client per round).
- Seeds: 42, 43, 44, 45, 46.
- Device: CUDA (NVIDIA RTX 3050 A Laptop GPU, 4,093.5 MiB).

---

## 2. Smoke and preliminary artifacts (not paper results)

These files are tracked for auditability but must **not** be reported as final
paper results.

| Path | Device | Status |
|---|---|---|
| `smoke/` | CPU (Gate 1) | One-seed wiring smoke; marked `not_paper_results` |
| `cpu_preliminary/` | CPU | Preserved copies of CPU Gate 1 preflight/split/smoke artifacts |
| `gpu_smoke/` | CUDA | Wiring, device-placement, and full-budget memory checks; marked `not_paper_results` |

The GPU smoke summary records `not_paper_results: true`, confirms both arms use the
same number of local updates, and checks that models and graph tensors are on the
requested device. The CPU smoke artifacts are kept separate and do not feed the
final results.

---

## 3. Historical / superseded artifacts

Do not use these as final evidence:

| Path | Why |
|---|---|
| `../archive/pre-shuffle-fix/` | Generated before the old-split fix; explicitly superseded |
| `../d8_retrain/`, `../d8_retrain_v2/` | Earlier retraining checks, not the frozen campaign |
| `../../RESULTS-v3.md`, `../../RESULTS-v2.md`, `../../RESULTS.md` | Earlier pipelines and claims |
| `../../DEMO.md`, `../../IMPLEMENTATION_PLAN.md` | Earlier demonstration/planning documents |
| `../../paper/README.md` | Lists superseded section drafts; the manuscript is separate scope |

The legacy FedProx/PSI/audit/xAI code and results are not part of
`paper-finalization-v1`.

---

## 4. How the final artifacts were produced

The existing commands are:

```bash
# Five-seed local-only and FedAvg campaign (CUDA)
python eval/paper/run_campaign.py --mode full --device cuda

# Paired analysis and generated table
python eval/paper/analyze.py

# Graph fingerprint verification
python eval/paper/verify_graphs.py

# Manuscript/table number verification
python eval/paper/verify_paper_numbers.py
```

`analyze.py` reads only `local_only_5seed.json`, `fedavg_5seed.json`,
`campaign_manifest.json`, and `graph_provenance.json`. It does not train or modify
the experiment.

Full reproduction instructions, including dataset placement and graph rebuilding,
are in [`../../REPRODUCIBILITY.md`](../../REPRODUCIBILITY.md).
