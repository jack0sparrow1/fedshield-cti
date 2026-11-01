# FedShield-CTI — Reproducibility Guide

**Scope:** this guide describes how to reproduce the frozen
`paper-finalization-v1` campaign from the code and artifacts in this repository.
It documents existing commands; it does not introduce new training procedures,
datasets, models, or hyperparameters.

The authoritative protocol is [`paper/PROTOCOL.md`](paper/PROTOCOL.md). Where this
guide and the protocol differ, the protocol wins for research decisions and the
frozen JSON artifacts win for recorded values.

> **Do not rerun the full campaign casually.** It overwrites
> `results/paper/local_only_5seed.json` and `results/paper/fedavg_5seed.json`.
> Back up the frozen files first if you intend to compare against them.

---

## 1. What reproduction requires

| Requirement | Detail |
|---|---|
| Original dataset | `NF-ToN-IoT-v3.csv` (27,520,260 rows, 55 columns, 5,302,886,266 bytes) |
| Dataset SHA-256 | `53EC8F468A43EDE9B1536FABC0390AF2FA33AB4312B23CE4D864F186A4651F78` |
| Partition CSVs | `data/partitions/NF-ToN-IoT-v3/org_{a,b,c}.csv` |
| Nine split graphs | `data/graphs/NF-ToN-IoT-v3/org_{a,b,c}_{train,val,test}.pt` |
| Python | 3.13.5 |
| PyTorch | 2.14.0+cu130 |
| PyTorch Geometric | 2.8.0 |
| CUDA | 13.0 (driver 592.82 in the validated run) |
| GPU | NVIDIA GeForce RTX 3050 A Laptop GPU, 4,293,234,856 bytes (~4 GiB) |
| RAM/disk | Enough disk for the ~5.3 GB raw CSV, ~164 MB partition CSVs, and ~228 MB graphs |

The raw dataset is **not tracked by git**. The frozen campaign recorded its external
path and hash in `results/paper/preflight.json`; the raw CSV is not read during
training once the graphs exist. The repository does not include an automated dataset
downloader: obtain `NF-ToN-IoT-v3.csv` from the dataset source used for this project
and verify the SHA-256 before rebuilding partitions or graphs.

---

## 2. Environment setup

The frozen campaign used the existing Conda `base` environment on Windows. Activate
it and verify the versions before doing anything else:

```bash
conda activate base
python -V
python -c "import sys, torch, torch_geometric; print(sys.version); print('torch', torch.__version__); print('cuda build', torch.version.cuda); print('cuda available', torch.cuda.is_available()); print('pyg', torch_geometric.__version__)"
```

Expected output includes:

```text
Python 3.13.5
torch 2.14.0+cu130
cuda build 13.0
cuda available True
pyg 2.8.0
```

If CUDA is unavailable, the frozen full campaign **must not** be run on CPU and
written over the CUDA result files. `eval/paper/run_campaign.py --device cuda`
fails loudly rather than falling back to CPU.

`requirements.txt` is a loose, CPU-oriented reference from an earlier stage. It is
**not** a lockfile and does not pin the validated versions. The authoritative
environment record is:

- `results/paper/campaign_manifest.json` → `environment`;
- `results/paper/comparison.json` → `environment`.

The analysis step additionally uses `scipy`; the tests use `pytest`.

---

## 3. Dataset placement

Place the raw dataset at the repository-relative path:

```text
data/NF-ToN-IoT-v3/NF-ToN-IoT-v3.csv
```

Alternatively, point the code at another data root with either:

```bash
# Windows
set FEDSHIELD_DATA_DIR=C:\path\to\data

# Linux / macOS
export FEDSHIELD_DATA_DIR=/path/to/data
```

or the per-command `--data-dir` option. The code expects this layout under the data
root:

```text
<data-root>/
├── NF-ToN-IoT-v3/
│   └── NF-ToN-IoT-v3.csv
├── partitions/
│   └── NF-ToN-IoT-v3/
│       ├── org_a.csv
│       ├── org_b.csv
│       └── org_c.csv
└── graphs/
    └── NF-ToN-IoT-v3/
        ├── org_a_train.pt
        ├── org_a_val.pt
        ├── org_a_test.pt
        ├── org_b_train.pt
        ├── org_b_val.pt
        ├── org_b_test.pt
        ├── org_c_train.pt
        ├── org_c_val.pt
        ├── org_c_test.pt
        └── graph_stats.json
```

`data/` is gitignored. The repository records expected hashes and verification
status, but a fresh clone cannot train until the dataset, partitions, and graphs are
placed or regenerated. If `data/` does not exist in a fresh clone, create it before
running the steps that write into it.

---

## 4. Expected repository structure

```text
fedshield-cti/
├── graph/
│   ├── graph_schema.py
│   ├── org_partition.py
│   ├── graph_builder.py
│   ├── verify_splits.py
│   ├── partition_stats-NF-ToN-IoT-v3-paper.json
│   └── NF-ToN-IoT-v3_graph_handoff.md
├── eval/
│   ├── m1_cyber/
│   │   ├── baseline_eval.py
│   │   ├── paper_common.py
│   │   ├── baseline_seeds.py
│   │   └── federated_seeds.py
│   └── paper/
│       ├── run_campaign.py
│       ├── analyze.py
│       ├── verify_graphs.py
│       └── verify_paper_numbers.py
├── paper/
│   ├── PROTOCOL.md
│   ├── paper_draft.tex
│   └── tables/table1_detection.tex
├── results/paper/
│   ├── README.md
│   ├── preflight.json
│   ├── split_audit.json
│   ├── gate1_report.json
│   ├── local_only_5seed.json
│   ├── fedavg_5seed.json
│   ├── campaign_manifest.json
│   ├── graph_provenance.json
│   └── comparison.json
├── tests/
├── data/                     # gitignored
├── README.md
├── PROJECT_COMPLETION.md
└── REPRODUCIBILITY.md
```

---

## 5. Step-by-step reproduction

### Step 1 — Check out the frozen state

```bash
git fetch --tags
git checkout paper-finalization-v1
git rev-parse HEAD
```

Expected commit:

```text
39724020876fe92732d0395f39dbe6efadee0b65
```

Do not reset, rebase, force-push, or delete branches. The tag is the frozen
reference.

### Step 2 — Recreate the organization partitions and split

There are two supported paths, depending on what you have.

**Path A — existing partition CSVs (closest to the frozen campaign).** If you have
the original partition CSVs (the pre-split source partition directory), recompute
only the `split` column without resampling:

```bash
python graph/org_partition.py \
  --dataset NF-ToN-IoT-v3 \
  --partition attack_family \
  --splits-only \
  --input-dir <source-partition-dir> \
  --output-dir data/partitions/NF-ToN-IoT-v3 \
  --stats-path data/partition_stats-NF-ToN-IoT-v3-repro.json
```

This follows the command recorded in `paper/PROTOCOL.md` §12, with an explicit
non-frozen stats path. It does not resample and does not recompute attack-family or
benign assignment.

**Path B — rebuild from the raw CSV.** If you only have the raw dataset, rebuild the
sample, partition, and split:

```bash
python graph/org_partition.py \
  --dataset NF-ToN-IoT-v3 \
  --partition attack_family \
  --data-dir data \
  --output-dir data/partitions/NF-ToN-IoT-v3 \
  --stats-path data/partition_stats-NF-ToN-IoT-v3-repro.json \
  --seed 42 \
  --frac 0.03 \
  --min-class-rows 500
```

Expected totals:

| Item | Value |
|---|---:|
| Total rows | 826,309 |
| Train | 578,411 |
| Validation | 82,626 |
| Test | 165,272 |
| Org A | 275,437 |
| Org B | 275,436 |
| Org C | 275,436 |

The partition is synthetic: attack rows are assigned by attack family, and benign
rows are allocated to balance total organization sizes. The frozen partition must
not be changed to make results look better.

### Step 3 — Verify the split

```bash
python graph/verify_splits.py \
  --dataset NF-ToN-IoT-v3 \
  --partition-dir data/partitions/NF-ToN-IoT-v3 \
  --json-out data/split_audit-repro.json
```

Expected:

- `total_rows = 826309`;
- every organization has train/validation/test counts matching the table above;
- every organization/split has both benign and attack flows;
- per-class order checks pass;
- the audit reports `ok: true`.

Compare against the frozen `results/paper/split_audit.json`. Do not write the
reproduction audit over the frozen file.

### Step 4 — Build the nine split-isolated graphs

```bash
python graph/graph_builder.py \
  --dataset NF-ToN-IoT-v3 \
  --data-dir data \
  --format pyg \
  --save \
  --split-mode isolated \
  --output-dir data/graphs/NF-ToN-IoT-v3
```

This produces:

```text
data/graphs/NF-ToN-IoT-v3/org_a_train.pt
data/graphs/NF-ToN-IoT-v3/org_a_val.pt
data/graphs/NF-ToN-IoT-v3/org_a_test.pt
...
data/graphs/NF-ToN-IoT-v3/graph_stats.json
```

The builder fits all preprocessing on the train split only. Every graph contains
the full node/edge schema, with `mitre_technique` retained feature-only and dropped
before message passing. The `maps_to` edge is excluded.

### Step 5 — Run the frozen-protocol tests

```bash
python -m pytest tests/test_temporal_split.py tests/test_split_graph_leakage.py \
    tests/test_matched_initialization.py tests/test_metric_definitions.py -q
```

Expected: **23 passed**.

```bash
python -m pytest tests/test_model_smoke.py -q
```

Expected: **7 passed**.

Do not run bare `pytest tests`: the legacy `tests/test_model.py` fails to import
`FORWARD_EDGE_TYPES`/`ALL_EDGE_TYPES` from the legacy `model` package. That file is
historical and outside the frozen protocol.

### Step 6 — Verify graph fingerprints

```bash
python eval/paper/verify_graphs.py
```

Expected output:

```text
A/train: rows=192804 match=True ...
...
C/test: rows=55090 match=True ...
all_graph_hashes_match=True
```

The script rewrites `results/paper/graph_provenance.json` deterministically. When
the graphs match the frozen `graph_stats.json`, `git diff` for that file is empty.

### Step 7 — Optional wiring smoke test

This is **not** a paper result and must not be reported as one. It uses tiny budgets
and checks device placement, matched initialization, and update-count parity:

```bash
python eval/paper/run_campaign.py \
  --mode smoke \
  --seed 42 \
  --device cuda \
  --smoke-dir data/smoke-repro
```

The frozen smoke artifacts are in `results/paper/gpu_smoke/` (CUDA wiring/memory
checks) and `results/paper/smoke/` / `results/paper/cpu_preliminary/smoke/` (CPU
Gate 1 checks). All are marked `not_paper_results`.

### Step 8 — Full campaign (only if reproducing from scratch)

**Back up the frozen results first.** The orchestrator writes directly to:

```text
results/paper/local_only_5seed.json
results/paper/fedavg_5seed.json
results/paper/campaign_manifest.json
```

Run:

```bash
python eval/paper/run_campaign.py \
  --mode full \
  --dataset NF-ToN-IoT-v3 \
  --partition attack_family \
  --data-dir data \
  --device cuda
```

The seed list is fixed to `42 43 44 45 46`. The orchestrator:

1. starts a new campaign attempt in the manifest;
2. runs `eval/m1_cyber/baseline_seeds.py` with `--epochs 90`;
3. runs `eval/m1_cyber/federated_seeds.py` with `--rounds 30 --local-epochs 3`;
4. verifies the output device matches the requested device;
5. marks the attempt complete.

Expected runtime on the validated GPU: about 12 minutes per arm, ~24.4 minutes
combined. Runtime and memory are machine-dependent.

### Step 9 — Statistical analysis

```bash
python eval/paper/analyze.py
```

This reads only the frozen campaign artifacts and writes:

```text
results/paper/comparison.json
paper/tables/table1_detection.tex
```

It performs the paired t-test, 95% paired t-CI, exact Wilcoxon signed-rank check,
per-organization comparisons, and secondary-metric comparisons. All sample standard
deviations use `ddof=1`.

> `analyze.py` has no argparse interface. Passing `--help` will execute the analysis
> rather than print help.

### Step 10 — Verify manuscript/table numbers

```bash
python eval/paper/verify_paper_numbers.py
```

Expected:

```text
Checks: 134, failures: 0
PASS: manuscript and table are consistent with the JSON artifacts.
```

The only manually reviewed token is `-256` from the whitespace-split string
“SHA-256”; it is benign.

### Step 11 — Optional integrity checks

Check that the analysis verification block passed:

```bash
python -c "import json; c=json.load(open('results/paper/comparison.json')); print(c['verification']['all_checks_passed'])"
```

Expected: `True`.

Check the campaign manifest:

```bash
python -c "import json; m=json.load(open('results/paper/campaign_manifest.json')); a=m['attempts'][0]; print(m['mode'], m['protocol_version'], m['device']['type'], len(m['attempts']), a['status'], a['arm_status'])"
```

Expected:

```text
full paper-finalization-v1 cuda 1 complete {'local_only': 'complete', 'fedavg': 'complete'}
```

Recompute the three result-file hashes recorded in `comparison.json`:

```bash
python -c "import hashlib,json,pathlib; c=json.load(open('results/paper/comparison.json')); g=c['generated_from']; [print(n, hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==g[n+'_sha256']) for n,p in [('local_only','results/paper/local_only_5seed.json'),('fedavg','results/paper/fedavg_5seed.json'),('manifest','results/paper/campaign_manifest.json')]]"
```

Expected: three `True` values.

---

## 6. Result artifact locations

| Artifact | Location | Meaning |
|---|---|---|
| Frozen protocol | `paper/PROTOCOL.md` | Authoritative research protocol |
| Preflight | `results/paper/preflight.json` | Dataset/partition/split/coverage audit |
| Split audit | `results/paper/split_audit.json` | Final split chronology and coverage |
| Gate 1 report | `results/paper/gate1_report.json` | Gate 1 acceptance record |
| Local-only results | `results/paper/local_only_5seed.json` | Five frozen runs |
| FedAvg results | `results/paper/fedavg_5seed.json` | Five frozen runs |
| Campaign manifest | `results/paper/campaign_manifest.json` | Commands, environment, attempt status |
| Graph provenance | `results/paper/graph_provenance.json` | Nine fingerprints and file hashes |
| Paired analysis | `results/paper/comparison.json` | Full-precision statistics and checks |
| Generated table | `paper/tables/table1_detection.tex` | Detection table |
| GPU smoke | `results/paper/gpu_smoke/` | CUDA wiring/memory smoke only |
| CPU Gate 1 smoke | `results/paper/smoke/` | CPU wiring smoke only |
| CPU preliminary copy | `results/paper/cpu_preliminary/` | Preserved CPU artifacts, not final |
| Superseded archive | `results/archive/pre-shuffle-fix/` | Old-split artifacts, never final |

See `results/paper/README.md` for the full inventory and status labels.

---

## 7. Reproduction boundaries

Reproducing the campaign does **not** reproduce or validate:

- the research manuscript, Related Work, bibliography, or venue selection;
- FedProx, PSI, SecAgg+, differential privacy, Byzantine defenses, on-chain audit,
  or explainability;
- Dirichlet partitions, additional datasets, or architecture ablations;
- additional seeds or hyperparameter tuning;
- deployment, streaming, or strict inductive inference.

The frozen campaign is intentionally limited to local-only versus FedAvg on the
three-organization NF-ToN-IoT-v3 sample.

---

## 8. Common failure modes

| Symptom | Cause | Action |
|---|---|---|
| `FileNotFoundError: ... org_a.csv` | Partitions missing | Run Step 2 |
| `FileNotFoundError: ... org_a_train.pt` | Graphs missing | Run Step 4 |
| `CUDA requested but unavailable` | No usable CUDA device | Use a CUDA environment; do not overwrite CUDA results from CPU |
| `CUDA out of memory` | GPU below the validated ~4 GiB envelope | Free memory or use the validated class of GPU; do not change the protocol silently |
| `ImportError: FORWARD_EDGE_TYPES` | Bare `pytest tests` collects legacy `tests/test_model.py` | Run the frozen test files explicitly (Step 5) |
| `graph_provenance.json` differs after verification | Graphs rebuilt differently or corrupted | Recheck Step 4 and the build logs; do not edit hashes |
| `comparison.json` changes after analysis | Result JSONs changed | Restore the frozen result files; analysis is deterministic |
| Full campaign refuses to overwrite results | Output file belongs to a different device | Archive/remove the old file or use the matching device |

---

## 9. Reproducibility checklist

- [ ] Frozen tag checked out; `HEAD = 3972402`.
- [ ] Conda `base` environment active; Python 3.13.5; torch 2.14.0+cu130; PyG 2.8.0.
- [ ] Raw dataset present at `data/NF-ToN-IoT-v3/NF-ToN-IoT-v3.csv` or configured
      data root.
- [ ] Partition CSVs present with 826,309 total rows.
- [ ] Split audit reports `ok: true`.
- [ ] Nine `.pt` graphs present; train-only preprocessing.
- [ ] 23 protocol tests pass.
- [ ] 7 model/harness smoke tests pass.
- [ ] Nine graph fingerprints match.
- [ ] Full campaign completes both arms for seeds 42–46 (only if retraining).
- [ ] `analyze.py` writes `comparison.json` and the table.
- [ ] `verify_paper_numbers.py` reports 0 failures.
- [ ] Frozen result JSONs not overwritten (unless intentionally reproducing).
