# paper/ — ICDCN 2027 draft package

## FINAL STATUS (authoritative)

The final manuscript is [`paper_draft.tex`](paper_draft.tex). It is
self-contained and uses:

- [`tables/table1_detection.tex`](tables/table1_detection.tex) — generated
  directly from the JSON artifacts by `eval/paper/analyze.py`.
- `results/paper/comparison.json` — full-precision paired statistics,
  per-seed values, per-organization metrics, and provenance checks.
- `results/paper/campaign_manifest.json` and
  `results/paper/graph_provenance.json` — device/environment provenance and
  graph-hash verification.

The final experiment is protocol `paper-finalization-v1`: five matched GPU seeds
(42–46), local-only vs FedAvg, three organizations, nine split-isolated graphs.
The frozen campaign does **not** evaluate FedProx, secure aggregation, PSI,
differential privacy, or on-chain audit, and adds no extra seeds, models,
datasets, or hyperparameter tuning. Those excluded layers are separate
implemented system components with their own artifacts, not removed work: PSI
and the privacy/gradient-inversion study are in `privacy/` and `eval/m5_privacy/`,
FedProx and SecAgg+ in `federated/` and `eval/m4_server/`, and the on-chain audit in
`audit/` and `eval/m3_audit/`. The manuscript credits them as broader-system work
and claims no privacy, security, or verifiability result from the detection
experiment.

All paper numbers use sample standard deviations (ddof=1). The `aggregate.std`
fields embedded in the frozen result JSONs are population SDs (ddof=0) and are
not used for paper reporting.

Build:

```text
cd paper
pdflatex paper_draft.tex
pdflatex paper_draft.tex   # resolve the table reference
```

## Superseded section drafts

The files below are historical drafts from earlier phases. They describe
different experiments and claims (single-seed or CPU results,
FedProx/SecAgg/PSI/on-chain features, and different numbers) and are **not**
part of the final manuscript. Do not copy numbers or claims from them. The
underlying system components are not withdrawn; they remain implemented and
are evaluated separately, outside the frozen detection protocol.

| File | Status |
|---|---|
| [`abstract.md`](abstract.md) | Superseded — historical abstract |
| [`problem_statement.md`](problem_statement.md) | Superseded — historical framing |
| [`related_work.md`](related_work.md) | Superseded — historical gap analysis; citations unverified |
| [`methodology.md`](methodology.md) | Superseded — describes features excluded from the final protocol |
| [`evaluation.md`](evaluation.md) | Superseded — earlier single-seed/feature results |
| [`contributions.md`](contributions.md) | Superseded — includes out-of-scope claims |
| [`SLIDES.md`](SLIDES.md) | Superseded — earlier defense/demo deck |

[`PROTOCOL.md`](PROTOCOL.md) remains the authoritative frozen protocol.

## Verification

```text
conda run --no-capture-output -n base python eval/paper/analyze.py
conda run --no-capture-output -n base python eval/paper/verify_graphs.py
conda run --no-capture-output -n base python eval/paper/verify_paper_numbers.py
```

The last command checks every table cell and the manuscript's numerical claims
against `results/paper/comparison.json` and the graph provenance.
