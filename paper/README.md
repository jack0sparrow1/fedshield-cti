# paper/ — ICDCN 2027 draft package

Section drafts for the FedShield-CTI paper, written **from the shipped implementation and the
measured results** (`RESULTS-v3.md` / `RESULTS-v2.md` and the JSONs under `eval/`, `results/`).
These are **starting drafts for the author to refine** — the argument structure, the correct
numbers, and the honest framing are in place; polish the prose, tighten to the venue length, and
verify every external citation.

## Contents

| File | Section | Owner (plan) |
|---|---|---|
| [`abstract.md`](abstract.md) | Abstract (~230 words) | M1 |
| [`problem_statement.md`](problem_statement.md) | Problem statement (3 ¶) | M1 |
| [`related_work.md`](related_work.md) | Related work + 8-paper gap table | M3 + M5 |
| [`methodology.md`](methodology.md) | System design C1–C4 + xAI | M2 |
| [`evaluation.md`](evaluation.md) | Setup + all tables/figures | M4 |
| [`contributions.md`](contributions.md) | 4 contribution statements | M3 + M5 |
| [`paper_draft.tex`](paper_draft.tex) | IEEE double-column skeleton (assembles the above) | M2 + M4 |
| [`SLIDES.md`](SLIDES.md) | 10-slide defense/demo deck | all |

## Accuracy notes — READ BEFORE EDITING

1. **Write from the shipped system, not the Day-1 plan.** The original `WorkingPlan` doc describes an
   aspirational design (5 node types IP/domain/hash/CVE/user, focal loss, Ganache). The **built and
   measured** system is: 4 node types (`ip`/`flow_session`/`service`/`mitre_technique`),
   `flow_session` detection target, 3 relations + reverses (`maps_to` excluded), **class-weighted CE
   (focal tested & rejected)**, **Foundry/Anvil** on-chain audit, and **NF-ToN-IoT-v3 primary /
   v2 comparison**. `methodology.md` flags each divergence.
2. **Numbers.** All quantitative claims trace to `RESULTS-v3.md`/`RESULTS-v2.md`. If you change a
   result, re-run the generator and update both the RESULTS doc and the paper draft.
3. **Related work needs bibliographic verification.** `related_work.md` captures the gap *argument*
   from the team's gap analysis; **verify each paper's venue, year, and any quantitative claim
   against the primary source** (and confirm FedGAT-ID from its source — it had no detailed gap row).
4. **Honest negatives are load-bearing, keep them:** PSI direct ΔF1 ≈ 0 (value is in subgraph
   extension), C4 Byzantine-detection 0/20 *by design* (integrity ≠ anomaly detection), focal-loss
   rejected, centralized is *not* a clean upper bound under extreme non-IID (single global threshold
   collapses the opposite-balance org). These sharpen the contribution scope — do not sand them off.
5. **Single-seed caveat.** Headline detection/federation numbers are seed-42 single-run; the backbone
   and layer ablations are 5-seed mean ± std. Adding error bars to the headline tables is the main
   open rigor item (see `RESULTS.md`).

## Not yet done (author's phase)

- Fill LaTeX prose from the `.md` sections (`paper_draft.tex` is a skeleton with the tables/refs).
- Insert figure PDFs (currently PNGs under `eval/m2_aiml/` and `eval/m1_cyber/`).
- Bibliography (`refs.bib`) + IEEE citation formatting.
- The `v1.0-internship-results` git tag (repo owner commits/tags).
