# Web integration — `/experiments` + `/irl` design

## Context

FedShield-CTI's results currently live as `RESULTS-v3.md` / `RESULTS-v2.md` (18 matched
sections), raw JSON under `eval/*/` and `results/*.json`, and a handful of pre-rendered PNGs
(`fig1_f1_per_round.png` … `fig6_byzantine_timeline.png`, plus audit/federated chart PNGs). There
is no `web/` or frontend directory yet. The goal of this spec is a companion website, generated
via Figma Make (a design-to-code AI tool), with two parts:

- **`/experiments`** — every experimental result, presented visually (charts/plots, not raw JSON),
  covering the full breadth already documented in `RESULTS-v3.md`/`RESULTS-v2.md`.
- **`/irl`** — a placeholder for the not-yet-built cross-org real-world deployment story.

The concrete deliverable of this spec is a **prompt for Figma Make** (produced alongside this
doc, not as a later implementation step) — Figma Make does the actual code generation, so there
is no in-repo implementation plan yet. Wiring the exported frontend to real data is explicitly
out of scope here and will get its own brainstorm/plan once the export exists (see "Out of
scope").

## Decisions

- **Data realism:** the prompt describes placeholder/shaped sample data only, not the real
  numbers from `RESULTS-*.md`. Real data gets wired in after export, in a follow-up task.
- **Dataset scope:** `/experiments` supports a global v3/v2 toggle (v3 = primary, v2 =
  paper-comparison), so dataset-dependent flips (e.g. backbone ranking, µ-optimal) are visible
  in place rather than needing a separate page.
- **Tone/audience:** academic-paper-companion register — dense, figure-and-caption driven,
  restrained visual style, built for a committee/reviewer audience (ICDCN 2027 target), not a
  product-marketing page.
- **Placement:** the exported frontend will live in a new `web/` folder in this repo (not a
  separate project), so it can later be wired to `eval/*.json` via a small static data export.
- **`/irl` scope:** a coming-soon placeholder — short explainer + one annotated concept diagram
  (three org boxes, PSI-digest exchange, shared audit-chain ledger) + an explicit "not yet built"
  note. No fabricated dashboards or numbers.

## Site map

```
/                — landing: what FedShield-CTI is, the 4 contributions (C1-C4), links out
/experiments     — findings-driven results site (main deliverable)
/irl             — coming-soon placeholder for cross-org deployment
```

Top nav: `FedShield-CTI | Experiments | IRL`. The v3/v2 dataset toggle lives in the
`/experiments` nav bar (global, not per-card) so switching it re-renders every chart at once.

## `/experiments` structure

Chosen structure: **by headline finding, contribution-tagged** (not by member/M1-M5 tabs, not by
pipeline stage) — each section opens with a claim, backed by a chart, tagged with its
contribution (C1-C4). This reads as a findings-driven research site rather than a filing
cabinet, while staying traceable to owners via tags.

An overview grid of finding-cards (claim + mini chart + contribution tag) opens into a detail
view per finding: full chart(s), stat callouts, a 2-3 sentence methodology note, and a small-print
source citation (e.g. "RESULTS-v3.md §1.6 / `redteam_results.json`").

**11 findings, grouped into 4 clusters:**

Graph & data (C1):
1. Does the graph structure actually help? (GNN vs MLP ablation)
2. How does non-IID severity affect accuracy? (Dirichlet sweep, 5 α values)
3. Can the model do fine-grained 10-class attack typing federated?

Model (C3):
4. Which GNN backbone wins — and does the answer change by dataset? (backbone + layer-depth
   ablation)
5. Does federation beat local-only training? (baseline -> FedAvg -> production)
6. How much FedProx proximal regularization is right? (µ-sweep)
7. What does the model actually attend to? (xAI attention-mask alerts)

Robustness (C1/C4):
8. Can a poisoned client be caught mid-training? (Byzantine red-team)

Privacy (C2):
9. How much do orgs' IPs overlap, and does knowing it help accuracy? (PSI intersection +
   corroboration + payload mechanism)
10. Can gradients leak raw traffic — and does secure aggregation stop it? (DLG attack vs SecAgg)

Integrity (C4):
11. Can training integrity be proven end-to-end, on-chain? (e2e audit + backend latency
    benchmark)

Chart types are matched to data shape: line charts for F1-per-round, grouped bars for
backbone/µ/Dirichlet sweeps, a heatmap for the attack-confusion breakdown, a paired before/after
bar for DLG, and a simple annotated diagram (not a chart) for the on-chain audit flow.

## `/irl` content

Single page: short explainer contrasting today's simulated-org setup with a real deployment
(three genuinely separate orgs, PSI-digest-only exchange, FedProx without raw data sharing,
per-round on-chain hash commitment), one annotated concept diagram, and a plain "Not yet built —
tracked for a future milestone" note.

## Visual style direction

Academic-paper-companion register:
- Serif/slab-serif headings, clean sans body/UI, tabular figures for stat callouts.
- Neutral ink-on-paper palette; one accent color per dataset series (v3 = accent A, v2 = accent
  B), consistent across every chart.
- Generous whitespace on the overview grid; denser detail pages (numbers, captions, citations).
- Minimal motion — a toggle transition on v2/v3 switch, no decorative animation.

## Out of scope

- Wiring the exported frontend to real `eval/*.json` data (future task, once export exists).
- Building the real `/irl` cross-org system.
- Hosting/deployment decisions for `web/`.
- An implementation plan for the frontend itself — Figma Make generates it from the prompt below;
  there is no in-repo code to plan yet.
