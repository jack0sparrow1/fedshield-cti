# Plan: FedShield-CTI Companion Research Website

## Context

FedShield-CTI is a federated cyber threat intelligence framework targeting ICDCN 2027. The project needs a companion research website that reads like an interactive conference paper — dense, scholarly, evidence-driven — not a SaaS product. Currently `src/app/App.tsx` is an empty shell. The goal is to build three pages (/, /experiments, /irl) with realistic placeholder data, dataset toggling (v3/v2), and publication-quality chart visualizations using Recharts.

---

## Architecture

### Routing
Use React Router Data Mode (react-router v7.13.0 is already installed):
- `src/app/App.tsx` — exports `<RouterProvider router={router} />`
- `src/app/routes.ts` — `createBrowserRouter` with Root layout + 3 child routes

### Route map
```
/             → LandingPage
/experiments  → ExperimentsPage
/irl          → IRLPage
*             → NotFound (simple redirect or message)
```

### State management
- `DatasetContext` (`src/app/context/DatasetContext.tsx`) — React context holding `dataset: 'v3' | 'v2'` and setter; wraps the entire router via the Root layout so the toggle in `/experiments` nav persists across the app.

---

## Visual Design System

### Typography
- Add **Lora** (serif, for headings) + **Inter** (sans, for body/UI) via Google Fonts to `src/styles/fonts.css`
- Headings: Lora, medium weight
- Body: Inter, normal weight
- Stats/numbers: Inter with tabular figures (`font-variant-numeric: tabular-nums`)

### Color tokens to add to theme.css
Define two dataset accent colors as CSS custom properties:
```css
--ds-v3: #2563eb;     /* blue-600 — v3 primary dataset */
--ds-v2: #d97706;     /* amber-600 — v2 comparison dataset */
--ink: #1a1a2e;       /* near-black for headings */
--rule: #e2e8f0;      /* light gray for dividers */
```

### Chart palette
- v3 series: `#2563eb` (blue)
- v2 series: `#d97706` (amber)  
- Neutral bars/secondary: `#64748b` (slate-500)
- All charts: white background, no gradients, no glassmorphism

---

## File Structure

```
src/app/
├── App.tsx                          ← RouterProvider entry
├── routes.ts                        ← createBrowserRouter config
├── context/
│   └── DatasetContext.tsx           ← v3/v2 global toggle
├── data/
│   └── findings.ts                  ← all placeholder chart data, keyed by dataset
├── layouts/
│   └── Root.tsx                     ← TopNav + <Outlet />
├── pages/
│   ├── LandingPage.tsx
│   ├── ExperimentsPage.tsx
│   └── IRLPage.tsx
└── components/
    ├── TopNav.tsx
    ├── DatasetToggle.tsx
    ├── ContributionBadge.tsx
    ├── FindingCard.tsx              ← overview grid card (mini chart + claim)
    ├── FindingDetail.tsx            ← expanded detail view per finding
    ├── StatCallout.tsx              ← big number + label card
    ├── MethodologyNote.tsx          ← 2-3 sentence methodology block
    ├── CitationBlock.tsx            ← small-print source citation
    ├── FigureCaption.tsx
    ├── charts/
    │   ├── LineChart.tsx            ← F1-per-round (finding 1, 5, 8)
    │   ├── GroupedBarChart.tsx      ← backbone/Dirichlet/µ sweeps (findings 2, 4, 6)
    │   ├── HeatmapChart.tsx         ← 10-class confusion matrix (finding 3)
    │   ├── PairedBarChart.tsx       ← DLG before/after (finding 10)
    │   └── AuditFlowDiagram.tsx     ← annotated SVG diagram (finding 11)
    ├── diagrams/
    │   └── DeploymentDiagram.tsx    ← /irl concept diagram (3 orgs + PSI + chain)
    └── figma/
        └── ImageWithFallback.tsx    ← (already exists, do not modify)
```

---

## Pages

### Landing Page (`/`)

Sections (top to bottom):
1. **Hero** — title "FedShield-CTI", tagline, two CTA links (→ Experiments, → IRL)
2. **Contributions grid** — 4 cards: C1 Graph Learning, C2 Privacy, C3 Fed Optimization, C4 Integrity/Audit; each has a short descriptor
3. **System overview** — simple annotated SVG showing the federated pipeline (clients → aggregator → audit chain)
4. **Research highlights** — 3–4 stat callouts pulled from placeholder data (e.g., "F1 ≥ 0.92 across 10 attack classes")
5. **Footer** — placeholder links: [Paper PDF — forthcoming], [GitHub Repository — forthcoming], [ICDCN 2027]

### Experiments Page (`/experiments`)

Layout:
- Sticky top nav includes the **DatasetToggle** (v3 / v2 pill switcher)
- Overview grid of 11 **FindingCards** (claim + mini sparkline + contribution tag)
- Each card expands in-place (or scrolls to) a **FindingDetail** section below the grid

The 11 findings are grouped under 4 cluster headings:

| # | Cluster | Finding | Chart type |
|---|---------|---------|------------|
| 1 | Graph & Data (C1) | GNN vs MLP ablation | Grouped bar |
| 2 | Graph & Data (C1) | Non-IID Dirichlet α sweep | Multi-series line |
| 3 | Graph & Data (C1) | 10-class attack confusion | Heatmap |
| 4 | Model (C3) | GNN backbone + layer-depth ablation | Grouped bar |
| 5 | Model (C3) | Baseline → FedAvg → production | Line/bar combo |
| 6 | Model (C3) | FedProx µ sweep | Grouped bar |
| 7 | Model (C3) | Attention / xAI feature importance | Horizontal bar |
| 8 | Robustness (C1/C4) | Byzantine detection timeline | Line + event markers |
| 9 | Privacy (C2) | PSI intersection + corroboration | Bar + annotation |
| 10 | Privacy (C2) | DLG gradient leak vs SecAgg | Paired bar |
| 11 | Integrity (C4) | End-to-end audit + latency benchmark | Annotated flow + bar |

Each **FindingDetail** contains: large title, contribution tag, main chart, supporting charts (where applicable), stat callout cards, methodology note, citation block, data source footer.

### IRL Page (`/irl`)

1. **Hero** — "Cross-Organization Deployment", prominent "Not yet built" badge
2. **Explainer** — 2–3 paragraphs: how real deployment differs from simulation
3. **Concept diagram** — `DeploymentDiagram.tsx`: three org boxes, PSI digest arrows, FedProx aggregation node, on-chain commitment ledger; fully annotated with labels
4. **Milestone note** — callout box: "Planned for a future milestone. No dashboards or metrics exist yet."

---

## Data Layer (`src/app/data/findings.ts`)

Export a `FINDINGS_DATA` object structured as:
```ts
type DatasetKey = 'v3' | 'v2';
type FindingData = {
  [key in DatasetKey]: {
    // per-finding dataset-dependent values
  }
};
```

All values are realistic placeholders. Each chart component reads `dataset` from `DatasetContext` and indexes into `FINDINGS_DATA[dataset]`. This makes future replacement with real JSON data a one-file change.

Placeholder data examples:
- GNN F1 ≈ 0.91–0.94 vs MLP F1 ≈ 0.78–0.82
- Dirichlet α: [0.1, 0.3, 0.5, 1.0, 5.0] → accuracy curves decreasing with lower α
- Backbone comparison: GAT, GCN, GraphSAGE with different F1s per dataset version
- µ sweep: [0.0, 0.01, 0.1, 1.0] with an optimal around 0.01–0.1

---

## Reusable Components

### `TopNav`
- Logo text "FedShield-CTI" (links to `/`)
- Nav links: Experiments, IRL
- On `/experiments` route: includes `DatasetToggle` inline

### `DatasetToggle`
- Two pill buttons: "v3" / "v2"
- Active pill gets dataset accent color
- Calls `setDataset` from context — no page reload

### `ContributionBadge`
- Small pill: "C1", "C2", "C3", or "C4"
- Each has a distinct muted color (not the dataset accent colors)

### `FindingCard`
- Claim sentence (bold)
- Mini sparkline/bar preview using Recharts `<Sparkline>` or tiny `<BarChart>`
- `ContributionBadge`
- Click → expands `FindingDetail` below (accordion pattern using Radix `Collapsible`)

### `StatCallout`
- Large tabular number
- Unit label
- Description label
- Uses Inter with `font-variant-numeric: tabular-nums`

### Chart components
All Recharts-based. Common props: `dataset: DatasetKey`, `width/height`, `data` from `FINDINGS_DATA`.
- Colors injected from constants: `V3_COLOR = '#2563eb'`, `V2_COLOR = '#d97706'`
- All axes labeled, legends readable, tooltips enabled
- `HeatmapChart`: rendered as SVG grid (Recharts doesn't have native heatmap; use a custom SVG cell grid with color scale from white→blue)
- `AuditFlowDiagram` and `DeploymentDiagram`: custom SVG, not Recharts

---

## Implementation Order

1. Fonts → `src/styles/fonts.css` (Lora + Inter from Google Fonts)
2. Theme additions → `src/styles/theme.css` (dataset color tokens)
3. `DatasetContext.tsx`
4. `findings.ts` (all placeholder data)
5. Shared components: `TopNav`, `DatasetToggle`, `ContributionBadge`, `StatCallout`, `MethodologyNote`, `CitationBlock`, `FigureCaption`
6. Chart components (LineChart, GroupedBarChart, HeatmapChart, PairedBarChart, AuditFlowDiagram)
7. `DeploymentDiagram.tsx`
8. `FindingCard` + `FindingDetail`
9. `Root.tsx` layout
10. `LandingPage.tsx`
11. `ExperimentsPage.tsx`
12. `IRLPage.tsx`
13. `routes.ts` + `App.tsx` wiring

---

## Constraints and Notes

- No `@make-kits` package — use existing shadcn/ui components in `src/app/components/ui/` (Badge, Card, Button, Tabs, Collapsible, Separator, etc.)
- No Tailwind font-size/font-weight/line-height classes — override via CSS custom properties and direct style attributes for typography
- Every chart must display a "Placeholder data — not real results" caption via `FigureCaption`
- The `/irl` page must never show fabricated metrics
- Dataset toggle must update all charts simultaneously with no page reload
- Desktop-first, tablet-responsive
- WCAG AA contrast throughout

---

## Verification

1. Navigate to `/` — landing page renders with 4 contribution cards and hero
2. Navigate to `/experiments` — overview grid shows 11 finding cards in 4 clusters
3. Toggle v3 → v2 — all chart data updates without reload; accent colors shift from blue to amber
4. Click a finding card — detail section expands with full chart, stat callouts, methodology note
5. Navigate to `/irl` — "Not yet built" badge is prominent; concept diagram renders with annotations
6. Resize to tablet width — layout reflows cleanly
7. Keyboard navigation works through nav and finding cards
