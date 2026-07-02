Task:
Design and generate a companion research website for FedShield-CTI consisting of three pages:

1. Landing page (/)
2. Experimental findings platform (/experiments)
3. Real-world deployment placeholder (/irl)

The website should feel like an interactive research paper companion rather than a SaaS product or marketing website.

---

Context:
FedShield-CTI is a federated cyber threat intelligence framework with four major contributions:

C1: Graph-based learning and robustness
C2: Privacy-preserving collaboration
C3: Federated model optimization
C4: Integrity and auditability

The audience consists of:
- Academic reviewers
- Research committees
- Security researchers
- Conference readers (ICDCN 2027 target)

The website exists to communicate experimental findings visually and clearly.

Tone:
Dense, scholarly, evidence-driven, restrained, highly readable.

---

Pages:

Landing Page (/)

Sections:
- Hero section introducing FedShield-CTI
- Four contribution cards (C1-C4)
- System overview illustration
- Research highlights section
- Links to:
    - Experiments
    - IRL deployment page
- Footer with paper and repository placeholders

---

Experiments Page (/experiments)

Purpose:
Present every experimental finding as a findings-driven research experience.

Top Navigation:
FedShield-CTI | Experiments | IRL

Include:
Global dataset toggle:
- v3 (primary)
- v2 (comparison)

Switching datasets should update every chart and statistic simultaneously.

No page reload.

Use smooth but minimal transitions.

---

Overview Section:

Display an overview grid of finding cards.

Each card contains:
- Finding title
- One-sentence claim
- Mini visualization
- Contribution tag

Cards open detailed sections below or navigate to dedicated detail views.

---

Finding Clusters:

Graph & Data (C1)

1.
Does graph structure help?
Charts:
- GNN vs MLP comparison

2.
How does non-IID severity affect accuracy?
Charts:
- Dirichlet alpha sweep
- Multi-series line chart

3.
Can the model perform fine-grained attack typing?
Charts:
- 10-class confusion heatmap

---

Model (C3)

4.
Which GNN backbone wins?
Charts:
- Backbone comparison
- Layer-depth ablation

5.
Does federation beat local-only training?
Charts:
- Baseline
- FedAvg
- Production comparison

6.
What is the optimal FedProx regularization?
Charts:
- Grouped bar chart
- μ sweep

7.
What does the model attend to?
Charts:
- Attention visualization
- Explainability overlays
- Feature importance visual

---

Robustness (C1/C4)

8.
Can poisoned clients be detected?
Charts:
- Byzantine training timeline
- Detection events
- Training rounds visualization

---

Privacy (C2)

9.
How much organizational IP overlap exists?
Charts:
- Intersection visualization
- Corroboration mechanism diagram
- Accuracy comparison

10.
Can gradients leak traffic?
Charts:
- DLG attack visualization
- Before vs after secure aggregation comparison

---

Integrity (C4)

11.
Can training integrity be proven?
Charts:
- End-to-end audit flow diagram
- Backend latency benchmark
- Hash commitment visualization

---

Detail View Structure:

Every finding detail page should contain:

- Large title
- Contribution tag
- Main chart
- Supporting charts
- Statistical callout cards
- Methodology note (2-3 sentences)
- Citation section
- Data source footer

Layout should resemble:
Nature paper
IEEE interactive supplement
Academic dashboard

---

IRL Page (/irl)

Purpose:
Coming-soon placeholder.

Sections:

Hero:
"Cross-Organization Deployment"

Explanation:
Describe how real deployment differs from simulated experiments.

Concept Diagram:
Three independent organizations
PSI digest exchange
Federated learning process
On-chain commitment ledger

Include annotations.

Important:
Clearly state:

"Not yet built. Planned for a future milestone."

Do not fabricate dashboards, metrics, or deployment data.

---

Elements:

Components:
- Top navigation
- Dataset toggle
- Contribution badges
- Figure cards
- Citation blocks
- Methodology blocks
- Statistical cards
- Research callouts
- Figure captions
- Interactive chart containers
- Diagram components

---

Behavior:

- Dataset toggle updates all visualizations.
- Finding cards expand into detailed evidence.
- Charts support hover states.
- Figures display captions.
- Citations are readable.
- Navigation preserves context.
- Minimal transitions only.
- No distracting animations.

---

Visual Direction:

Style:
Academic paper companion.

Typography:
Headings:
Slab serif or serif.

Body:
Clean sans serif.

Statistics:
Tabular figures.

Palette:
Ink on paper.

Dataset Colors:
v3:
One accent color.

v2:
Second accent color.

Use these colors consistently across every chart.

Spacing:
Generous whitespace in overview.
Denser information layouts in detail pages.

Charts:
Clean scientific visualizations.
Publication quality.
No dashboard gradients.
No glassmorphism.
No marketing aesthetics.

---

Accessibility:

WCAG AA contrast.
Keyboard navigation.
Responsive design.
Desktop first.
Tablet support.
Readable chart legends.
Large touch targets.

---

Data:

Use realistic placeholder data only.

Do not invent real FedShield-CTI results.

Every chart should use sample values and clearly indicate placeholder status.

---

Technical Requirements:

Generate:
- Multi-page website
- Reusable chart components
- Reusable figure templates
- Responsive layouts
- Component-based architecture
- Easy future replacement of placeholder datasets with JSON data.

---

Constraints:

Do not design this like:
- SaaS analytics software
- Startup landing pages
- Security company marketing sites
- Futuristic cyberpunk interfaces

Design it like:
- Interactive conference paper
- Digital research supplement
- Scientific publication companion

Prioritize:
Clarity
Credibility
Evidence
Information hierarchy
Scholarly presentation