# FedShield-CTI — Project Summary

**Federated Intrusion Detection over Heterogeneous Cyber-Threat-Intelligence (CTI) Graphs, with
Cryptographic Privacy, Verifiable Aggregation, and Explainable Alerts.**

Submitted as a *Summer Internship Project Report*, Dept. of Computer Science and Engineering,
**Rajiv Gandhi University of Knowledge Technologies (RGUKT), Nuzvid** (internship May–Jun 2026,
report Jul 2026), guided by **Mr. Kumar Anurupam**. The same codebase is separately being taken
toward a paper targeting **ICDCN 2027** (deadline Jul 30, 2026 AoE).

**Team**

| Name | ID | Contribution |
|---|---|---|
| **Cherri Uday Kiran** | N210665 | Integration Lead, CTI Graph (C1) |
| Baswa Harsha Vardhan | N210191 | R-GAT Model & Explainability (C3 model, xAI) |
| Devannagari Nandeesh | N210030 | Blockchain Audit Layer (C4) |
| Gutti Bhanu Teja | N210025 | Federated Learning Server (C3 training) |
| Reddyvari Umeshchandra Reddy | N210176 | Privacy-Preserving Set Intersection (C2) |

This document separates the **research story** (Parts A–C: motivation, novelty, results) from
**implementation detail** (Part D: architecture internals, hyperparameters, file layout), so it
can be read at two depths — skim Parts A–C for a pitch or interview, drop into Part D only when
asked "how exactly does X work."

---

# Part A — Motivation and Novelty

## 1. The problem, in one paragraph

Organizations defending large networks — banks, ISPs, government agencies — each see only a
fragment of the global attack landscape, but cannot pool raw telemetry with each other due to
regulatory, competitive, and legal constraints. Attackers face no such boundary. Federated
learning is the obvious fix, but naive federated intrusion detection throws away exactly what
makes cyber-threat intelligence (CTI) useful: the *relationships* between hosts, flows, and
services. And the two ways researchers have tried to add that structure back — sharing graph
embeddings across orgs, or trusting a central aggregator — reopen the privacy and trust problems
federation was supposed to solve.

## 2. What FedShield-CTI is

FedShield-CTI is a federated intrusion-detection system built to close three specific gaps at
once, each owned by a named contribution:

| Gap in prior work | FedShield-CTI's answer | Contribution |
|---|---|---|
| Relational CTI structure is discarded | Heterogeneous typed graph (hosts, flows, services, MITRE techniques) + a relational GAT | **C1 + C3** |
| Neighborhood-sharing leaks topology | Private Set Intersection over hashed IDs — reveals shared indicators, zero edges | **C2** |
| The aggregator must be trusted | Per-round hash commitment on an immutable on-chain ledger, independently verifiable | **C4** |
| *(bonus)* Alerts are unexplained black boxes | GNNExplainer top-3 edge/feature attributions per alert | **xAI** |

## 3. Novelty — why this hasn't been done before

Eight comparable systems from the literature were surveyed (federated GNNs, privacy-preserving
FL, and blockchain-audited FL). **Every one of them is missing at least three of the following
five capabilities — FedShield-CTI is the first to combine all five:**

| Capability | Best prior system | FedShield-CTI |
|---|---|---|
| Heterogeneous, typed CTI graph (not flat features / homogeneous IP graph) | HG-CTA — heterogeneous CTI graph, but **not federated** and built from prose reports | ✓ (federated, from flows) |
| Cryptographic **topology** privacy (not feature-DP or unguaranteed embeddings) | DP-FedRec — DP (noisy) on PSI-intersection edges, on recommendation | ✓ PSI, cryptographic, on CTI |
| Relational, edge-typed federated GNN | — (competitors use homogeneous / non-CTI graphs) | ✓ R-GAT |
| No server decryption of updates | — (HE systems decrypt at server or a TPA) | ✓ SecAgg+ |
| Trustless, GDPR-safe verifiable aggregation | TrustChain — clients upload model **parameters** on-chain | ✓ on-chain, O(1), hash-only |

Two further results sharpen the novelty claim beyond the capability checklist:

- **Byzantine robustness that survives non-IID data.** The obvious peer-distance detector fails
  here because the *honest* hard organization looks like the outlier under non-IID splits (measured:
  ~40% attribution, ~55% false-positive rate). FLTrust's server-side clean-reference trust score is
  what actually works — 90–100% attacker attribution at a 0–5% false-positive rate, tested against
  all three orgs as the attacker (§6). We expect aggregate-referenced statistics such as TrustChain's
  on-chain HSIC to share the peer-distance failure mode, but that is *our inference* — TrustChain
  reports no non-IID CTI evaluation.
- **Privacy at zero accuracy cost, honestly measured.** Noise-based privacy is expensive:
  FedGNNLDP's own results span ~33 accuracy points between ε = 0.01 and ε = 100. PSI protects
  cross-org identity cryptographically at **ΔF1 ≈ 0**, and SecAgg+ defeats gradient-inversion
  attacks (100% → 0% reconstruction) with no accuracy trade-off at all.

Full capability matrix and quantitative comparison: §7.

---

# Part B — Results

## 4. Headline numbers

Primary dataset **NF-ToN-IoT-v3**; a second dataset, **NF-ToN-IoT-v2**, reproduces the same
pipeline as a robustness check (numbers below show both where they differ).

| Metric | v3 (primary) | v2 (robustness) |
|---|---|---|
| **Federation uplift** (FedAvg pooled F1 vs. isolated local training) | **+0.19** | +0.18 |
| FedAvg pooled F1 (5-seed mean ± std) | 0.9187 ± 0.0161 | 0.9473 ± 0.0019 |
| Local-only macro F1 (5-seed mean ± std) | 0.880 ± 0.045 | 0.958 ± 0.002 |
| Production system (live Flower + FedProx + on-chain) global F1 | 0.777 | 0.850 |
| Graph structure contribution (GNN − MLP, macro F1) — **local-only regime; narrows to −0.010 pooled under federation, see §5.6** | **+0.070** (+0.155 on the hardest org) | — |
| Gradient-inversion defense (SecAgg+ vs. DLG attack) | 100% → **0%** reconstruction success | — |
| PSI cross-org corroboration | 426 hosts shared by all 3 orgs, **zero topology disclosed** | — |
| On-chain audit | **20/20** rounds verified, **+0.0156%** comms overhead | — |
| Byzantine detection + defense (FLTrust) | 0.90–1.00 attribution, 0–5% false positives, defended F1 0.585 → 0.894 | — |

**In plain terms:** collaborating across three organizations recovers about a fifth of the
detection performance that isolated local training leaves on the table, and every one of the
security/privacy layers (PSI, SecAgg+, on-chain audit, Byzantine defense) delivers its guarantee
at a cost close to zero — in accuracy, in communication, or in false alarms. The graph structure
is worth 7 points of F1 on the hardest organization **when each org trains alone**; once
federation supplies the missing data, that margin largely closes (§5.6). Federation, not the
graph, is the component doing the heavy lifting — which is what the leave-one-out ablation finds
directly (**−0.182 pooled F1 when federation is removed, p = 0.0019** at 5 seeds, the largest
effect in `ABLATION.md`).

**A concrete illustration — federation rescues attack types a single org never sees.** Under the
non-IID split, several attack families (Backdoor, Injection, Password, Ransomware, XSS) are each
owned by only *one* organization, so the other two orgs' local models never encounter a single
example and score F1 ≈ 0.00 on them. The federated model reaches usable F1 on all five (0.42–0.91)
simply by virtue of training across all three organizations. One honestly-reported exception:
**MITM stays near-zero (F1 0.02) even after federation** — there are too few MITM examples
anywhere in the data, and this is flagged as unresolved future work rather than hidden.
(Full per-class table: Appendix, §D.5.)

## 5. Honest negative findings

Reporting where a mechanism *doesn't* help was treated as part of the project's rigor, not a
weakness to bury:

1. **Centralized pooling is not a clean upper bound.** A single global-threshold model trained on
   pooled data collapses whichever organization's class balance most opposes the pool (F1 drops
   to 0.07 on the hardest org) — a single decision threshold can't serve both a benign-heavy and
   an attack-heavy regime at once. This is *evidence for* federation, not a mis-tuned baseline:
   the honest ladder is mean-local < centralized < FedAvg.
2. **Naive FedAvg can hurt** the easier organizations under non-IID drift — the reason FedProx's
   proximal regularization was adopted in the first place.
3. **Naive peer-distance Byzantine detection fails under non-IID** (40% attribution, near chance)
   because the honest-but-hard organization looks like the outlier — the reason FLTrust's
   server-side clean-reference approach was built instead.
4. **PSI's 1-bit "corroborated by peer" signal doesn't move F1** (ΔF1 ≈ +0.0005, noise). The real
   cross-organization value was only demonstrated in an upper-bound mechanism study (K-hop
   subgraph extension, +0.009 F1) — not yet in the live training path.
5. **The hardest organization is genuinely seed-sensitive** on the primary dataset — its F1 spans
   0.42–0.80 across 5 random seeds even though ranking quality (AUC) stays stable. Federation
   partly fixes this: its standard deviation more than halves once organizations collaborate.
6. **Under federation, the graph does not buy detection accuracy over a well-tuned federated
   MLP.** In the controlled comparison (`COMPARISON.md` §3.2, 5 seeds) a plain FedAvg + MLP is a
   statistical tie with us on pooled F1 — and now *numerically* ahead (0.8714 vs 0.8702,
   p = 0.71, was 0.8700 vs 0.8715 in our favor at 2 seeds) — and still *beats* us on macro F1 and
   on the hard org. The leave-one-out ablation now finds removing message passing costs a small
   but *significant* −0.0073 pooled (p = 0.042, was −0.0102/not significant at 3 seeds;
   `ABLATION.md` §A.3). The +0.070 GNN−MLP gap in §4 is a **local-only** result, where structure
   substitutes for scarce data; federation already supplies much of what structure provided. The
   graph's defensible value in this system is the typed structure the explainer reads and the
   cross-org host corroboration PSI operates over — not a headline accuracy win.
7. **The attention backbone costs accuracy.** Swapping R-GAT for GCN *improves* pooled F1 by
   +0.048 and macro by +0.113, both now solidly significant at 5 seeds (p = 0.0013 / 0.0023, was
   p = 0.047 / 0.036 at 3; `ABLATION.md` §A.4). R-GAT ships anyway because its per-relation
   attention masks *are* the xAI mechanism behind the structured alerts — GCN has no edge-mask to
   explain with. The price of that choice is now measured rather than implied.
8. **FedProx's proximal term shows no measurable benefit in the controlled harness**
   (µ = 0 vs µ = 0.1: +0.005 pooled, p = 0.11 at 5 seeds, was p = 0.23 at 3), even though the
   production µ-sweep found µ = 0.1 optimal at 20 rounds on the live Flower stack. The honest
   reading is that FedProx's benefit is configuration-dependent, not a universal win.
9. **Node/edge typing (heterogeneity) trended significant at 3 seeds but did not survive 2
   more.** Removing all node/edge typing looked like the second significant protector of the
   hard org (macro p = 0.027 at 3 seeds); at 5 seeds one added seed (46) landed close to the
   `full` baseline instead of reproducing the other four, dropping it to p = 0.325
   (`ABLATION.md` §A.2). Four of five seeds still show the effect — the honest reading is "real
   in most seeds, not yet a reliable estimate," not "doesn't matter." Meanwhile the *narrower*
   per-relation-weights ablation (`no_edge_typing`, keeping typed nodes/edges but sharing one
   conv) went the other way, from suggestive to significant (macro p = 0.047, was 0.084) —
   type-awareness plausibly matters, per-relation weight matrices measurably do not.
10. **Against federated *graph* competitors, one margin is now significant, the rest remain
    open.** Re-implemented on identical data at 5 seeds (lifted from 2) we still rank first on
    pooled F1, and the GraphFedAI margin (+0.0117) is now significant (p = 0.009, was p = 0.063
    at n = 2) — the margins vs FedGATSage (+0.0185, p = 0.26) and FedGNNLDP (+0.0074, p = 0.74)
    remain unresolved (§3.2). The other significant wins are against the classical per-site
    references, and only once their scores are corrected for the specialist-routing oracle they
    would otherwise get.

## 6. Byzantine robustness, in more detail

A red-team experiment simulated one of three organizations flipping labels for 20 federated
rounds. The attack is severe on its own (pooled F1 drops **0.928 → 0.585**), and the project's
on-chain audit mechanism — by design — does **not** catch it, because it only commits a hash of
the already-aggregated (and now poisoned) model. That gap motivated a second mechanism, FLTrust,
which scores each organization's update against a small clean reference held by the server.

| | Naive peer-distance monitor | **FLTrust (implemented)** |
|---|---|---|
| Attribution accuracy (lowest-trust client *is* the attacker) | ~40–60% (near the 33% chance level) | **90–100%**, tested with each of the 3 orgs as attacker |
| False-positive rate (an honest org flagged) | ~55% | **0–5%** |
| Per-round alarm TPR (threshold fires in a given round) | — | 0.55–0.65 |
| Defended pooled F1 (attacker present) | — | 0.585 → **0.894** |

FLTrust both *detects* the malicious client and *defends* against it — its trust-weighted
aggregation down-weights the flagged update and recovers most of the F1 the attack destroyed.

Two honest qualifications. **The per-round alarm is not the strong part** — the absolute
cosine threshold fires in only ~60% of rounds, so FLTrust is reliable at *ranking* the attacker
last (attribution 0.9–1.0) but would miss a given round if used as a one-shot alarm. And it
**down-weights rather than excludes**: the attacker's mean trust is 0.235 against 0.508 for
honest clients, a 2.2× gap, not a hard zero. Both are the right behaviour for a non-IID setting
where an honest org can legitimately look unusual — but neither should be quoted as "detects the
attacker every round".

**Why not a standard robust aggregator instead?** Krum, Multi-Krum, trimmed mean and median were
run through the identical attack and harness (`eval/robust_aggregation_baselines.py`). The short
answer is that all of them are *peer-statistical* — they assume the honest clients cluster and the
attacker is the outlier — and cross-organizational CTI breaks that assumption at n = 3 clients.
Krum's guarantee requires n ≥ 2f + 3 = 5; trimmed mean with β = 1 collapses into the median when
there are only three values; and both Krum variants must discard honest clients by construction,
which costs F1 even when nobody is attacking (−0.096 for Krum, −0.044 for Multi-Krum).

**The honest caveat: FLTrust does not win on raw F1 recovery.** Multi-Krum reaches 0.883 defended
F1 within 10 rounds, while FLTrust reaches 0.617 at 10 rounds and 0.679 at 20, and the shipped
20-round run reaches 0.894 on a different random trajectory — a spread we do not have enough runs
to characterize. What FLTrust wins on, in every round of every run tested, is **attribution**
(1.00 vs Multi-Krum's 0.90 and Krum's 0.00, the last being structural: Krum zeroes two of three
clients, so the attacker is indistinguishable from the honest client it also discards). Since C4's
contribution is an auditable answer to *who tampered*, that is the property that matters here —
but the trade should be stated as a trade. Numbers and caveats in `ABLATION.md` §B.1.

---

# Part C — Comparison and Positioning

## 7. Comparison against prior work

The only prior system that shares FedShield-CTI's dataset (NF-ToN-IoT) is **FedGATSage**
(*Scientific Reports*, 2024), which makes it the one head-to-head that can be run under matched
conditions rather than a qualitative table alone. Restricting both systems to the same 8-class
attack-typing task:

| Metric (matched 8 classes) | FedGATSage | FedShield-CTI |
|---|---|---|
| Accuracy | 0.607 | **0.824** |
| Macro-F1 | 0.619 | **0.772** |
| Balanced accuracy | **0.786** | 0.776 |

Balanced accuracy is close because FedGATSage's design is recall-first and recall dominates that
metric — but that same design collapses its *precision* on several classes (Scanning 0.105, DoS
0.390, XSS 0.420, Password 0.389). FedShield-CTI is +0.4 to +0.8 precision ahead on exactly those
classes, while trading a smaller loss on Benign/Backdoor, where FedGATSage's community-detection
prior is tuned to win. Full per-class table: Appendix §D.6.

Beyond accuracy, FedGATSage transmits Louvain community embeddings with **no formal privacy
guarantee** (it argues privacy by abstraction), has no verifiable aggregation, and no
explainability — all three of which FedShield-CTI provides, at a fraction of FedGATSage's
~7.5-GPU-hour training cost (FedShield-CTI trains full-batch in CPU-minutes per round).

### Controlled head-to-head — competitor designs re-implemented on our data

The table above and §3's capability matrix both compare against *reported* numbers on each
paper's own dataset. To close that gap, four competitor designs were re-implemented and run under
FedShield-CTI's identical partition, masks, seeds, budget, optimizer and metric code
(`eval/competitor_baselines.py`; full table in `COMPARISON.md` §3.2). Pooled test F1, one global
model over all three orgs, **5 seeds (42–46)**:

| Method | Pooled F1 | Δ vs ours | p |
|---|---|---|---|
| FedAvg + MLP (standard FL-IDS reference) | 0.8714 ± 0.0047 | −0.0011 | 0.71 |
| **FedShield-CTI (ours)** | **0.8702 ± 0.0051** | — | — |
| FedGNNLDP (ε = 1) | 0.8628 ± 0.0393 | +0.0074 | 0.74 |
| GraphFedAI | 0.8585 ± 0.0025 | **+0.0117** | **0.009** |
| FedGATSage | 0.8518 ± 0.0273 | +0.0185 | 0.26 |
| Gradient boosting, per site (no federation) | 0.6595 ± 0.0410 | **+0.2107** | **0.000** |
| RandomForest, per site (no federation) | 0.5105 ± 0.0042 | **+0.3597** | **0.000** |

Read this carefully, because two things in it cut against us and one is easy to misread:

- **We rank first among federated *graph* methods, and the GraphFedAI margin is now
  significant.** Lifting the sweep from 2 seeds to 5 resolved the closest 2-seed call
  (GraphFedAI, p: 0.063 → 0.009). The FedGATSage and FedGNNLDP margins remain unresolved. The
  claim the data now supports is "first place; significantly ahead of one graph competitor,
  margin vs the other two still open" — a real strengthening of "first place, margin
  unresolved," not a restatement of it. Note the plain FedAvg + MLP reference (not a graph
  method) is numerically first overall but statistically tied with us either way (p = 0.71) —
  see finding 6 above.
- **The classical rows are the significant wins, and only after a correction — now p < 0.001.**
  Scored naively, RandomForest (0.914) and gradient boosting (0.933) appear to beat every
  federated method — but those scores route each test flow to the model trained on its *own*
  org, an oracle no single global model receives. Under matched pooling (each model scored on
  the full union, as a global model must be) they fall to 0.511 and 0.660. That collapse *is*
  the cross-org generalization a per-site IDS cannot do, and is the clearest quantitative case
  for federation in the project.
- **LDP is cheaper here than on its authors' own benchmarks** — FedGNNLDP loses only 0.007 to
  us (not significant, p = 0.74), far less than the ~33-point spread its Table 4 reports across
  ε on Cora, because flow features are lower-dimensional and more redundant than citation-graph
  features. The distinction we draw against it is therefore *what* is protected (they perturb
  node features, leaving topology and membership exposed) rather than how much accuracy privacy
  costs.

Not run in that sweep: **FedGAT-ID** — its kNN similarity-graph cache builds fine, but the
5-seed federated training run exhausted this machine's memory (`RuntimeError: bad allocation`,
reproduced on retry); it did not fit this machine's memory budget, not just its compute window.
It is compared on reported numbers only.

Against the remaining systems (different datasets, so not directly comparable on numbers, but
comparable on capability — see §3's table):

- **FedGNNLDP**'s local differential privacy is expensive: ~33 accuracy points between ε = 0.01 and
  ε = 100 on Cora. PSI costs ≈ 0%. *(The "15–30%" figure previously quoted here was that paper's
  centralized-vs-federated gap, not its privacy cost.)*
- **FedHE-Graph / FedGraphHE** rely on homomorphic encryption but still decrypt at the server (or
  a trusted third party) — not a trustless design. FedGraphHE does include an evaluated
  Byzantine-robust aggregator (FRAHIP), on citation/medical data rather than CTI.
- **TrustChain** is the closest audit competitor: clients upload model **parameters** on-chain (a
  GDPR conflict) and it audits with an on-chain HSIC statistic. We expect that statistic to inherit
  the peer-distance failure mode under non-IID CTI, but TrustChain does not evaluate that case.
- **DP-FedRec** does protect topology (with DP, on recommendation) — the nearest relative of our
  C2, not a system we outperform.
- **HG-CTA** builds a heterogeneous CTI graph but is **not federated** and attributes actors from
  prose reports rather than detecting intrusions in flows.
- **FedGAT-ID / GraphFedAI** use homogeneous or session graphs with no topology privacy.

## 8. Real-world applications

- **Cross-organization threat sharing** — banks, ISPs, and CERTs jointly train a stronger
  detector without centralizing raw logs, addressing the exact regulatory blocker (GDPR, sectoral
  banking/telecom rules) that prevents CTI sharing today.
- **SOC triage** — the explainability layer gives analysts a structured "why" per alert instead
  of an opaque confidence score.
- **Regulated, multi-tenant infrastructure** — the on-chain audit gives any tenant independent
  proof the shared model was aggregated correctly, without trusting a single party.
- **Byzantine-resilient consortiums** — the FLTrust mechanism generalizes to any federated
  consortium that must tolerate a misbehaving participant without the shared model collapsing.

## 9. Limitations and future work

- SecAgg+ is validated as a standalone defense against gradient inversion but not yet wired live
  into the production federated training loop.
- PSI's cross-organization value is demonstrated only in an offline mechanism study (K-hop
  subgraph extension); the live client still uses the weaker 1-bit corroboration signal.
- MITM detection remains near-zero after federation — too few examples anywhere in the data.
- The best GNN backbone is dataset-dependent (GCN wins on the primary dataset, GraphSAGE on the
  robustness dataset); R-GAT is kept as production because its attention weights are the
  explainability mechanism, a deliberate trade-off rather than the top scorer.
- Cross-dataset generalization (the whole NF-* NetFlow family is drop-in compatible with the
  existing graph builder) is scoped as the highest-leverage next step but wasn't executed within
  the internship window.
- **Statistical power was the binding constraint on the comparison claims — now partly
  resolved.** Both the ablation and the controlled comparison were lifted from 3/2 seeds to 5
  (2026-08-19); every test still carries `underpowered: true` in `results/significance_tests.json`
  (its threshold is `n < 6`), but the lift already did real work: it turned "ranks first, margin
  unresolved" into "significantly ahead of GraphFedAI" (§7), turned the graph's small federated
  benefit from suggestive into significant (§5.6), and — cautionary tale — turned the
  heterogeneity ablation's significant macro-F1 result into a non-significant one, driven by a
  single outlier seed (`ABLATION.md` §A.2). That last flip is itself the argument for more seeds
  still: a result significant at 3 did not survive 2 more, so nothing here should be treated as
  final at 5 either. `eval/merge_ablation_results.py` / `eval/merge_competitor_results.py` exist
  so further seeds keep folding in without re-running either table.
- **The graph's accuracy contribution under federation is small but now established** (§5.6,
  updated). Removing message passing costs a significant −0.0073 pooled F1 at 5 seeds (was
  −0.0102/not significant at 3). The effect is real, just an order of magnitude smaller than the
  local-only regime's +0.070 — the contribution is still better argued on explainability and
  cross-org corroboration than on this F1 margin alone.
- **Only three clients.** Several conclusions are shaped by n = 3: the classical robust-aggregation
  rules are ill-posed at that count, and the specialist split makes pooled and macro F1 diverge
  sharply. Scaling to 10+ simulated orgs would test how much of this survives.
- `summer-internship-submission/` (report and slide PDFs) was compiled **before** the ablation,
  controlled comparison and citation-verification pass, so its numbers and prior-work claims are
  stale relative to `ABLATION.md`, `COMPARISON.md` §3.2 and `paper/related_work.md` §Corrections.
  Re-compile it, or treat the markdown as the source of truth.

---

# Part D — Implementation Appendix

*Skip this part unless the detail is specifically being asked for — it's the "how," not the "why."*

## D.1 System architecture and data flow

One command drives the full pipeline: `graph → PSI → federated training → on-chain audit →
evaluation`. Stages communicate by writing JSON to disk (not in-process), so each is independently
re-runnable. Federated training launches a **real Flower socket server plus three separate client
processes** (not an in-process simulation) — a genuine multi-process distributed run.

## D.2 Graph construction (C1)

- **Dataset:** NF-ToN-IoT-v3 (primary, 27.5M NetFlow records, 46 features, 9 attack types +
  benign); NF-ToN-IoT-v2 (robustness run, 38 features) on the same code path.
- **Node types:** `ip` (2-dim: log1p-scaled degree + traffic aggregates), `flow_session`
  (46/38-dim raw NetFlow features — this is the classification target), `service` (3-dim: port,
  protocol, app-layer protocol), `mitre_technique` (1-dim, auxiliary, no edges).
- **Edges:** `ip→ip` (communicates_with), `ip→flow_session` (generates), `flow_session→service`
  (uses), each with an auto-generated reverse. A fourth edge, `flow_session→mitre_technique`
  (maps_to), exists only for attack flows and is **deliberately excluded** from the model — its
  mere presence would leak the label through topology.
- **Non-IID org split** (`attack_family` mode): Org A owns DoS/Scanning (~83% benign, the hardest
  organization); Org B owns DDoS/Backdoor/MITM; Org C owns XSS/Injection/Password/Ransomware. A
  second, dataset-agnostic Dirichlet-partition mode provides a controlled non-IID-severity sweep.
- **GNN-vs-MLP ablation:** removing all edges (flat MLP on flow features) drops macro F1 by 0.070
  (0.155 on the hardest org), confirming the graph structure is doing real work.

## D.3 Model (C3, model side)

2-layer edge-typed Relational GAT via PyG `HeteroConv` + `GATv2Conv`, a separate weight matrix and
attention vector per edge type. Layer 1: 4 heads, 64 hidden dims; Layer 2: 1 head, 32 hidden dims
with a residual connection; ELU activation, dropout 0.5; ≈88k parameters. Loss is per-organization
class-weighted cross-entropy (each org computes its own inverse-frequency weights independently).
Training is full-batch transductive (Adam, lr=0.001, weight_decay=5e-4).

Ablations: 2-layer depth is optimal (3-layer oversmooths — embedding variance collapses 2.02 →
0.76); best backbone is dataset-dependent (GCN 0.884 macro-F1 on v3, GraphSAGE 0.988 on v2,
R-GAT 0.829/0.956) — R-GAT is kept as production because its attention *is* the explainability
mechanism. 11/11 automated integrity checks pass (correct edge relations, no train/test leakage,
bit-exact checkpoint round-trip, etc.).

## D.4 Federated protocol (C3, training side) and privacy (C2)

- **Flower 1.31**, real socket server + 3 client processes, **FedProx** aggregation (proximal
  coefficient µ swept over {0.001, 0.01, 0.1, 1.0}; optimal µ is dataset-dependent: 0.1 on v3,
  1.0 on v2). 20 rounds, 5 local epochs/round.
- **Communication overhead:** model weights (≈2 MB/round) dominate the wire; the entire
  privacy+audit stack (SecAgg+ masking + on-chain hash commit) adds only **+0.0156%**.
- **PSI (C2):** Bloom-filter Private Set Intersection over SHA-256-hashed real host IDs — filter
  size m = 2¹⁷ bits, k = 5 hash functions, shared round salt. Only the bit array crosses an
  organizational boundary; a host is reported as shared only if all k of its bit positions are set
  in the peer's filter. Measured intersections: 496 (A∩B), 520 (A∩C), 460 (B∩C), 426 shared by all
  three, verified against 23/23 unit tests.
- **SecAgg+ vs. gradient inversion:** a Deep-Leakage-from-Gradients attack (3 trials, 8 dummy
  nodes) reconstructs raw gradients with 100% success; against SecAgg+-masked output, success
  drops to 0% (recovered-gradient cosine similarity ≈ 0).

## D.5 Verifiable aggregation (C4) and full per-attack-type table

After every round, the server commits `SHA-256(model)` to a Solidity contract (`AuditChain.sol`)
on a local Foundry/Anvil chain; an HMAC signed-log is a local mirror and automatic fallback if the
chain is unreachable (never crashes training). 20/20 rounds committed and verified; a tamper test
(flipped commitment) was correctly detected. Commit ≈25ms, verify ≈11ms (native), negligible next
to a federated round.

Per-attack-class F1, local-only per organization vs. the federated model (v3):

| Attack class | Org A (local) | Org B (local) | Org C (local) | **Federated** |
|---|---|---|---|---|
| Benign | 0.55 | 0.90 | 0.51 | **0.95** |
| Backdoor | 0.00 | 0.59 | 0.00 | **0.84** |
| DDoS | 0.00 | 0.67 | 0.00 | **0.72** |
| DoS | 0.03 | 0.00 | 0.00 | **0.35** |
| Injection | 0.00 | 0.00 | 0.17 | **0.44** |
| MITM | 0.00 | 0.01 | 0.00 | 0.02 |
| Password | 0.00 | 0.00 | 0.17 | **0.71** |
| Ransomware | 0.00 | 0.00 | 0.06 | **0.42** |
| Scanning | 0.40 | 0.00 | 0.00 | **0.80** |
| XSS | 0.00 | 0.00 | 0.55 | **0.91** |

## D.6 Per-class precision vs. FedGATSage (matched task, NF-ToN-IoT-v2)

| Attack class | FedGATSage | FedShield-CTI | Delta |
|---|---|---|---|
| Benign | **0.999** | 0.845 | −0.154 |
| Backdoor | **0.945** | 0.468 | −0.478 |
| DDoS | 0.894 | **0.979** | +0.085 |
| DoS | 0.390 | **0.980** | +0.591 |
| Injection | **0.976** | 0.675 | −0.301 |
| Password | 0.389 | **0.794** | +0.405 |
| Scanning | 0.105 | **0.881** | +0.776 |
| XSS | 0.420 | **0.900** | +0.480 |

## D.7 Technology stack

PyTorch 2.6, PyTorch Geometric 2.8 (`HeteroData`, `HeteroConv`, `GATv2Conv`, `GNNExplainer`) ·
Flower 1.31 · Bloom-filter PSI + custom SecAgg+ · Solidity `AuditChain.sol` on Foundry/Anvil +
Web3.py · Python 3.10 (conda) · Windows 11 host + WSL/Ubuntu for the chain.

## D.8 Repository layout

```
fedshield-cti/
├── main.py                     # entry point -> scripts/run_pipeline.py
├── graph/                      # C1: schema, builder, non-IID org partitioning
├── model/                      # C3 model: R-GAT, local training
├── federated/                  # C3 training: Flower server + org/PSI clients
├── privacy/                    # C2: PSI protocol, DLG attack analysis
├── audit/                      # C4: AuditChain.sol, contract wrapper, signed-log fallback
├── eval/                       # per-member evaluation scripts + result JSONs
├── competitive-analysis/       # COMPARISON.md vs. prior work
├── paper/                      # paper draft (abstract, methodology, related work, LaTeX)
├── RESULTS.md / RESULTS-v3.md / RESULTS-v2.md
└── requirements.txt
```

## D.9 How to run it

```bash
# Full pipeline: graph -> PSI -> 20-round FedProx -> on-chain audit -> eval
python main.py --mode psi --rounds 20 --local-epochs 5

# Fast wiring check
python main.py --mode plain --rounds 2 --skip-f1

# Key evaluation scripts
python eval/m2_aiml/backbone_ablation.py --epochs 120 --patience 20 --seeds 5
python -m privacy.measure_f1_with_vs_without_psi --dataset NF-ToN-IoT-v3

# Paper-facing cross-cutting evals (v3-primary, one shared harness)
python eval/ablation_study.py --arms all --seeds 42,43,44 --rounds 15      # -> ABLATION.md
python eval/competitor_baselines.py --methods all --seeds 42,43 --rounds 15 # -> COMPARISON.md 3.2
python eval/robust_aggregation_baselines.py --rules all --rounds 10         # Krum/median vs FLTrust
python eval/significance_tests.py        # paired tests behind every claim above
python eval/verify_related_work.py       # re-verify citations against the primary PDFs
python eval/render_comparison_table.py   # regenerate the 3.2 table from JSON
python eval/generate_paper_figures.py    # -> results/figures/*.png
```

**Run one at a time.** This box is memory-bandwidth-bound, not core-bound: running these three
ways in parallel measured *slower* than sequential (22 s/round → 2.4 min/round) because only ~2.5
of 12 cores were actually usable. Pass `--threads 4` and let each finish.

## D.10 Engineering challenges (for interview follow-ups)

- Diagnosed and fixed a val/test split bug where the held-out future window wasn't shuffled before
  the val/test cut — flipped the "fair" backbone ranking once corrected and required regenerating
  every downstream artifact.
- The pooled centralized baseline OOM'd at full-batch on 16GB RAM; fixed via a stratified 1/3
  subsample with global feature normalization.
- FLTrust's alarm threshold went through two failed iterations (`cos ≤ 0` too strict, relative
  `cos < 0.75×max` too permissive — re-flagged the honest hard org) before landing on an absolute
  `cos < 0.2` cutoff.
- Bridging a Windows host Python process to a Foundry Anvil chain inside WSL2, with graceful
  degradation (try/except around a lazy Web3 connection) so a missing chain never crashes training.

## D.11 References

1. Li et al. (2020). *Federated Optimization in Heterogeneous Networks* (FedProx). MLSys 2020.
2. Cao et al. (2021). *FLTrust: Byzantine-robust Federated Learning via Trust Bootstrapping*. NDSS 2021.
3. Brody, Alon & Yahav (2022). *How Attentive are Graph Attention Networks?* (GATv2). ICLR 2022.
4. Ying et al. (2019). *GNNExplainer: Generating Explanations for Graph Neural Networks*. NeurIPS 2019.
5. Zhu, Liu & Han (2019). *Deep Leakage from Gradients* (DLG). NeurIPS 2019.
6. Bonawitz et al. (2017). *Practical Secure Aggregation for Privacy-Preserving Machine Learning*. ACM CCS 2017.
7. Sarhan, Layeghy & Portmann (2021). *NetFlow Datasets for ML-Based NIDS* (NF-ToN-IoT / v2).
8. Al Tfaily et al. (2025). *Graph-based Federated Learning Approach for Intrusion Detection in IoT Networks* (FedGATSage). Scientific Reports, 15, 41264.

---

*Compiled from the submitted `summer-internship-submission/01_Project_Report.pdf` (RGUKT Nuzvid,
Jul 2026) and the project's `RESULTS-v3.md`, `RESULTS-v2.md`, `README.md`,
`competitive-analysis/COMPARISON.md`. All numbers match the figures/tables in the submitted
report. Last updated 2026-07-31.*
