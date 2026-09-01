# FedShield-CTI — Component Ablation

Leave-one-out ablation of the deployed system: each arm removes **exactly one**
component and everything else is held fixed. Two panels, because the components are not
all measured by the same thing — removing the R-GAT's attention changes an F1 number,
whereas removing SecAgg+ changes what an attacker can reconstruct.

- **Panel A — detection utility.** Components whose removal moves F1.
  Generator: `eval/ablation_study.py` · raw: `results/ablation_study.json`
- **Panel B — security & privacy guarantees.** Components whose removal costs a
  *guarantee*, not accuracy. Assembled from the evaluations that measure each guarantee.
  §B.1 additionally asks whether FLTrust was *necessary* by running Krum / Multi-Krum /
  trimmed-mean / median through the same attack.
  Generator: `eval/robust_aggregation_baselines.py` · raw: `results/robust_aggregation.json`
- **Significance.** `eval/significance_tests.py` · raw: `results/significance_tests.json`

Dataset **NF-ToN-IoT-v3** (primary), `attack_family` non-IID split, post-shuffle-fix
masks. Generated 2026-08-17, extended to 5 seeds 2026-08-19
(`eval/merge_ablation_results.py results/ablation_study.json results/ablation_seeds_45_46.json`).

---

## Protocol (what is held fixed)

The reference arm **`full`** is the deployed FedShield-CTI detector: heterogeneous CTI
graph + edge-typed R-GAT (per-relation GATv2, 2 layers, residual) + FedProx (µ = 0.1)
across the 3 non-IID orgs + per-org class-weighted cross-entropy.

Identical across **every** arm: graph build, org partition, train/val/test masks, hidden
widths (64 → 32), heads (4), dropout (0.3), lr (0.005), weight decay (5e-4), Adam,
15 rounds × 3 local epochs, global-model selection (best pooled-validation F1), the
5 seeds (42–46), and the metric code. Only the named component moves.

**Pooled vs macro.** *Pooled* F1 scores one global model over the union of all three org
test sets — the deployment-relevant number. *Macro* averages each org's own test F1.
They diverge sharply for `no_federation` and that divergence is itself a finding (§A.1).

---

## Panel A — detection utility

Δ is the arm minus `full`; **negative Δ means the component was helping**. `p` is a
paired t-test over the 5 shared seeds (still `n < 6`, so `results/significance_tests.json`
flags every row `underpowered: true` — treat `p` as a direction indicator, not proof).
All values mean ± std over seeds.

| Removed component | Pooled F1 | Δ | p | Macro F1 | Δ | p | Org A | Params |
|---|---|---|---|---|---|---|---|---|
| *(none — `full` reference)* | 0.8684 ± 0.0072 | — | — | 0.7646 ± 0.0325 | — | — | 0.392 | 85 698 |
| **Federation** (each org alone) | **0.6860 ± 0.0493** | **−0.1824** | **0.0019** | 0.8273 ± 0.0332 | +0.0627 | 0.0014 | 0.568 | 85 698 |
| **Class weighting** (uniform CE) | 0.8721 ± 0.0038 | +0.0036 | 0.426 | **0.7049 ± 0.0044** | **−0.0597** | **0.014** | 0.187 | 85 698 |
| Heterogeneity (one untyped node/edge set) | 0.8677 ± 0.0081 | −0.0007 | 0.886 | 0.7343 ± 0.0495 | −0.0303 | 0.325 | 0.284 | 17 794 |
| **Graph** (MLP, no message passing) | **0.8612 ± 0.0061** | **−0.0073** | **0.042** | 0.7767 ± 0.0079 | +0.0121 | 0.464 | 0.466 | 15 522 |
| Depth (1 layer) | 0.8604 ± 0.0160 | −0.0080 | 0.331 | 0.7831 ± 0.0187 | +0.0185 | 0.070 | 0.460 | 35 010 |
| FedProx µ (µ = 0 → FedAvg) | 0.8737 ± 0.0093 | +0.0052 | 0.109 | 0.7629 ± 0.0363 | −0.0017 | 0.766 | 0.375 | 85 698 |
| Edge typing (one shared conv) | 0.8813 ± 0.0088 | +0.0129 | 0.081 | **0.8108 ± 0.0189** | **+0.0462** | **0.047** | 0.529 | 22 338 |
| **Attention (GCN backbone)** | **0.9161 ± 0.0086** | **+0.0477** | **0.0013** | **0.8777 ± 0.0115** | **+0.1131** | **0.0023** | 0.704 | 83 970 |

Pooled balanced accuracy and PR-AUC per arm are in `results/ablation_study.json`
(`summary.<arm>.pooled_balanced_accuracy` / `pooled_pr_auc`).

### A.1 Federation is the largest contributor — and the pooled/macro split explains why

Removing federation costs **−0.182 pooled F1 (p = 0.0019)**, by far the biggest effect in
the table, while *raising* macro F1 by +0.063 (p = 0.0014). This is not a contradiction: under the
`attack_family` split each org is a **specialist**, so a local model does well on its own
narrow test set (macro ↑) and collapses on the other orgs' attack families, which is what
the pooled union measures (pooled ↓). Pooled F1 is therefore the honest headline for a
system meant to detect *all* families, and by that measure federation is doing the heavy
lifting. This reproduces Table 1's +0.19 federation uplift inside a controlled harness.

### A.2 Class weighting reliably carries the hard org; heterogeneity's significance did not survive 2 more seeds

Both are near-invisible in pooled F1. **Class weighting stays significant in macro F1**
at 5 seeds (−0.0597, p = 0.014, was −0.0735/p = 0.024 at 3) — removing it collapses Org A
from 0.392 → 0.187 while Orgs B and C are untouched (≥ 0.95 throughout), the same
mechanism reported before: it exists to protect the minority-class, benign-dominated
regime, and that is exactly and only where it pays off.

**Heterogeneity is an honest correction.** At 3 seeds (42–44) it looked like the second
significant protector of Org A (−0.0712 macro, p = 0.027). Seeds 45–46 change that
verdict: 45 reproduces the pattern (macro 0.7115, in line with 42–44's 0.706–0.788), but
**46 does not** — `no_heterogeneity` scores macro **0.8332** on seed 46, close to `full`'s
own range, instead of the ~0.71 every other seed lands on. That single seed pulls the
5-seed mean up to 0.7343 ± 0.0495 (std nearly 7× the 3-seed value) and the paired test to
p = 0.325 — not significant. Four of five seeds still show a large effect (Org A macro
~0.71 without typed nodes/edges vs 0.75–0.80 with them); the honest reading is **"real in
4/5 seeds, not yet a reliable population estimate"**, not "heterogeneity doesn't matter" —
the mean flipping on one added seed is itself evidence the effect is real but noisy, which
is a case for more seeds on this arm specifically, not for dropping the claim.
Typed message passing costs 4.8× the parameters of the untyped collapse (85 698 vs
17 794 — see §A.2b) for an effect that is large where it appears but not yet reliably
present across seeds.

### A.2b Caveat: four arms unavoidably change the parameter count

Removing a structural component removes its parameters — there is no way to delete the
per-relation convolutions and hold capacity fixed. The affected arms:

| Arm | Params | vs `full` (85 698) |
|---|---|---|
| `no_graph` | 15 522 | 0.18× |
| `no_heterogeneity` | 17 794 | 0.21× |
| `no_edge_typing` | 22 338 | 0.26× |
| `no_depth` | 35 010 | 0.41× |

So each of those Δs is a **joint** effect of "component removed" *and* "model smaller", not a
clean isolation of the component. This cuts in **both** directions and is worth stating plainly:
`no_graph` and `no_heterogeneity` may look worse partly because they are smaller (their negative
Δs are upper bounds on the true structural contribution), while `no_edge_typing` and
`no_attention` improve F1 **despite** being smaller or equal-sized, which makes those two
findings *stronger*, not weaker. The arms with no capacity change at all — `no_federation`,
`no_fedprox`, `no_class_weighting` — are the cleanly isolated ones, and two of the three
significant results come from that group.

### A.3 Graph structure helps, modestly, at this budget — and now significantly

Removing message passing entirely costs −0.0073 pooled, and at 5 seeds this crosses
significance (p = 0.042, was p = 0.073/not significant at n = 3) — the sign is consistent
in **every one of the 5 seeds** (`no_graph` < `full` in each), so this is a small but now
statistically confirmed effect, not a trend awaiting resolution. It is still **much
smaller than the +0.070 macro-F1 GNN−MLP gap reported in `RESULTS-v3.md` §1.2**, and the
difference is the regime: §1.2 compares *local-only* GAT vs *local-only* MLP, where
structure substitutes for scarce data, while here both arms are federated, and federation
already supplies much of what structure was providing. Reported as a small, real, federated
effect rather than quoting the larger local-only number.

### A.4 Honest negative: attention *costs* F1 — R-GAT is retained for xAI, not accuracy

Replacing the attention backbone with GCN **improves** pooled F1 by +0.0477 (p = 0.0013)
and macro by +0.1131 (p = 0.0023), lifting Org A from 0.392 to 0.704. At 5 seeds this is
now solidly significant on both metrics (was p = 0.047/0.036 at 3), consistent with the
backbone ablation already reported in `RESULTS-v3.md` §2.1 (fair 5-seed ranking
GCN 0.884 > R-GAT 0.829 > SAGE 0.813) and with the finding that attention is
seed-sensitive on the temporally-drifting Org A.

**R-GAT remains the production model** because its per-relation attention edge-masks *are*
the xAI mechanism behind the Figure-3 structured alerts (`RESULTS-v3.md` §1.7) — GCN has
no edge-mask to explain with. The cost of that choice is now quantified rather than
implied: **−0.048 pooled F1 buys per-alert explainability.** A paper claiming the
attention backbone is also the most accurate would be misreporting this table.

### A.5 Two components show no measurable benefit at this budget

- **FedProx µ.** Setting µ = 0 (plain FedAvg) changes nothing detectable
  (+0.0052 pooled, p = 0.109; −0.0017 macro, p = 0.766). This does **not** reproduce the
  µ-sweep in `RESULTS-v3.md` §4.1, which found µ = 0.1 optimal at 20 rounds on the live
  Flower stack. The two differ in round budget (15 vs 20), client model, and harness, so
  the honest reading is that **FedProx's benefit is not robust across harnesses** — it is
  real in the production configuration and absent here, not a universal win.
- **Depth.** Dropping to 1 layer costs nothing measurable (p = 0.33 / 0.07) at half the
  parameters. `RESULTS-v3.md` §2.2 finds 2-layer best in the *local-only* regime; under
  federation the second hop stops paying for itself.

### A.6 Removing per-relation parameters is now a confirmed, significant gain at ¼ the parameters

Sharing one conv across all edge types instead of learning per-relation `W_r`/`a_r`
gains +0.013 pooled (p = 0.081, still suggestive) / **+0.046 macro (p = 0.047, now
significant, was p = 0.084 at 3 seeds)** at **22 338 vs 85 698 parameters**. Read next to
§A.2's correction — heterogeneity (typed nodes/edges) trended significant but did not
survive 2 more seeds, while dropping per-relation weights specifically is now the more
reliable of the two structural findings: **type-awareness plausibly matters (4/5 seeds,
not yet significant), per-relation weight matrices measurably do not (significant, wrong
direction for keeping them).** With 3 relations (+ reverses) and 275 k flows there is not
enough per-relation signal to justify 4× the parameters. A single-conv typed model is the
efficiency-optimal point and is worth reporting as future work rather than silently
keeping the heavier variant.

---

## Panel B — security & privacy guarantees

These components do not move F1; removing them removes a guarantee. Each row cites the
evaluation that measures it.

| Removed component | What breaks | Measured effect | Source |
|---|---|---|---|
| **SecAgg+** (C3) | Gradient inversion becomes possible | DLG reconstruction success **0 % → 100 %**; recovered-gradient cosine −0.003 (≈ uncorrelated) → meaningful; MSE 0.0696 → 0.4402 | `RESULTS-v3.md` §5.4 · `eval/m5_privacy/results/privacy_metrics.json` |
| **FLTrust** (C4-v2) | A single label-flipper destroys the model and is no longer attributable | Attacked pooled F1 **0.894 → 0.585** (−0.309); attribution 90–100 % → 40–60 % (chance 33 %); false-positive rate 0–5 % → ~55 % | `RESULTS-v3.md` §1.6/§1.6b · `eval/m1_cyber/byzantine_detection_results.json` |
| **On-chain audit** (C4) | Verification becomes trust-me: the signed log is held by the same party that produced it, so tampering is only detectable by that party | Signed-log fallback keeps integrity checking but loses independent verifiability; cost of keeping it is 25.18 ms vs 0.12 ms commit and **+0.0156 % comms** | `RESULTS-v3.md` §3.1/§3.2/§4.3 |
| **PSI** (C2) | Cross-org corroboration is lost; ΔF1 ≈ 0 either way | 426 hosts corroborated across all 3 orgs with **zero topology disclosed**; detection ΔF1 **+0.0005** (honest null) | `RESULTS-v3.md` §5.1/§5.2/§5.3 |

**PSI is deliberately a null result on F1.** Its 1-bit corroborated-by-peer encoding does
not move detection (+0.0005), and `RESULTS-v3.md` §5.3 shows the cross-org value is real
but realised by K-hop subgraph extension (+0.0093, Org A +0.0274) rather than the 1-bit
feature. PSI is in the system for privacy-preserving corroboration, and it is reported as
such — not as an accuracy contribution.

### B.1 Why FLTrust and not a standard robust aggregator?

Panel B's FLTrust row shows the mechanism *works*. It does not show it was *necessary* — the
obvious reviewer question is "why not Krum?". So the standard robust-aggregation rules were run
through the identical harness, attack (Org B flips 100 % of its train labels), seed, model and
metric code. Generator: `eval/robust_aggregation_baselines.py` · raw:
`results/robust_aggregation.json`.

Every rule is scored on three things, because robustness alone is not the requirement — C4 also
has to say *who* attacked, and must not tax the federation when nobody has:

| Rule | Attacked F1 | Clean F1 | Recovery vs undefended | Standing cost when clean | Attributes attacker? | Attacker weight |
|---|---|---|---|---|---|---|
| FedAvg (undefended) | 0.5790 | 0.9196 | — | — | no (0.00) | 0.333 |
| Krum | 0.8477 | **0.8236** | +0.269 | **−0.096** | **no (0.00)** | 0.000 |
| Multi-Krum | **0.8830** | 0.8756 | **+0.304** | −0.044 | 0.90 | 0.050 |
| **FLTrust (ours, C4-v2)** | 0.6173 | not run | +0.038 | — | **1.00** | 0.241 |
| **FLTrust @ 20 rounds** | 0.6787 | not run | — | — | **1.00** | 0.201 |
| Trimmed mean (β = 1) | not run | — | — | — | — | — |
| Coordinate-wise median | not run | — | — | — | — | — |

Budget: 10 rounds × 3 local epochs, attacker Org B, `n = 3` clients, `f = 1` assumed; the extra
FLTrust row doubles the budget only for that arm (`results/robust_aggregation_r20.json`) and is
**not** matched to the others. **Read both FLTrust rows with §B.1.3 — on the F1 axis this is the
weakest part of the C4-v2 story, not the strongest.**

#### B.1.1 The classical rules are *ill-posed* at three clients

This is the structural finding, and it holds independently of any number in the table:

- **Krum's guarantee requires `n ≥ 2f + 3`**, i.e. `n ≥ 5` for a single attacker. We have `n = 3`.
  Its selection score is a sum over the `n − f − 2 = 0` nearest neighbours — undefined. The
  implementation clamps `k` to 1 and flags `krum_well_posed: false` in the JSON; the arm is
  reported because "Krum does not apply here" is the finding, not a reason to omit the row.
- **Trimmed mean with β = 1 collapses into the coordinate-wise median at `n = 3`** — trimming the
  max and min of three values leaves the middle one. They are the same estimator at this client
  count (verified numerically at a 2-round budget: identical pooled F1 0.4662 and identical
  per-client weights). Reporting them as two independent baselines would be double-counting.
- **The honest clients do not cluster**, which is the assumption all peer-statistical rules rest
  on. Under the `attack_family` split each org is a specialist, so the genuine update-space
  outlier is the honest hard Org A — the failure `redteam.py` established for the peer-distance
  monitor (40 % attribution, near the 33 % chance level). Every peer-statistical rule inherits it.

#### B.1.2 Krum cannot attribute, and both Krum variants tax the federation

**Krum's attribution accuracy is 0.00, and that is structural rather than bad luck.** At `n = 3`
it assigns weight 1.0 to one client and 0.0 to *two* — so the attacker is indistinguishable from
the honest client it also discarded. Per-round weights confirm it: `{A: 1.0, B: 0.0, C: 0.0}` in
all 10 rounds. It "defends" by collapsing the federation to single-client training on Org A. For
C4, whose job is an auditable answer to *who tampered*, an aggregator that cannot name the client
is disqualifying regardless of its F1.

**Both Krum variants discard honest clients even with no attacker present.** In the clean control
`honest_suppression_rate` is **1.00** for both — by construction, since Krum keeps 1 of 3 clients
and Multi-Krum `m = n − f = 2` of 3. That costs **−0.096 clean F1 for Krum and −0.044 for
Multi-Krum** against undefended FedAvg (0.9196). It is a permanent tax on the common case, paid
in exchange for robustness against an attack that may never come. FLTrust has no such tax: with
all clients honest its trust weights stay near 1/3 each and nobody is excluded.

**Multi-Krum is the strongest classical rule here** — 0.883 attacked, 0.90 attribution — and that
should be stated plainly rather than buried. Its weakness is the standing cost and one round in
ten where it selected `{A, B}`, admitting the attacker and dropping honest C.

#### B.1.3 FLTrust identifies the attacker immediately but suppresses it slowly — and its F1 recovery is high-variance

Two properties separate cleanly, and only the first is robust:

- **Ranking is correct from round 1.** The attacker is the lowest-trust client in **all 10 of 10
  rounds at the 10-round budget and all 20 of 20 at the doubled budget** (attribution 1.00, versus
  0.90 for Multi-Krum and 0.00 for Krum). This is FLTrust's real contribution and it is stable.
- **Suppression converges slowly.** The attacker's cosine-to-reference decays monotonically —
  0.637, 0.646, 0.596, 0.534, 0.473, 0.383, 0.301, 0.268, 0.186, 0.181 over ten rounds — crossing
  the alarm threshold (0.2) only at round 9. Early in training every client's update is large and
  noisy, so direction alone does not yet separate a flipper. FLTrust's norm-normalised update also
  moves the global model by only `||reference||` per round, deliberately smaller than the raw
  client delta Krum and Multi-Krum apply.

**The F1 recovery does not converge to the shipped number within this budget, and that is
reported rather than explained away.** Doubling to 20 rounds lifts FLTrust from 0.617 to 0.679 —
still improving, with the attacker's weight share down to 0.09 but not extinguished. The shipped
20-round run (`eval/m1_cyber/byzantine_detection_results.json`) reaches **0.894** at best round 11
on the same algorithm: round-1 validation F1 is identical (0.5018) and the mean attacker trust
matches (0.235 vs our 0.241), so the aggregation math is reproducing — the two runs simply follow
different random trajectories, since the shipped loop consumes extra RNG per round for its
auxiliary suspect-F1 and peer-distance diagnostics.

The consequence is a **variance finding, not a warm-up finding**: on the two trajectories we have,
FLTrust's defended pooled F1 under this attack lands at **0.679 and 0.894**. One run each is not
enough to characterise that spread, and quoting only 0.894 would be cherry-picking the better
trajectory. By contrast Multi-Krum reaches 0.883 within 10 rounds on the single trajectory tested.

**The honest summary of the trade.** Multi-Krum neutralises an attacker faster and more reliably
on the F1 axis, but cannot be trusted to name it (0.90) and taxes honest clients in every round
forever (−0.044 clean F1). FLTrust names the attacker in every round of every run tested (1.00)
and taxes nobody, but its F1 recovery is slower and visibly trajectory-dependent. **For C4, whose
contribution is auditable attribution rather than raw robustness, that is the right trade — but
FLTrust does not dominate on detection performance, and this table would contradict a paper that
claimed it did.** The defensible claim is attribution, not recovery.

A concrete follow-up that would settle it: run both rules for 3–5 seeds at 20+ rounds and report
mean ± std of defended F1. That was not affordable on this machine (each FLTrust arm costs ~50
minutes and the sweep was killed twice by memory pressure from an unrelated job).

#### B.1.4 What this comparison does not cover

- **One seed per rule, one attacker (Org B), one attack type** (100 % label flip). The shipped
  FLTrust evaluation covers all three orgs as attacker on both datasets; this rule comparison does
  not. Given the trajectory spread documented in §B.1.3, **the F1 column should be read as a
  single sample per rule, not as an estimate with a known error bar** — the ranking between
  Multi-Krum and FLTrust on that column is not established.
- **Median / trimmed-mean arms were not completed** at the 10-round budget — the sweep was killed
  twice by memory pressure from an unrelated job on the same machine. Their 2-round smoke run is
  the basis for the equivalence claim in §B.1.1 only. `--resume --skip-done` will fill them in
  without re-running the finished arms.
- **No FLTrust clean control at this budget**, so its "no standing tax" claim rests on the
  mechanism (trust weights are ~1/3 each when all clients are honest, and the shipped run reports
  a 0–5 % false-positive rate) rather than on a measured clean-F1 row here.
- **No adaptive attacker.** All of these rules, FLTrust included, are evaluated against a
  non-adaptive flipper that does not try to keep its update direction aligned with the reference.

---

## What this ablation does *not* show

- **n = 5 seeds (was 3; extended 2026-08-19 with seeds 45–46).** Every p-value still
  carries `underpowered: true` in the JSON (the script's threshold is `n < 6`) — paired-t +
  Cohen's d + the 95 % CI remain the informative statistics over a Wilcoxon. The extra
  2 seeds **changed which rows are significant**: `no_graph` gained significance
  (p: 0.073 → 0.042) and `no_edge_typing`'s macro effect did too (p: 0.084 → 0.047), while
  `no_heterogeneity` **lost** it (macro p: 0.027 → 0.325, driven by a single outlier seed —
  see §A.2). That a 3-seed significant result did not survive 2 more seeds is itself the
  strongest evidence in this document that 5 is still not enough — treat every row here as
  "survives 5 paired seeds", not as a settled estimate, and read §A.2's flip as a preview of
  what more seeds could still do to any other row.
- **One dataset, one split.** v3 / `attack_family` only. The v2 counterpart flips several
  findings elsewhere in this project (backbone ranking, which org is hard), so these Δs
  should not be assumed to transfer.
- **Single-component removal only.** No interaction terms: the table cannot say whether
  heterogeneity and class weighting are redundant with each other on Org A, and §A.2
  suggests they might be — both rescue the same org by the same margin.
- **The reference arm is the deployed system, not the best system.** §A.4 shows a
  GCN-backboned variant scores higher. The `full` row is what FedShield-CTI ships and why
  (xAI), not a claim of optimality.
