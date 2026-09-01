"""
eval/significance_tests.py -- attach statistical evidence to the headline claims.

Every comparison in RESULTS-v3.md / ABLATION.md / COMPARISON.md is currently a
difference between two seed-averaged numbers. Reviewers ask whether those differences
survive the seed noise, which on this project is large (Org A's F1 spans 0.42-0.80
across seeds). This script runs the paired tests and reports effect sizes and
confidence intervals so each claim can be labelled significant, suggestive, or noise.

What it tests
-------------
1. Ablation arms vs the `full` reference   -- paired over the shared seeds
2. Competitor methods vs `fedshield`       -- paired over the shared seeds
3. Federation uplift (local-only vs FedAvg) -- paired over the 5 archived seeds,
   on Org A (the hard org) and on macro F1
4. The "federation STABILISES the hard org" claim -- a variance-ratio (F) test and
   Levene test on Org A's F1 spread, which is a claim about variance, not means

Honesty note wired into the output: with n = 3 paired seeds a two-sided Wilcoxon
signed-rank test cannot go below p = 0.25, so the paired t-test plus Cohen's d and the
95 % CI are the informative statistics at that sample size. Every record carries its
own `n` and an explicit `underpowered` flag so no row can be quoted as "significant"
without the sample size travelling with it.

Usage:
  python eval/significance_tests.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ORGS = ("A", "B", "C")
ALPHA = 0.05


def paired_test(a: List[float], b: List[float], label: str, metric: str) -> Dict:
    """Paired comparison of `a` (variant) against `b` (reference), same seed order.

    Returns the mean difference, its 95 % CI, a paired t-test p-value, Cohen's d for
    paired samples, and a Wilcoxon p when the sample is large enough to produce one."""
    from scipy import stats

    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.size < 2:
        return {"comparison": label, "metric": metric, "n": int(x.size),
                "error": "need >= 2 paired observations"}
    d = x - y
    n = d.size
    mean_d = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n) if sd > 0 else 0.0

    if sd == 0:
        t_p, tstat = (0.0 if mean_d != 0 else 1.0), float("inf") if mean_d else 0.0
        ci = (mean_d, mean_d)
    else:
        tstat, t_p = stats.ttest_rel(x, y)
        crit = stats.t.ppf(1 - ALPHA / 2, n - 1)
        ci = (mean_d - crit * se, mean_d + crit * se)

    # Wilcoxon needs n >= 6 before a two-sided p can reach 0.05 at all
    w_p: Optional[float] = None
    if n >= 6 and np.any(d != 0):
        try:
            w_p = float(stats.wilcoxon(x, y).pvalue)
        except ValueError:
            w_p = None

    cohen_d = mean_d / sd if sd > 0 else (float("inf") if mean_d else 0.0)
    return {
        "comparison": label, "metric": metric, "n": int(n),
        "variant_mean": round(float(x.mean()), 4),
        "reference_mean": round(float(y.mean()), 4),
        "mean_difference": round(mean_d, 4),
        "ci95": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
        "t_statistic": round(float(tstat), 3) if np.isfinite(tstat) else None,
        "p_paired_t": round(float(t_p), 4),
        "p_wilcoxon": round(w_p, 4) if w_p is not None else None,
        "cohens_d": round(float(cohen_d), 3) if np.isfinite(cohen_d) else None,
        "significant_at_0.05": bool(t_p < ALPHA),
        "underpowered": bool(n < 6),
        "per_seed_variant": [round(float(v), 4) for v in x],
        "per_seed_reference": [round(float(v), 4) for v in y],
    }


def variance_test(a: List[float], b: List[float], label: str) -> Dict:
    """Test whether `a` is LESS variable than `b` -- the 'federation stabilises the
    hard org' claim is about spread, which a difference-of-means test cannot address."""
    from scipy import stats

    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    vx, vy = float(x.var(ddof=1)), float(y.var(ddof=1))
    f_stat = vx / vy if vy > 0 else float("inf")
    # one-sided F test: H1 = var(x) < var(y)
    f_p = float(stats.f.cdf(f_stat, x.size - 1, y.size - 1)) if vy > 0 else 0.0
    try:
        lev_p = float(stats.levene(x, y).pvalue)
    except Exception:
        lev_p = None
    return {
        "comparison": label, "metric": "variance of F1",
        "n": int(x.size),
        "variant_std": round(float(x.std(ddof=1)), 4),
        "reference_std": round(float(y.std(ddof=1)), 4),
        "variance_ratio": round(f_stat, 4) if np.isfinite(f_stat) else None,
        "p_one_sided_F_less": round(f_p, 4),
        "p_levene": round(lev_p, 4) if lev_p is not None else None,
        "significant_at_0.05": bool(f_p < ALPHA),
        "underpowered": bool(x.size < 6),
    }


# ---------------------------------------------------------------------------

def from_ablation(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    d = json.loads(path.read_text(encoding="utf-8"))
    runs = d["runs"]
    ref = "full"
    out = []
    for metric in ("pooled_f1", "macro_f1"):
        ref_by_seed = {r["seed"]: r[metric] for r in runs if r["arm"] == ref}
        for arm in dict.fromkeys(r["arm"] for r in runs):
            if arm == ref:
                continue
            by_seed = {r["seed"]: r[metric] for r in runs if r["arm"] == arm}
            seeds = sorted(set(by_seed) & set(ref_by_seed))
            if len(seeds) < 2:
                continue
            out.append(paired_test([by_seed[s] for s in seeds],
                                   [ref_by_seed[s] for s in seeds],
                                   f"ablation: {arm} vs full", metric))
    return out


def from_competitors(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    d = json.loads(path.read_text(encoding="utf-8"))
    runs = d["runs"]
    ref = d.get("reference_method", "fedshield")
    out = []
    for metric in ("pooled_f1", "macro_f1"):
        ref_by_seed = {r["seed"]: r[metric] for r in runs if r["method"] == ref}
        if not ref_by_seed:
            continue
        for m in dict.fromkeys(r["method"] for r in runs):
            if m == ref:
                continue
            by_seed = {r["seed"]: r[metric] for r in runs if r["method"] == m}
            seeds = sorted(set(by_seed) & set(ref_by_seed))
            if len(seeds) < 2:
                continue
            # sign convention: ours minus theirs, so positive = FedShield-CTI ahead
            out.append(paired_test([ref_by_seed[s] for s in seeds],
                                   [by_seed[s] for s in seeds],
                                   f"competitor: fedshield vs {m}", metric))

    # The non-federated rows also carry a mean-local pooled score, which is the convention
    # that actually matches a single global model. Comparing our global model against their
    # own-org-routed score would credit them an oracle we do not get, so the matched test is
    # reported separately and explicitly labelled.
    ref_by_seed = {r["seed"]: r["pooled_f1"] for r in runs if r["method"] == ref}
    for m in dict.fromkeys(r["method"] for r in runs):
        by_seed = {r["seed"]: r["pooled_f1_crossorg"] for r in runs
                   if r["method"] == m and r.get("pooled_f1_crossorg") is not None}
        seeds = sorted(set(by_seed) & set(ref_by_seed))
        if len(seeds) < 2:
            continue
        out.append(paired_test([ref_by_seed[s] for s in seeds], [by_seed[s] for s in seeds],
                               f"competitor: fedshield vs {m} (matched pooling, mean-local)",
                               "pooled_f1"))
    return out


def from_federation_uplift(base_p: Path, fed_p: Path) -> List[Dict]:
    """The archived 5-seed local-only vs in-process-FedAvg runs -- the evidence behind
    the headline federation-uplift and hard-org-stabilisation claims."""
    if not (base_p.exists() and fed_p.exists()):
        return []
    base = json.loads(base_p.read_text(encoding="utf-8"))["per_seed"]
    fed = json.loads(fed_p.read_text(encoding="utf-8"))["per_seed"]
    seeds = sorted(set(base) & set(fed), key=int)
    if len(seeds) < 2:
        return []

    local_a = [base[s]["A"]["f1"] for s in seeds]
    fed_a = [fed[s]["per_org_f1"]["A"] for s in seeds]
    local_macro = [float(np.mean([base[s][o]["f1"] for o in ORGS])) for s in seeds]
    fed_macro = [float(np.mean([fed[s]["per_org_f1"][o] for o in ORGS])) for s in seeds]

    out = [
        paired_test(fed_a, local_a, "federation: FedAvg vs local-only (Org A, hard org)", "f1"),
        paired_test(fed_macro, local_macro, "federation: FedAvg vs local-only (macro)", "f1"),
        variance_test(fed_a, local_a, "federation stabilises Org A (FedAvg vs local-only)"),
    ]
    for o in ORGS:
        out.append(paired_test([fed[s]["per_org_f1"][o] for s in seeds],
                               [base[s][o]["f1"] for s in seeds],
                               f"federation: FedAvg vs local-only (Org {o})", "f1"))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Paired significance tests for headline claims")
    p.add_argument("--ablation", type=Path, default=REPO_ROOT / "results" / "ablation_study.json")
    p.add_argument("--competitors", type=Path,
                   default=REPO_ROOT / "results" / "competitor_baselines.json")
    p.add_argument("--baseline-seeds", type=Path,
                   default=REPO_ROOT / "eval" / "m1_cyber" / "baseline_seeds_results.json")
    p.add_argument("--federated-seeds", type=Path,
                   default=REPO_ROOT / "eval" / "m1_cyber" / "federated_seeds_results.json")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "significance_tests.json")
    args = p.parse_args()

    records = (from_federation_uplift(args.baseline_seeds, args.federated_seeds)
               + from_ablation(args.ablation)
               + from_competitors(args.competitors))

    payload = {
        "experiment": "paired_significance_tests",
        "alpha": ALPHA,
        "note": ("Paired over shared seeds. With n = 3 a two-sided Wilcoxon cannot reach "
                 "p < 0.25, so paired-t + Cohen's d + the 95% CI are the informative "
                 "statistics there; every record carries `n` and `underpowered`. "
                 "Sign convention: ablation = arm minus full; competitor = fedshield "
                 "minus competitor (positive => FedShield-CTI ahead); federation = "
                 "FedAvg minus local-only."),
        "n_tests": len(records),
        "tests": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"{'comparison':58s} {'metric':10s} {'n':>2s} {'diff':>8s} {'p':>7s}  sig")
    print("-" * 96)
    for r in records:
        if "error" in r:
            continue
        diff = r.get("mean_difference", r.get("variance_ratio"))
        pv = r.get("p_paired_t", r.get("p_one_sided_F_less"))
        flag = "YES" if r["significant_at_0.05"] else "no"
        if r.get("underpowered"):
            flag += " (n<6)"
        print(f"{r['comparison'][:58]:58s} {r['metric'][:10]:10s} {r['n']:2d} "
              f"{diff:+8.4f} {pv:7.4f}  {flag}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
