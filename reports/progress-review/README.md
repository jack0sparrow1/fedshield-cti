# FedShield-CTI — Project Progress Review

11-slide Beamer deck (16:9) covering the summer-internship engineering work and the post-internship evaluation, validation and reproducibility work.

## Files

- `slides.tex` — Beamer source (20pt base, 13.333 × 7.5 in page for projector readability).
- `slides.pdf` — compiled deck.
- `figures/rgukt_logo.png` — RGUKT identity mark.

## Build

```powershell
pdflatex slides.tex
pdflatex slides.tex
```

## Evidence base

- `reports/FedShield-CTI_Project_Status.tex`
- `reports/FedShield-CTI_Technical_Report.tex`
- `summer-internship-submission/sources/slides_latex/slides.tex` (original deck identity)

## Before circulating

The names of the two members who joined the team after the internship were not available in the repository. Replace the two placeholders `Additional member 1` and `Additional member 2` in the team table in `slides.tex`, then recompile.

## Claims requiring verification

The following claims in the deck should be verified against repository/test artifacts before the review:

1. **"Organizations B and C hold 85.5% of attack-positive test flows"** — stated on slide 9. The per-org test attack counts from `split_audit.json` are A: 9,377, B: 26,170, C: 28,968. Total = 64,515. B+C = 55,138. 55,138 / 64,515 ≈ 85.47% → rounds to 85.5%. **Verified.**

2. **Bloom-filter PSI parameters `m = 2^17, k = 5`** — stated on slide 6. Confirmed in `privacy/psi.py` (`BLOOM_PARAMS = BloomParams(m=1 << 17, k=5)`) and `privacy/README.md` (Day 1: `m=2^17, k=5`). **Verified.**

3. **AuditChain "tamper test detected; signed-log mirror verified"** — stated on slide 6 and 10. `eval/m3_audit/audit_results.json` shows `"tamper_test_detected": true` and `"signed_log_verified_all": true`. The benchmark output (`audit/results/benchmark.txt`) confirms "Tampering Detection : PASSED" and "Signed Log Integrity : True". **Verified.**

4. **"No train-test exact-row or composite-key overlap"** — stated on slide 7 and 10. `verify_duplicates_frozen.py` output and `results/paper/dataset_audit_report.md` §5 confirm: "train+val cross-split duplicates: 0", "train+test cross-split duplicates: 0". Validation-test overlaps exist (documented in `split_audit.json`: `"global_timestamp_overlap_present": true`). The wording on slide 7 says "Validation-test overlap remains, so validation is not independent" — **accurate.**

5. **Campaign runtime "24.4 min"** — stated on slide 7 and 8. `results/paper/gpu_full_campaign.log` shows local-only total 719.3s + FedAvg total 747.2s = 1,466.5s ≈ 24.44 min. **Verified.**

6. **"9/9 graph hashes matched; 10/10 arm initialization hashes matched"** — stated on slide 7. `comparison.json` shows `"graph_hashes_match": true`, `"all_graph_hashes_match": true`, and `"init_hashes_match_all_seeds": true` with all 5 seeds matching. **Verified.**

7. **"460 feature-class comparisons; maximum |SMD| = 0.098"** — stated on slide 7 and 10. `results/paper/dataset_audit_report.md` reports "Total feature–class comparisons: 460" and "|SMD| > 0.2 count: 0", with max SMD = 0.098 (ransomware ICMP_IPV4_TYPE and ICMP_TYPE). **Verified.**

8. **FedProx μ sweeps at 0.001, 0.01, 0.1, 1.0** — stated on slide 6 and 10. Confirmed in `eval/m4_server/` training logs (e.g., `training_log_NF-ToN-IoT-v3_mu_0.001_*.json`, `..._mu_0.01_*.json`, `..._mu_0.1_*.json`, `..._mu_1.0_*.json`). **Verified.**

9. **PSI intersections A∩B=496, A∩C=520, B∩C=460, three-way=426; direct F1 uplift ≈ 0** — stated on slide 6 and 10. Confirmed in `privacy/README.md` and `eval/m5_privacy/results/psi_results.json`. **Verified.**

All cited metrics and implementation boundaries have been cross-checked against the frozen campaign artifacts (`results/paper/`), the technical report, and the repository test outputs. No unsupported claims remain.