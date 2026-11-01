"""Verify manuscript and table numbers against the full-precision JSON artifacts.

This is a read-only consistency check. It does not run experiments or modify
the manuscript.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAPER = REPO / "paper" / "paper_draft.tex"
TABLE = REPO / "paper" / "tables" / "table1_detection.tex"
COMPARISON = REPO / "results" / "paper" / "comparison.json"
GRAPHS = REPO / "results" / "paper" / "graph_provenance.json"

C = json.loads(COMPARISON.read_text(encoding="utf-8"))
G = json.loads(GRAPHS.read_text(encoding="utf-8"))
tex = PAPER.read_text(encoding="utf-8")
table = TABLE.read_text(encoding="utf-8")
norm = re.sub(r"\s+", " ", tex)
table_norm = re.sub(r"\s+", " ", table)

failures = []
checks = 0


def check(label, condition, detail=""):
    global checks
    checks += 1
    if not condition:
        failures.append(f"{label}: {detail}")


def approx(label, actual, expected, nd=4):
    exp = round(float(expected), nd)
    check(label, abs(float(actual) - exp) <= 0.5 * 10 ** (-nd) + 1e-9,
          f"paper={actual} expected={exp}")


def contains(label, needle):
    check(label, needle in norm, f"missing {needle!r}")


def not_contains(label, needle):
    check(label, needle not in norm, f"found forbidden {needle!r}")


# ---------------------------------------------------------------------------
# 1. Required exact claims
# ---------------------------------------------------------------------------
primary = C["primary_metric"]
p = primary["paired_difference"]
w = primary["wilcoxon_signed_rank"]
pooled = C["secondary_metrics"]["pooled_f1"]
macro = C["secondary_metrics"]["class_macro_f1"]
orgs = C["per_organization"]

contains("t p exact", "p=0.00446")
contains("t statistic", "t=5.78")
contains("df", "df$=4$")
contains("CI lower", "[0.0727, 0.2074]")
contains("paired mean", "+0.1401")
contains("wilcoxon p", "p=0.0625")
contains("wilcoxon W", "W=0")
contains("ddof", "ddof${=}1$")
contains("sample SD wording", "sample SD")
contains("85.5 percent", "85.5\\%")
contains("sample SD ratio", "4.05")
contains("minimum attainable", "minimum attainable")
contains("no universal claim", "no claim that federation universally improves")
contains("fairness no claim", "No fairness guarantee is claimed")
contains("offline batch", "offline batch")
contains("synthetic partition", "synthetic attack-family partition")
contains("3 percent", "3\\%")
contains("826309", "826{,}309")
contains("device memory", "4{,}094 MiB")
contains("peak allocated", "3{,}716 MiB")
contains("peak reserved", "3{,}952 MiB")
contains("headroom", "142 MiB")
contains("runtime local", "718.9 s")
contains("runtime fedavg", "746.7 s")

# ---------------------------------------------------------------------------
# 2. Table cells
# ---------------------------------------------------------------------------
rows = {}
row_re = re.compile(
    r"^\s*(.+?)\s*&\s*\$([+-]?\d+\.\d+) \\pm (\d+\.\d+)\$\s*&"
    r"\s*\$([+-]?\d+\.\d+) \\pm (\d+\.\d+)\$\s*&"
    r"\s*\$([+-]?\d+\.\d+) \\pm (\d+\.\d+)\$\s*&"
    r"\s*(.+?)\s*\\\\\s*$"
)
for line in table.splitlines():
    match = row_re.match(line)
    if match:
        rows[match.group(1).strip()] = match.groups()[1:]


def check_table_row(label, block):
    key = label
    check(f"table row present: {label}", key in rows)
    if key not in rows:
        return
    lm, lsd, fm, fsd, dm, dsd, direction = rows[key]
    approx(f"{label} local mean", lm, block["local_only"]["mean"])
    approx(f"{label} local sd", lsd, block["local_only"]["sd"])
    approx(f"{label} fedavg mean", fm, block["fedavg"]["mean"])
    approx(f"{label} fedavg sd", fsd, block["fedavg"]["sd"])
    approx(f"{label} diff mean", dm, block["paired_difference"]["mean"])
    approx(f"{label} diff sd", dsd, block["paired_difference"]["sd"])
    expected_direction = (
        "FedAvg higher" if block["paired_difference"]["mean"] > 0
        else "FedAvg lower" if block["paired_difference"]["mean"] < 0
        else "No change"
    )
    check(f"{label} direction", direction == expected_direction,
          f"paper={direction} expected={expected_direction}")


check_table_row("Organization-mean F1 (primary)", primary)
check_table_row("Pooled F1", pooled)
check_table_row("Class-macro F1", macro)
for org in ("A", "B", "C"):
    check_table_row(f"Org {org} F1", orgs[org]["f1"])

# Caption values
approx("caption paired mean", re.search(r"paired difference \$([+-]?\d+\.\d+)\$", table).group(1),
       p["mean"])
approx("caption CI lower", re.search(r"t-CI \$\[(\d+\.\d+), (\d+\.\d+)\]\$", table).group(1),
       p["ci_95"][0])
approx("caption CI upper", re.search(r"t-CI \$\[(\d+\.\d+), (\d+\.\d+)\]\$", table).group(2),
       p["ci_95"][1])
approx("caption t", re.search(r"\$t=(\d+\.\d+)\$", table).group(1), p["t_statistic"], nd=2)
approx("caption p", re.search(r"two-sided \$p=(\d+\.\d+)\$", table).group(1),
       p["t_p_two_sided_exact"])
approx("caption wilcoxon", re.search(r"Wilcoxon \$W=(\d+)\$, two-sided \$p=(\d+\.\d+)\$", table).group(2),
       w["p_two_sided_exact"])

# ---------------------------------------------------------------------------
# 3. Per-seed paired differences listed in prose
# ---------------------------------------------------------------------------
seed_diffs = [p["values"][i] for i in range(5)]
listed = ["+0.1850", "+0.1416", "+0.0490", "+0.1773", "+0.1474"]
for i, token in enumerate(listed):
    expected = f"{seed_diffs[i]:+.4f}"
    check(f"per-seed diff seed {42+i}", token == expected,
          f"paper={token} expected={expected}")

# Pooled and class-macro seed directions reported in the results section.
pooled_diffs = [C["per_seed"][str(s)]["differences_fedavg_minus_local"]["pooled_f1"]
                for s in range(42, 47)]
macro_diffs = [C["per_seed"][str(s)]["differences_fedavg_minus_local"]["class_macro_f1"]
               for s in range(42, 47)]
check("seed 42 pooled increase", f"{pooled_diffs[0]:+.4f}" == "+0.0142",
      f"actual={pooled_diffs[0]:+.4f}")
check("seed 42 class-macro increase", f"{macro_diffs[0]:+.4f}" == "+0.0042",
      f"actual={macro_diffs[0]:+.4f}")
check("pooled decreases in four seeds", sum(d < 0 for d in pooled_diffs) == 4,
      f"negative={sum(d < 0 for d in pooled_diffs)}")
check("class-macro decreases in four seeds", sum(d < 0 for d in macro_diffs) == 4,
      f"negative={sum(d < 0 for d in macro_diffs)}")
check("seeds 43-46 pooled negative", all(d < 0 for d in pooled_diffs[1:]),
      f"values={pooled_diffs[1:]}")
check("seeds 43-46 class-macro negative", all(d < 0 for d in macro_diffs[1:]),
      f"values={macro_diffs[1:]}")
check("table caption four of five", "four of the five seeds" in table_norm,
      "missing 'four of the five seeds' in table caption")
contains("secondary metrics on average", "lower on average")
# ---------------------------------------------------------------------------
# 4. Organization A per-seed values in prose
# ---------------------------------------------------------------------------
org_a = C["org_a_variance_investigation"]["per_seed"]
fa_values = [org_a[str(s)]["fedavg_f1"] for s in range(42, 47)]
lo_values = [org_a[str(s)]["local_only_f1"] for s in range(42, 47)]
for i, s in enumerate(range(42, 47)):
    check(f"Org A fedavg seed {s}", f"{fa_values[i]:.4f}" in norm,
          f"missing {fa_values[i]:.4f}")
    check(f"Org A local seed {s}", f"{lo_values[i]:.4f}" in norm,
          f"missing {lo_values[i]:.4f}")

# ---------------------------------------------------------------------------
# 5. Counts and provenance
# ---------------------------------------------------------------------------
decomp = C["metric_decomposition"]
approx("attack total", 64515, decomp["total_test_attack_flows"], nd=0)
approx("B+C attack", 55138, decomp["test_attack_flows_by_org"]["B"] + decomp["test_attack_flows_by_org"]["C"], nd=0)
approx("test total", 165272, decomp["total_test_flows"], nd=0)
approx("train total", 578411,
       sum(G["graphs"][f"{o}_train"]["rows"] for o in "ABC"), nd=0)
approx("val total", 82626,
       sum(G["graphs"][f"{o}_val"]["rows"] for o in "ABC"), nd=0)
approx("sample total", 826309,
       sum(G["graphs"][f"{o}_{split}"]["rows"] for o in "ABC" for split in ("train", "val", "test")),
       nd=0)
check("all graph hashes", G["all_graph_hashes_match"] is True)
check("nine graphs", len(G["graphs"]) == 9)
check("all checks", C["verification"]["all_checks_passed"] is True)
check("all five seeds positive", p["all_positive"] is True)

# ---------------------------------------------------------------------------
# 6. Forbidden stale claims/values
# ---------------------------------------------------------------------------
forbidden = [
    "0.0156", "0.0545", "0.0404", "0.1639", "0.0056", "0.0112",
    "0.0031", "0.0024", "0.0094", "0.0178", "0.0081", "0.0177",
    "0.0195", "0.0187", "0.0431", "four of five",
    "3.70 GiB", "3.74 GiB", "4.09 GiB", "p$\\approx$0.01",
    "p\\approx0.01", "Dirichlet", "Federation",
]
for token in forbidden:
    not_contains(f"stale token {token}", token)

# ---------------------------------------------------------------------------
# 7. Generic numeric whitelist audit
# ---------------------------------------------------------------------------
def collect_numbers(obj, out):
    if isinstance(obj, dict):
        for value in obj.values():
            collect_numbers(value, out)
    elif isinstance(obj, list):
        for value in obj:
            collect_numbers(value, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(abs(float(obj)))
    elif isinstance(obj, str):
        for match in re.findall(r"[+-]?\d+(?:\.\d+)?", obj):
            try:
                out.add(abs(float(match)))
            except ValueError:
                pass


expected = set()
collect_numbers(C, expected)
collect_numbers(G, expected)
constants = {
    0, 1, 2, 3, 4, 5, 6, 10, 25, 30, 42, 43, 44, 45, 46, 64, 90, 95,
    130, 142, 2027, 3050, 3716, 3952, 4094, 718.9, 746.7, 826309,
    578411, 82626, 165272, 55138, 64515, 9377, 26170, 28968, 45714,
    28921, 26122, 100757, 256130, 0.005, 0.0005, 0.5, 0.7, 0.1, 0.2,
    2.14, 2.8, 85.5, 4.05, 5.78, 0.00446, 0.0045, 0.0625,
}
expected |= constants

# Round every expected value to 1..6 decimal places.
rounded = set()
for value in expected:
    for nd in range(1, 7):
        rounded.add(round(value, nd))
        if value != 0:
            rounded.add(round(value / 100.0, nd))  # percentage forms

text_no_braces = tex.replace("{,}", ",")
unknown = []
for lineno, line in enumerate(text_no_braces.splitlines(), 1):
    if line.strip().startswith("%"):
        continue
    for match in re.finditer(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[+-]?\d+(?:\.\d+)?", line):
        token = match.group(0).replace(",", "")
        try:
            value = abs(float(token))
        except ValueError:
            continue
        if value == 0:
            continue
        if value not in rounded and round(value, 4) not in rounded:
            unknown.append((lineno, token, line.strip()[:110]))

if unknown:
    print("Numeric tokens not matched by the JSON whitelist (review manually):")
    for lineno, token, context in unknown:
        print(f"  L{lineno}: {token!r}  {context}")
else:
    print("All numeric tokens matched the JSON whitelist.")

print()
print(f"Checks: {checks}, failures: {len(failures)}")
if failures:
    for failure in failures:
        print(f"FAIL: {failure}")
    raise SystemExit(1)
print("PASS: manuscript and table are consistent with the JSON artifacts.")
