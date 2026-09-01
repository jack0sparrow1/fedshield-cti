"""
eval/verify_related_work.py -- extract citation + reported-number evidence from the
competitor PDFs in downloads/research_papers/ so every claim in
competitive-analysis/COMPARISON.md and paper/related_work.md can be checked against a
primary source before submission.

This exists because the comparison table was assembled from a team gap-analysis doc
rather than from the PDFs, and spot-checking found real misattributions (numbers quoted
from a paper's *related-work* section credited to the paper itself, wrong datasets,
wrong publication years).

Writes a plain-text digest to --out; read it alongside the PDFs when editing the
comparison docs. It is an evidence-gathering aid, not an oracle: it greps, it does not
understand. Every number still gets eyeballed in context.

Usage:
  python eval/verify_related_work.py
  python eval/verify_related_work.py --papers FedGATSage,GraphFedAI
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "downloads" / "research_papers"

DATASET_KWS = [
    "NF-ToN-IoT", "CIC-ToN-IoT", "ToN-IoT", "UNSW-NB15", "UNSW", "BoT-IoT", "N-BaIoT",
    "EdgeIIoT", "Edge-IIoTset", "NSL-KDD", "CICIDS", "CIC-IoT-2023", "CICIoT2023",
    "CICDDoS2019", "Cora", "CiteSeer", "PubMed", "MovieLens", "DARPA", "APTNotes",
]
# lines that look like they carry a headline metric
METRIC_RE = re.compile(
    r"(accur|f1|f-1|precision|recall|auc|balanced|fpr|fnr|false[- ]positive|macro)", re.I)
NUMBER_RE = re.compile(r"\b\d{1,3}\.\d{1,4}\b|\b0\.\d{2,4}\b")


def digest(pdf: Path, max_metric_lines: int = 45) -> str:
    import pypdf

    out = [f"\n{'=' * 78}\nFILE: {pdf.name}\n{'=' * 78}"]
    try:
        reader = pypdf.PdfReader(str(pdf))
    except Exception as exc:  # pragma: no cover
        return "\n".join(out + [f"  !! could not read: {exc}"])

    pages = [p.extract_text() or "" for p in reader.pages]
    text = "\n".join(pages)
    out.append(f"pages: {len(pages)}")

    # --- front matter: title / authors / venue usually live in the first ~40 lines
    head = [ln.strip() for ln in pages[0].split("\n") if ln.strip()][:28]
    out.append("\n-- FRONT MATTER (title / authors / venue) --")
    out += [f"   {ln[:150]}" for ln in head]

    # --- DOI / year
    dois = sorted(set(re.findall(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", text)))[:4]
    if dois:
        out.append("\n-- DOI candidates --")
        out += [f"   {d}" for d in dois]
    years = sorted(set(re.findall(r"\b(20[12]\d)\b", "\n".join(head))))
    if years:
        out.append(f"   year candidates in front matter: {years}")

    # --- which datasets the paper actually uses, and how often
    out.append("\n-- DATASET MENTIONS (count) --")
    hits = [(kw, text.count(kw)) for kw in DATASET_KWS if text.count(kw)]
    hits.sort(key=lambda t: -t[1])
    out += [f"   {kw:16s} {n}" for kw, n in hits] or ["   (none matched)"]

    # --- abstract: the paper's own claim, in its own words
    low = text.lower()
    a = low.find("abstract")
    if a != -1:
        out.append("\n-- ABSTRACT (first 1200 chars) --")
        out.append("   " + " ".join(text[a:a + 1200].split()))

    # --- candidate metric lines
    out.append(f"\n-- METRIC-BEARING LINES (first {max_metric_lines}) --")
    seen, count = set(), 0
    for ln in text.split("\n"):
        s = " ".join(ln.split())
        if len(s) < 12 or s in seen:
            continue
        if METRIC_RE.search(s) and NUMBER_RE.search(s):
            seen.add(s)
            out.append(f"   {s[:190]}")
            count += 1
            if count >= max_metric_lines:
                break

    # --- explicit warning zone: numbers appearing near related-work cues are NOT
    #     the paper's own results (this is the exact trap GraphFedAI's row fell into)
    out.append("\n-- CAUTION: metric lines within 400 chars of a related-work cue --")
    cues = [m.start() for m in re.finditer(
        r"(et al\.\s*\d+\s+(introduc|propos|present|utiliz|recommend)|related work|research synthesis)",
        text, re.I)]
    flagged = 0
    for ln in text.split("\n"):
        s = " ".join(ln.split())
        if not (METRIC_RE.search(s) and NUMBER_RE.search(s)):
            continue
        pos = text.find(ln)
        if any(abs(pos - c) < 400 for c in cues):
            out.append(f"   [near-citation] {s[:170]}")
            flagged += 1
            if flagged >= 12:
                break
    if not flagged:
        out.append("   (none flagged)")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Verify related-work claims against source PDFs")
    p.add_argument("--papers", default="all", help="comma-separated PDF stems, or 'all'")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "eval" / "related_work_evidence.txt")
    args = p.parse_args()

    pdfs = sorted(PAPER_DIR.glob("*.pdf"))
    if args.papers != "all":
        want = {s.strip().lower() for s in args.papers.split(",")}
        pdfs = [f for f in pdfs if f.stem.lower() in want]
    if not pdfs:
        raise SystemExit(f"No PDFs matched under {PAPER_DIR}")

    chunks = [
        "Related-work evidence digest -- generated by eval/verify_related_work.py",
        "Grep-based aid for checking COMPARISON.md / paper/related_work.md against primary",
        "sources. Numbers near a related-work cue are flagged: those belong to a CITED paper,",
        "not to the paper being read.",
    ]
    for pdf in pdfs:
        print(f"  reading {pdf.name} ...", flush=True)
        chunks.append(digest(pdf))

    args.out.write_text("\n".join(chunks), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
