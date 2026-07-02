import { ContributionTag } from "../data/findings";

const TAG_STYLES: Record<ContributionTag, string> = {
  C1: "bg-violet-100 text-violet-800 border-violet-200",
  C2: "bg-emerald-100 text-emerald-800 border-emerald-200",
  C3: "bg-sky-100 text-sky-800 border-sky-200",
  C4: "bg-amber-100 text-amber-800 border-amber-200",
  "C1/C4": "bg-rose-100 text-rose-800 border-rose-200",
};

const TAG_LABELS: Record<ContributionTag, string> = {
  C1: "C1 — Graph Learning",
  C2: "C2 — Privacy",
  C3: "C3 — Federation",
  C4: "C4 — Integrity",
  "C1/C4": "C1/C4 — Robustness",
};

interface Props {
  tag: ContributionTag;
  short?: boolean;
}

export function ContributionBadge({ tag, short = false }: Props) {
  return (
    <span
      className={`inline-flex items-center border px-2 py-0.5 rounded text-xs tracking-wide font-medium ${TAG_STYLES[tag]}`}
      style={{ fontFamily: "var(--font-sans)", letterSpacing: "0.04em" }}
    >
      {short ? tag : TAG_LABELS[tag]}
    </span>
  );
}
