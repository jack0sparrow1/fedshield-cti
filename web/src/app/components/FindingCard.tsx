import { FindingMeta, DS_COLORS } from "../data/findings";
import { useDataset } from "../context/DatasetContext";
import { ContributionBadge } from "./ContributionBadge";
import { ResponsiveContainer, BarChart, Bar, LineChart, Line } from "recharts";

interface Props {
  finding: FindingMeta;
  miniData: number[];
  chartType?: "bar" | "line";
  onClick: () => void;
  isOpen: boolean;
}

export function FindingCard({ finding, miniData, chartType = "bar", onClick, isOpen }: Props) {
  const { dataset } = useDataset();
  const color = DS_COLORS[dataset];
  const chartData = miniData.map((v, i) => ({ i, v }));

  return (
    <button
      onClick={onClick}
      className="w-full text-left border border-border rounded bg-card p-4 flex flex-col gap-3 transition-colors hover:border-slate-400 focus-visible:outline-2 focus-visible:outline-offset-2"
      style={{
        borderColor: isOpen ? "var(--ds-v3)" : undefined,
        fontFamily: "var(--font-sans)",
      }}
      aria-expanded={isOpen}
    >
      <div className="flex items-start justify-between gap-2">
        <span
          className="text-xs text-muted-foreground tabular-nums"
          style={{ fontVariantNumeric: "tabular-nums" }}
        >
          Finding {String(finding.id).padStart(2, "0")}
        </span>
        <ContributionBadge tag={finding.tag} short />
      </div>
      <p className="text-sm font-medium leading-snug" style={{ color: "var(--ink)" }}>
        {finding.question}
      </p>
      <p className="text-xs text-muted-foreground leading-relaxed line-clamp-2">
        {finding.claim[dataset]}
      </p>
      {/* Mini spark chart */}
      <div className="h-12 w-full" aria-hidden="true">
        <ResponsiveContainer width="100%" height="100%">
          {chartType === "line" ? (
            <LineChart data={chartData}>
              <Line type="monotone" dataKey="v" stroke={color} strokeWidth={1.5} dot={false} isAnimationActive={false} />
            </LineChart>
          ) : (
            <BarChart data={chartData} barCategoryGap="20%">
              <Bar dataKey="v" fill={color} isAnimationActive={false} radius={[1, 1, 0, 0]} />
            </BarChart>
          )}
        </ResponsiveContainer>
      </div>
      <div className="flex items-center justify-between">
        <span className="text-xs text-muted-foreground">{finding.cluster}</span>
        <span className="text-xs text-muted-foreground">{isOpen ? "▲ collapse" : "▼ expand"}</span>
      </div>
    </button>
  );
}
