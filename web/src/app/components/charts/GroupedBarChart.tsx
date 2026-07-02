import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

interface Series {
  key: string;
  label: string;
  color: string;
}

interface Props {
  data: Record<string, string | number>[];
  categoryKey: string;
  series: Series[];
  yDomain?: [number, number];
  yLabel?: string;
  height?: number;
}

export function GroupedBarChart({ data, categoryKey, series, yDomain, yLabel, height = 280 }: Props) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 16, left: 8, bottom: 8 }} barCategoryGap="30%" barGap={4}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
        <XAxis
          dataKey={categoryKey}
          tick={{ fontSize: 12, fontFamily: "var(--font-sans)", fill: "#64748b" }}
          axisLine={{ stroke: "#cbd5e1" }}
          tickLine={false}
        />
        <YAxis
          domain={yDomain ?? ["auto", "auto"]}
          tick={{ fontSize: 12, fontFamily: "var(--font-sans)", fill: "#64748b" }}
          axisLine={false}
          tickLine={false}
          label={
            yLabel
              ? { value: yLabel, angle: -90, position: "insideLeft", fontSize: 11, fill: "#94a3b8", fontFamily: "var(--font-sans)" }
              : undefined
          }
        />
        <Tooltip
          contentStyle={{
            fontSize: 12,
            fontFamily: "var(--font-sans)",
            border: "1px solid #e2e8f0",
            borderRadius: 4,
            background: "#fff",
          }}
          itemStyle={{ color: "#1a1a2e" }}
          cursor={{ fill: "#f8fafc" }}
        />
        <Legend
          wrapperStyle={{ fontSize: 12, fontFamily: "var(--font-sans)", paddingTop: 8 }}
          iconType="rect"
          iconSize={10}
        />
        {series.map((s) => (
          <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} radius={[2, 2, 0, 0]} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}
