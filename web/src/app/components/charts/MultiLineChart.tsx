import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from "recharts";

interface Series {
  key: string;
  label: string;
  color: string;
  dashed?: boolean;
}

interface ReferenceLineSpec {
  x?: string | number;
  y?: number;
  label?: string;
  color?: string;
}

interface Props {
  data: Record<string, string | number | boolean>[];
  xKey: string;
  series: Series[];
  yDomain?: [number, number];
  xLabel?: string;
  yLabel?: string;
  referenceLines?: ReferenceLineSpec[];
  height?: number;
}

export function MultiLineChart({ data, xKey, series, yDomain, xLabel, yLabel, referenceLines, height = 280 }: Props) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 16, left: 8, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis
          dataKey={xKey}
          tick={{ fontSize: 12, fontFamily: "var(--font-sans)", fill: "#64748b" }}
          axisLine={{ stroke: "#cbd5e1" }}
          tickLine={false}
          label={
            xLabel
              ? { value: xLabel, position: "insideBottom", offset: -4, fontSize: 11, fill: "#94a3b8", fontFamily: "var(--font-sans)" }
              : undefined
          }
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
        />
        <Legend
          wrapperStyle={{ fontSize: 12, fontFamily: "var(--font-sans)", paddingTop: 8 }}
          iconType="plainline"
          iconSize={16}
        />
        {referenceLines?.map((rl, i) => (
          <ReferenceLine
            key={i}
            x={rl.x}
            y={rl.y}
            stroke={rl.color ?? "#ef4444"}
            strokeDasharray="4 4"
            label={{ value: rl.label ?? "", fontSize: 10, fill: rl.color ?? "#ef4444", fontFamily: "var(--font-sans)" }}
          />
        ))}
        {series.map((s) => (
          <Line
            key={s.key}
            type="monotone"
            dataKey={s.key}
            name={s.label}
            stroke={s.color}
            strokeWidth={2}
            strokeDasharray={s.dashed ? "6 3" : undefined}
            dot={false}
            activeDot={{ r: 4, strokeWidth: 0 }}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
