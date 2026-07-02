import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ResponsiveContainer,
} from "recharts";

interface Props {
  data: { label: string; value: number }[];
  color?: string;
  xDomain?: [number, number];
  xLabel?: string;
  height?: number;
  valueLabel?: string;
  valueDigits?: number;
}

export function HorizontalBarChart({ data, color = "#2563eb", xDomain, xLabel, height = 260, valueLabel = "Value", valueDigits = 3 }: Props) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart
        layout="vertical"
        data={data.map((d) => ({ name: d.label, value: d.value }))}
        margin={{ top: 4, right: 16, left: 8, bottom: xLabel ? 20 : 4 }}
      >
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
        <XAxis
          type="number"
          domain={xDomain ?? [0, 1]}
          tick={{ fontSize: 12, fontFamily: "var(--font-sans)", fill: "#64748b" }}
          axisLine={{ stroke: "#cbd5e1" }}
          tickLine={false}
          label={
            xLabel
              ? { value: xLabel, position: "insideBottom", offset: -12, fontSize: 11, fill: "#94a3b8", fontFamily: "var(--font-sans)" }
              : undefined
          }
        />
        <YAxis
          type="category"
          dataKey="name"
          width={180}
          tick={{ fontSize: 11, fontFamily: "var(--font-sans)", fill: "#475569" }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip
          contentStyle={{
            fontSize: 12,
            fontFamily: "var(--font-sans)",
            border: "1px solid #e2e8f0",
            borderRadius: 4,
            background: "#fff",
          }}
          cursor={{ fill: "#f8fafc" }}
          formatter={(v: number) => [v.toFixed(valueDigits), valueLabel]}
        />
        <Bar dataKey="value" radius={[0, 2, 2, 0]}>
          {data.map((_, i) => (
            <Cell key={`cell-${i}`} fill={color} fillOpacity={0.85 - i * 0.05} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
