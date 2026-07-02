interface Props {
  matrix: number[][];
  labels: string[];
  color?: string;
  height?: number;
}

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

function cellColor(value: number, baseColor: string): string {
  // From white (low) to baseColor (high)
  // Parse hex to rgb
  const hex = baseColor.replace("#", "");
  const r = parseInt(hex.substring(0, 2), 16);
  const g = parseInt(hex.substring(2, 4), 16);
  const b = parseInt(hex.substring(4, 6), 16);
  const rr = Math.round(lerp(248, r, value));
  const gg = Math.round(lerp(250, g, value));
  const bb = Math.round(lerp(252, b, value));
  return `rgb(${rr},${gg},${bb})`;
}

export function HeatmapChart({ matrix, labels, color = "#2563eb", height = 320 }: Props) {
  const n = labels.length;
  const cellSize = Math.min(Math.floor((height - 40) / n), 40);
  const chartH = cellSize * n + 40;
  const labelW = 80;
  const chartW = cellSize * n + labelW;

  return (
    <div className="overflow-x-auto">
      <svg
        width={chartW}
        height={chartH}
        aria-label="Confusion matrix heatmap"
        style={{ fontFamily: "var(--font-sans)", display: "block" }}
      >
        {/* Column labels (predicted) */}
        {labels.map((label, j) => (
          <text
            key={`col-${j}`}
            x={labelW + j * cellSize + cellSize / 2}
            y={14}
            textAnchor="middle"
            fontSize={9}
            fill="#64748b"
            transform={`rotate(-35, ${labelW + j * cellSize + cellSize / 2}, 14)`}
          >
            {label.length > 8 ? label.substring(0, 8) : label}
          </text>
        ))}
        {/* Row labels (actual) */}
        {labels.map((label, i) => (
          <text
            key={`row-${i}`}
            x={labelW - 4}
            y={32 + i * cellSize + cellSize / 2}
            textAnchor="end"
            dominantBaseline="middle"
            fontSize={9}
            fill="#64748b"
          >
            {label.length > 9 ? label.substring(0, 9) : label}
          </text>
        ))}
        {/* Cells */}
        {matrix.map((row, i) =>
          row.map((val, j) => {
            const x = labelW + j * cellSize;
            const y = 32 + i * cellSize;
            const bg = cellColor(val, color);
            const textColor = val > 0.5 ? "#ffffff" : "#1e293b";
            return (
              <g key={`cell-${i}-${j}`}>
                <rect x={x} y={y} width={cellSize - 1} height={cellSize - 1} fill={bg} rx={1} />
                {cellSize >= 28 && (
                  <text
                    x={x + cellSize / 2}
                    y={y + cellSize / 2}
                    textAnchor="middle"
                    dominantBaseline="middle"
                    fontSize={8}
                    fill={textColor}
                    fontVariantNumeric="tabular-nums"
                  >
                    {val.toFixed(2)}
                  </text>
                )}
              </g>
            );
          })
        )}
        {/* Axis labels */}
        <text
          x={labelW + (n * cellSize) / 2}
          y={chartH - 2}
          textAnchor="middle"
          fontSize={10}
          fill="#94a3b8"
        >
          Predicted class
        </text>
      </svg>
    </div>
  );
}
