interface Props {
  latencyData: { operation: string; latencyMs: number }[];
  accentColor?: string;
}

export function AuditFlowDiagram({ latencyData, accentColor = "#2563eb" }: Props) {
  const steps = [
    { id: "train", label: "FedProx\nRound", icon: "⊙" },
    { id: "hash", label: "SHA-256\nModel Hash", icon: "#" },
    { id: "chain", label: "AuditChain\nCommit", icon: "⛓" },
    { id: "verify", label: "verifyRound\n(True)", icon: "✓" },
  ];

  const W = 560;
  const H = 160;
  const boxW = 80;
  const boxH = 52;
  const gap = (W - steps.length * boxW) / (steps.length + 1);
  const yCenter = H / 2;

  return (
    <div className="overflow-x-auto">
      <svg
        width={W}
        height={H}
        viewBox={`0 0 ${W} ${H}`}
        aria-label="End-to-end audit flow diagram"
        style={{ fontFamily: "var(--font-sans)", display: "block", margin: "0 auto" }}
      >
        {steps.map((step, i) => {
          const x = gap + i * (boxW + gap);
          const y = yCenter - boxH / 2;
          const isChain = step.id === "chain";
          return (
            <g key={step.id}>
              {/* Arrow to next */}
              {i < steps.length - 1 && (
                <line
                  x1={x + boxW}
                  y1={yCenter}
                  x2={x + boxW + gap}
                  y2={yCenter}
                  stroke="#cbd5e1"
                  strokeWidth={1.5}
                  markerEnd="url(#arrow)"
                />
              )}
              <rect
                x={x}
                y={y}
                width={boxW}
                height={boxH}
                rx={4}
                fill={isChain ? accentColor : "#f8fafc"}
                stroke={isChain ? accentColor : "#e2e8f0"}
                strokeWidth={1.5}
              />
              <text
                x={x + boxW / 2}
                y={y + 16}
                textAnchor="middle"
                fontSize={14}
                fill={isChain ? "#fff" : accentColor}
              >
                {step.icon}
              </text>
              {step.label.split("\n").map((line, li) => (
                <text
                  key={li}
                  x={x + boxW / 2}
                  y={y + 30 + li * 12}
                  textAnchor="middle"
                  fontSize={9}
                  fill={isChain ? "#fff" : "#475569"}
                >
                  {line}
                </text>
              ))}
            </g>
          );
        })}
        <defs>
          <marker id="arrow" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">
            <path d="M0,0 L0,6 L6,3 z" fill="#94a3b8" />
          </marker>
        </defs>
      </svg>

      {/* Latency annotation strip */}
      <div className="mt-4 flex flex-wrap gap-2 justify-center">
        {latencyData.map((d) => (
          <div
            key={d.operation}
            className="text-xs border border-border rounded px-2 py-1 bg-card"
            style={{ fontVariantNumeric: "tabular-nums" }}
          >
            <span className="text-muted-foreground">{d.operation}:</span>{" "}
            <span className="font-medium" style={{ color: "var(--ink)" }}>
              {d.latencyMs >= 1000 ? `${(d.latencyMs / 1000).toFixed(1)} s` : `${d.latencyMs} ms`}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
