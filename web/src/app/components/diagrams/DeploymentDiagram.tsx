export function DeploymentDiagram() {
  const W = 620;
  const H = 360;

  const orgs = [
    { id: "A", x: 60, y: 100, label: "Organization A", sub: "Gov. Agency" },
    { id: "B", x: 60, y: 210, label: "Organization B", sub: "Financial Sector" },
    { id: "C", x: 60, y: 310, label: "Organization C", sub: "Critical Infra." },
  ];

  const aggX = 300;
  const aggY = 200;

  const chainX = 500;
  const chainY = 200;

  return (
    <div className="overflow-x-auto">
      <svg
        width={W}
        height={H}
        viewBox={`0 0 ${W} ${H}`}
        aria-label="Deployment concept diagram: three organizations exchanging PSI digests and committing to an on-chain ledger"
        style={{ fontFamily: "var(--font-sans)", display: "block", margin: "0 auto" }}
      >
        <defs>
          <marker id="dep-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0 L0,6 L6,3 z" fill="#94a3b8" />
          </marker>
          <marker id="dep-arrow-blue" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0 L0,6 L6,3 z" fill="#2563eb" />
          </marker>
        </defs>

        {/* Org boxes */}
        {orgs.map((org) => (
          <g key={org.id}>
            <rect x={org.x} y={org.y - 22} width={120} height={44} rx={5} fill="#f8fafc" stroke="#cbd5e1" strokeWidth={1.5} />
            <text x={org.x + 60} y={org.y - 6} textAnchor="middle" fontSize={11} fontWeight={600} fill="#1a1a2e">
              {org.label}
            </text>
            <text x={org.x + 60} y={org.y + 8} textAnchor="middle" fontSize={9} fill="#64748b">
              {org.sub}
            </text>

            {/* PSI arrow to aggregator */}
            <line
              x1={org.x + 120}
              y1={org.y}
              x2={aggX - 52}
              y2={aggY}
              stroke="#94a3b8"
              strokeWidth={1.2}
              strokeDasharray="4 3"
              markerEnd="url(#dep-arrow)"
            />
            {/* PSI label on middle org only */}
            {org.id === "B" && (
              <text x={(org.x + 120 + aggX - 52) / 2} y={aggY - 8} textAnchor="middle" fontSize={9} fill="#64748b">
                PSI digest only
              </text>
            )}
          </g>
        ))}

        {/* FedProx gradient arrow back */}
        {orgs.map((org) => (
          <line
            key={`back-${org.id}`}
            x1={aggX - 52}
            y1={aggY + 2}
            x2={org.x + 120}
            y2={org.y + 2}
            stroke="#2563eb"
            strokeWidth={1.2}
            markerEnd="url(#dep-arrow-blue)"
            opacity={0.5}
          />
        ))}

        {/* Aggregator */}
        <rect x={aggX - 52} y={aggY - 32} width={104} height={64} rx={6} fill="#eff6ff" stroke="#2563eb" strokeWidth={1.5} />
        <text x={aggX} y={aggY - 14} textAnchor="middle" fontSize={11} fontWeight={600} fill="#1d4ed8">
          FedProx
        </text>
        <text x={aggX} y={aggY} textAnchor="middle" fontSize={9} fill="#3b82f6">
          Aggregator
        </text>
        <text x={aggX} y={aggY + 12} textAnchor="middle" fontSize={9} fill="#3b82f6">
          + SecAgg
        </text>
        <text x={aggX} y={aggY + 24} textAnchor="middle" fontSize={8} fill="#93c5fd">
          (no raw data)
        </text>

        {/* Aggregator → chain arrow */}
        <line
          x1={aggX + 52}
          y1={aggY}
          x2={chainX - 46}
          y2={chainY}
          stroke="#d97706"
          strokeWidth={1.5}
          markerEnd="url(#dep-arrow-amber)"
        />
        <text x={(aggX + 52 + chainX - 46) / 2} y={chainY - 10} textAnchor="middle" fontSize={9} fill="#d97706">
          hash commitment
        </text>

        <defs>
          <marker id="dep-arrow-amber" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0 L0,6 L6,3 z" fill="#d97706" />
          </marker>
        </defs>

        {/* On-chain ledger */}
        <rect x={chainX - 46} y={chainY - 32} width={92} height={64} rx={6} fill="#fffbeb" stroke="#d97706" strokeWidth={1.5} />
        <text x={chainX} y={chainY - 14} textAnchor="middle" fontSize={11} fontWeight={600} fill="#92400e">
          On-chain
        </text>
        <text x={chainX} y={chainY} textAnchor="middle" fontSize={9} fill="#b45309">
          AuditChain
        </text>
        <text x={chainX} y={chainY + 12} textAnchor="middle" fontSize={8} fill="#d97706">
          immutable audit
        </text>
        <text x={chainX} y={chainY + 24} textAnchor="middle" fontSize={8} fill="#d97706">
          trail
        </text>

        {/* Annotation: FedProx label */}
        <text x={aggX} y={aggY + 48} textAnchor="middle" fontSize={8} fill="#2563eb" fontStyle="italic">
          ↑ global model updates
        </text>

        {/* Legend */}
        <g transform="translate(10, 330)">
          <line x1={0} y1={6} x2={18} y2={6} stroke="#94a3b8" strokeDasharray="4 3" strokeWidth={1.2} />
          <text x={22} y={10} fontSize={9} fill="#64748b">PSI digest (no raw IP)</text>
          <line x1={130} y1={6} x2={148} y2={6} stroke="#2563eb" strokeWidth={1.2} />
          <text x={152} y={10} fontSize={9} fill="#64748b">Gradient update</text>
          <line x1={250} y1={6} x2={268} y2={6} stroke="#d97706" strokeWidth={1.5} />
          <text x={272} y={10} fontSize={9} fill="#64748b">Hash commitment</text>
        </g>
      </svg>
    </div>
  );
}
