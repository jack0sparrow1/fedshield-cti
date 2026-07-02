import { Link } from "react-router";

const CONTRIBUTIONS = [
  {
    id: "C1",
    title: "Graph-Based Learning & Robustness",
    description:
      "A typed GNN encoder represents network flows over a heterogeneous CTI graph, exploiting structural relationships between correlated events. Includes a Byzantine red-team that quantifies label-flip damage and the limits of hash-based integrity.",
    color: "bg-violet-50 border-violet-200",
    badge: "C1",
    badgeColor: "bg-violet-100 text-violet-800",
  },
  {
    id: "C2",
    title: "Privacy-Preserving Collaboration",
    description:
      "Private Set Intersection (PSI) enables organizations to discover shared threat indicators without disclosing raw IP addresses. Secure aggregation prevents gradient-inversion attacks.",
    color: "bg-emerald-50 border-emerald-200",
    badge: "C2",
    badgeColor: "bg-emerald-100 text-emerald-800",
  },
  {
    id: "C3",
    title: "Federated Model Optimization",
    description:
      "FedProx with proximal regularization mitigates non-IID data heterogeneity across organizations. Ablation over backbone architectures and regularization intensity.",
    color: "bg-sky-50 border-sky-200",
    badge: "C3",
    badgeColor: "bg-sky-100 text-sky-800",
  },
  {
    id: "C4",
    title: "Integrity & Auditability",
    description:
      "Each round's SHA-256 model hash is committed to an on-chain AuditChain contract (blockchain-primary), with an HMAC signed-log mirror as fallback. Any party can re-verify a round post-hoc; tampering flips verification to false.",
    color: "bg-amber-50 border-amber-200",
    badge: "C4",
    badgeColor: "bg-amber-100 text-amber-800",
  },
];

const HIGHLIGHTS = [
  { stat: "+0.070", label: "Macro-F1 from graph structure vs MLP (v3; -0.008 on v2)" },
  { stat: "0.777", label: "Global F1 after 20-round FedProx (v3 production)" },
  { stat: "100% → 0%", label: "Gradient-inversion reconstruction, defeated by SecAgg+" },
  { stat: "20 / 20", label: "Training rounds committed + verified on-chain" },
];

export function LandingPage() {
  return (
    <div style={{ fontFamily: "var(--font-sans)" }}>
      {/* Hero */}
      <section className="max-w-6xl mx-auto px-6 pt-20 pb-16 border-b border-border">
        <div className="max-w-3xl">
          <p className="text-xs font-medium text-muted-foreground tracking-widest uppercase mb-4">
            Research Companion · ICDCN 2027 (target)
          </p>
          <h1
            style={{
              fontFamily: "var(--font-serif)",
              color: "var(--ink)",
              fontSize: "2.75rem",
              fontWeight: 600,
              lineHeight: 1.2,
              letterSpacing: "-0.01em",
            }}
          >
            FedShield-CTI
          </h1>
          <p
            className="mt-3 text-muted-foreground leading-relaxed max-w-2xl"
            style={{ fontSize: "1.05rem" }}
          >
            A federated cyber threat intelligence framework combining graph neural networks,
            privacy-preserving collaboration, and on-chain audit trails for multi-organization
            intrusion detection.
          </p>
          <div className="mt-8 flex items-center gap-4 flex-wrap">
            <Link
              to="/experiments"
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded text-sm font-medium text-white transition-opacity hover:opacity-90"
              style={{ background: "var(--ink)" }}
            >
              View Experimental Findings →
            </Link>
            <Link
              to="/irl"
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded text-sm font-medium border border-border text-foreground transition-colors hover:border-slate-400"
            >
              Real-World Deployment ↗
            </Link>
          </div>
        </div>
      </section>

      {/* Contributions */}
      <section className="max-w-6xl mx-auto px-6 py-16 border-b border-border">
        <h2
          className="mb-8"
          style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.5rem", fontWeight: 600 }}
        >
          Four Contributions
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {CONTRIBUTIONS.map((c) => (
            <div
              key={c.id}
              className={`border rounded-lg p-5 flex flex-col gap-3 ${c.color}`}
            >
              <span className={`text-xs font-semibold px-2 py-0.5 rounded self-start ${c.badgeColor}`}>
                {c.badge}
              </span>
              <h3
                className="leading-snug"
                style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "0.95rem", fontWeight: 600 }}
              >
                {c.title}
              </h3>
              <p className="text-xs text-muted-foreground leading-relaxed">{c.description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* System overview */}
      <section className="max-w-6xl mx-auto px-6 py-16 border-b border-border">
        <h2
          className="mb-6"
          style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.5rem", fontWeight: 600 }}
        >
          System Overview
        </h2>
        <p className="text-sm text-muted-foreground mb-8 max-w-2xl">
          FedShield-CTI operates across three simulated organizations. Each trains a local GNN
          on network traffic graphs, exchanges only PSI digests and gradient updates (never raw
          data), and commits a per-round SHA-256 model hash to an on-chain audit ledger (with a
          signed-log fallback).
        </p>
        <div className="overflow-x-auto">
          <svg
            width={680}
            height={180}
            viewBox="0 0 680 180"
            aria-label="System overview: three organizations feed into a federated aggregator, which writes to an audit ledger"
            style={{ display: "block", fontFamily: "var(--font-sans)" }}
          >
            <defs>
              <marker id="lp-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <path d="M0,0 L0,6 L6,3 z" fill="#94a3b8" />
              </marker>
              <marker id="lp-arrow-blue" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <path d="M0,0 L0,6 L6,3 z" fill="#2563eb" />
              </marker>
              <marker id="lp-arrow-amber" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <path d="M0,0 L0,6 L6,3 z" fill="#d97706" />
              </marker>
            </defs>

            {/* Orgs */}
            {[40, 110, 30].map((y, i) => (
              <g key={i}>
                <rect x={20} y={y + (i === 2 ? 70 : 0)} width={100} height={40} rx={4} fill="#f8fafc" stroke="#cbd5e1" strokeWidth={1.5} />
                <text x={70} y={(i === 2 ? 70 : 0) + y + 16} textAnchor="middle" fontSize={10} fontWeight={600} fill="#1a1a2e">
                  Organization {["A", "B", "C"][i]}
                </text>
                <text x={70} y={(i === 2 ? 70 : 0) + y + 29} textAnchor="middle" fontSize={8.5} fill="#64748b">
                  Local GNN + traffic graph
                </text>
                <line
                  x1={120}
                  y1={(i === 2 ? 70 : 0) + y + 20}
                  x2={238}
                  y2={90}
                  stroke="#94a3b8"
                  strokeWidth={1}
                  strokeDasharray="3 2"
                  markerEnd="url(#lp-arrow)"
                />
              </g>
            ))}

            {/* Aggregator */}
            <rect x={238} y={58} width={116} height={64} rx={5} fill="#eff6ff" stroke="#2563eb" strokeWidth={1.5} />
            <text x={296} y={78} textAnchor="middle" fontSize={11} fontWeight={600} fill="#1d4ed8">FedProx</text>
            <text x={296} y={92} textAnchor="middle" fontSize={9} fill="#3b82f6">Aggregator</text>
            <text x={296} y={106} textAnchor="middle" fontSize={8.5} fill="#93c5fd">SecAgg + PSI</text>

            {/* Aggregator → audit */}
            <line x1={354} y1={90} x2={440} y2={90} stroke="#d97706" strokeWidth={1.5} markerEnd="url(#lp-arrow-amber)" />
            <text x={397} y={82} textAnchor="middle" fontSize={8.5} fill="#d97706">hash commit</text>

            {/* Audit ledger */}
            <rect x={440} y={58} width={110} height={64} rx={5} fill="#fffbeb" stroke="#d97706" strokeWidth={1.5} />
            <text x={495} y={78} textAnchor="middle" fontSize={11} fontWeight={600} fill="#92400e">On-chain</text>
            <text x={495} y={92} textAnchor="middle" fontSize={9} fill="#b45309">AuditChain</text>
            <text x={495} y={106} textAnchor="middle" fontSize={8.5} fill="#d97706">verifyRound</text>

            {/* Updated model back */}
            <path d="M354,98 Q410,140 600,140 Q630,140 630,90 L560,90" stroke="#2563eb" strokeWidth={1} strokeDasharray="3 2" fill="none" markerEnd="url(#lp-arrow-blue)" opacity={0.4} />

            {/* Legend */}
            <line x1={20} y1={168} x2={40} y2={168} stroke="#94a3b8" strokeDasharray="3 2" strokeWidth={1} />
            <text x={44} y={172} fontSize={8.5} fill="#64748b">Gradient / PSI digest</text>
            <line x1={160} y1={168} x2={180} y2={168} stroke="#d97706" strokeWidth={1.5} />
            <text x={184} y={172} fontSize={8.5} fill="#64748b">Hash commitment</text>
            <line x1={290} y1={168} x2={310} y2={168} stroke="#2563eb" strokeDasharray="3 2" strokeWidth={1} opacity={0.6} />
            <text x={314} y={172} fontSize={8.5} fill="#64748b">Updated model</text>
          </svg>
        </div>
      </section>

      {/* Research highlights */}
      <section className="max-w-6xl mx-auto px-6 py-16 border-b border-border">
        <h2
          className="mb-8"
          style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.5rem", fontWeight: 600 }}
        >
          Research Highlights
        </h2>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          {HIGHLIGHTS.map((h) => (
            <div key={h.stat} className="flex flex-col gap-1 p-4 border border-border rounded bg-card">
              <span
                className="text-2xl"
                style={{
                  fontFamily: "var(--font-sans)",
                  fontVariantNumeric: "tabular-nums",
                  fontWeight: 600,
                  color: "var(--ink)",
                }}
              >
                {h.stat}
              </span>
              <p className="text-xs text-muted-foreground leading-snug">{h.label}</p>
            </div>
          ))}
        </div>
        <p className="mt-4 text-xs text-muted-foreground italic">
          Figures are real evaluation results (v3 primary). See the Experiments page for full
          per-finding charts and source citations.
        </p>
      </section>

      {/* CTA */}
      <section className="max-w-6xl mx-auto px-6 py-16">
        <div className="flex flex-col sm:flex-row gap-6 items-start">
          <div className="flex-1 border border-border rounded-lg p-6">
            <h3
              className="mb-2"
              style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.1rem", fontWeight: 600 }}
            >
              Experimental Findings
            </h3>
            <p className="text-sm text-muted-foreground mb-4 leading-relaxed">
              Twelve findings across five clusters — graph & data, model, robustness, privacy,
              and integrity — each backed by interactive charts and source citations.
            </p>
            <Link
              to="/experiments"
              className="text-sm font-medium"
              style={{ color: "var(--ds-v3)", textDecoration: "none" }}
            >
              Explore findings →
            </Link>
          </div>
          <div className="flex-1 border border-border rounded-lg p-6">
            <h3
              className="mb-2"
              style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.1rem", fontWeight: 600 }}
            >
              Real-World Deployment
            </h3>
            <p className="text-sm text-muted-foreground mb-4 leading-relaxed">
              The cross-organization deployment architecture — with genuine PSI, on-chain
              commitments, and no simulated org boundaries — is planned for a future milestone.
            </p>
            <Link
              to="/irl"
              className="text-sm font-medium"
              style={{ color: "var(--ds-v2)", textDecoration: "none" }}
            >
              See the concept →
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
