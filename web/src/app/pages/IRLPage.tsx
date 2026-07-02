import { DeploymentDiagram } from "../components/diagrams/DeploymentDiagram";

const DIFFERENCES = [
  {
    aspect: "Organization boundary",
    simulated: "Three processes on the same machine; network calls are in-process stubs.",
    real: "Three independent institutions with separate infrastructure, legal agreements, and network perimeters.",
  },
  {
    aspect: "PSI exchange",
    simulated: "Bloom filter intersection computed locally; no actual network PSI protocol.",
    real: "Cryptographic PSI over a public channel — neither party learns the other's raw indicator set.",
  },
  {
    aspect: "Federated training",
    simulated: "Real Flower socket server + 3 org client subprocesses on one machine; FedProx over synchronous rounds.",
    real: "Gradient exchange over authenticated TLS between institutions; stragglers and dropout handled via timeout.",
  },
  {
    aspect: "On-chain audit",
    simulated: "Local Anvil dev chain (Foundry, chain 31337); SHA-256 model hashes committed to AuditChain, with an HMAC signed-log fallback.",
    real: "Mainnet or a consortium chain; gas costs, finality delays, and key management are real concerns.",
  },
  {
    aspect: "Attack data",
    simulated: "NF-ToN-IoT public NetFlow benchmark (v3 primary / v2 comparison), split across orgs by attack family.",
    real: "Live traffic from each organization's SIEM/IDS; label quality depends on each org's annotation process.",
  },
];

export function IRLPage() {
  return (
    <div style={{ fontFamily: "var(--font-sans)" }}>
      {/* Hero */}
      <section className="max-w-6xl mx-auto px-6 pt-20 pb-14 border-b border-border">
        <div className="max-w-3xl">
          <div className="flex items-center gap-3 mb-4">
            <span
              className="text-xs font-semibold px-3 py-1 rounded border border-amber-300 bg-amber-50 text-amber-800 uppercase tracking-wider"
            >
              Not yet built
            </span>
            <span className="text-xs text-muted-foreground">Planned for a future milestone</span>
          </div>
          <h1
            style={{
              fontFamily: "var(--font-serif)",
              color: "var(--ink)",
              fontSize: "2.25rem",
              fontWeight: 600,
              lineHeight: 1.25,
            }}
          >
            Cross-Organization Deployment
          </h1>
          <p className="mt-4 text-muted-foreground leading-relaxed max-w-2xl" style={{ fontSize: "1rem" }}>
            FedShield-CTI's current experiments simulate three organizations on shared
            infrastructure using public benchmark datasets. A real deployment would involve
            genuinely independent organizations, cryptographic PSI over public channels, and
            on-chain commitments with real economic cost and finality guarantees.
          </p>
        </div>
      </section>

      {/* Concept diagram */}
      <section className="max-w-6xl mx-auto px-6 py-14 border-b border-border">
        <h2
          className="mb-2"
          style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.5rem", fontWeight: 600 }}
        >
          Concept Architecture
        </h2>
        <p className="text-sm text-muted-foreground mb-8 max-w-2xl">
          The diagram below illustrates the planned cross-organization architecture. Arrows
          represent the flow of information — only hashed digests and encrypted gradient
          updates cross organizational boundaries.
        </p>
        <div className="border border-border rounded-lg bg-card p-6">
          <DeploymentDiagram />
          <p className="mt-4 text-xs text-muted-foreground italic text-center">
            Conceptual diagram only — no implementation exists. Not real deployment data.
          </p>
        </div>
      </section>

      {/* Sim vs Real comparison */}
      <section className="max-w-6xl mx-auto px-6 py-14 border-b border-border">
        <h2
          className="mb-6"
          style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.5rem", fontWeight: 600 }}
        >
          Simulation vs. Real Deployment
        </h2>
        <p className="text-sm text-muted-foreground mb-8 max-w-2xl">
          The table below maps each system component to its current simulated form and the
          changes required for a genuine cross-organization deployment.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left py-2 pr-6 text-xs font-semibold text-muted-foreground uppercase tracking-wider w-40">
                  Aspect
                </th>
                <th className="text-left py-2 pr-6 text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                  Current (simulated)
                </th>
                <th className="text-left py-2 text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                  Real deployment
                </th>
              </tr>
            </thead>
            <tbody>
              {DIFFERENCES.map((row, i) => (
                <tr key={i} className="border-b border-border last:border-0">
                  <td className="py-3 pr-6 font-medium text-foreground align-top">{row.aspect}</td>
                  <td className="py-3 pr-6 text-muted-foreground leading-relaxed align-top">{row.simulated}</td>
                  <td className="py-3 text-foreground leading-relaxed align-top">{row.real}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Open questions */}
      <section className="max-w-6xl mx-auto px-6 py-14 border-b border-border">
        <h2
          className="mb-6"
          style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.5rem", fontWeight: 600 }}
        >
          Open Research Questions for Real Deployment
        </h2>
        <ol className="list-decimal list-inside space-y-3 text-sm text-foreground max-w-2xl">
          {[
            "How do on-chain gas costs scale with the number of participating organizations and training rounds?",
            "What institutional governance structures are needed to establish PSI exchange agreements?",
            "How should stragglers and dropout organizations be handled in the federated protocol?",
            "Can the PSI corroboration mechanism extend to time-windowed threat intelligence feeds?",
            "What are the regulatory implications of gradient sharing under GDPR and sector-specific data laws?",
          ].map((q, i) => (
            <li key={i} className="leading-relaxed text-muted-foreground">
              <span className="text-foreground">{q}</span>
            </li>
          ))}
        </ol>
      </section>

      {/* Status callout */}
      <section className="max-w-6xl mx-auto px-6 py-14">
        <div
          className="border border-amber-200 bg-amber-50 rounded-lg p-6 max-w-2xl"
        >
          <p className="text-sm font-semibold text-amber-900 mb-2">
            Status: Concept only
          </p>
          <p className="text-sm text-amber-800 leading-relaxed">
            No cross-organization deployment has been built. This page describes the intended
            architecture for a future milestone. No dashboards, metrics, or operational data
            exist for this phase. All claims on this page are architectural descriptions,
            not experimental results.
          </p>
        </div>
      </section>
    </div>
  );
}
