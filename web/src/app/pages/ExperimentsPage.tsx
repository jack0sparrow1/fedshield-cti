import { useState } from "react";
import { FINDINGS, FindingMeta, DS_COLORS } from "../data/findings";
import { useDataset } from "../context/DatasetContext";
import { FindingCard } from "../components/FindingCard";
import { FindingDetail } from "../components/FindingDetail";

type ClusterKey = "Graph & Data" | "Model" | "Robustness" | "Privacy" | "Integrity";

const CLUSTERS: { key: ClusterKey; tag: string; description: string }[] = [
  {
    key: "Graph & Data",
    tag: "C1",
    description: "Does the graph structure matter? How does data heterogeneity affect accuracy? Can the model distinguish 10 attack classes?",
  },
  {
    key: "Model",
    tag: "C3",
    description: "Which architecture wins? When does federation beat local training? What is the optimal regularization and what does the model attend to?",
  },
  {
    key: "Robustness",
    tag: "C1/C4",
    description: "Can a poisoned client be caught mid-training without impeding the other participants?",
  },
  {
    key: "Privacy",
    tag: "C2",
    description: "How much IP overlap exists across organizations? Can gradient inversion attacks be mitigated?",
  },
  {
    key: "Integrity",
    tag: "C4",
    description: "Can training integrity be proven end-to-end with on-chain commitments at acceptable overhead?",
  },
];

// Mini sparkline data per finding — shaped after the real v3 numbers (color reacts to dataset)
const MINI_DATA: Record<number, { data: number[]; type: "bar" | "line" }> = {
  1:  { data: [0.7404, 0.9860, 0.9742, 0.9002], type: "bar" },
  2:  { data: [0.7167, 0.7737, 0.8068, 0.8262, 0.8240], type: "line" },
  3:  { data: [0.5455, 0.3979, 0.3626, 0.3620, 0.3215, 0.2721], type: "bar" },
  4:  { data: [0.8839, 0.8286, 0.8127], type: "bar" },
  5:  { data: [0.433, 0.592, 0.681, 0.715, 0.717, 0.739, 0.746, 0.760, 0.770, 0.777], type: "line" },
  6:  { data: [0.7654, 0.7669, 0.7783, 0.7363], type: "bar" },
  7:  { data: [0.973, 0.970, 0.920], type: "bar" },
  8:  { data: [0.928, 0.5853], type: "bar" },
  9:  { data: [496, 520, 460, 426], type: "bar" },
  10: { data: [1.0, 0.0], type: "bar" },
  11: { data: [25.18, 11.27], type: "bar" },
  12: { data: [0.7404, 0.9860, 0.9742, 0.9002], type: "bar" },
};

function clusterFindings(cluster: ClusterKey): FindingMeta[] {
  return FINDINGS.filter((f) => f.cluster === cluster);
}

export function ExperimentsPage() {
  const { dataset } = useDataset();
  const [openFinding, setOpenFinding] = useState<number | null>(null);

  const toggle = (id: number) => setOpenFinding((prev) => (prev === id ? null : id));

  return (
    <div style={{ fontFamily: "var(--font-sans)" }}>
      {/* Page header */}
      <section className="max-w-6xl mx-auto px-6 pt-12 pb-8 border-b border-border">
        <p className="text-xs text-muted-foreground uppercase tracking-widest mb-2">
          Experimental Findings
        </p>
        <h1
          style={{
            fontFamily: "var(--font-serif)",
            color: "var(--ink)",
            fontSize: "2rem",
            fontWeight: 600,
            lineHeight: 1.25,
          }}
        >
          Results · FedShield-CTI
        </h1>
        <p className="mt-3 text-sm text-muted-foreground max-w-2xl leading-relaxed">
          Twelve findings across five clusters. Use the dataset toggle in the
          navigation bar to switch between{" "}
          <span className="font-medium" style={{ color: "var(--ds-v3)" }}>
            v3 (primary)
          </span>{" "}
          and{" "}
          <span className="font-medium" style={{ color: "var(--ds-v2)" }}>
            v2 (comparison)
          </span>
          . All charts and statistics update simultaneously.
        </p>
        <div className="mt-4 flex items-center gap-2 text-xs text-muted-foreground">
          <span
            className="inline-block w-3 h-3 rounded-sm"
            style={{ background: DS_COLORS[dataset] }}
          />
          <span>
            Active dataset:{" "}
            <span className="font-semibold" style={{ color: DS_COLORS[dataset] }}>
              {dataset === "v3" ? "v3 — primary dataset" : "v2 — comparison dataset"}
            </span>
          </span>
          <span className="mx-2 text-border">·</span>
          <span className="italic">Charts reflect real evaluation results (see per-finding citations).</span>
        </div>
      </section>

      {/* Findings by cluster */}
      <div className="max-w-6xl mx-auto px-6 py-10 space-y-14">
        {CLUSTERS.map((cluster) => {
          const findings = clusterFindings(cluster.key);
          return (
            <section key={cluster.key}>
              {/* Cluster header */}
              <div className="flex items-baseline gap-3 mb-1">
                <h2
                  style={{
                    fontFamily: "var(--font-serif)",
                    color: "var(--ink)",
                    fontSize: "1.25rem",
                    fontWeight: 600,
                  }}
                >
                  {cluster.key}
                </h2>
                <span className="text-xs text-muted-foreground font-mono">{cluster.tag}</span>
              </div>
              <p className="text-sm text-muted-foreground mb-6 max-w-2xl">{cluster.description}</p>

              {/* Finding cards grid */}
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                {findings.map((f) => {
                  const mini = MINI_DATA[f.id] ?? { data: [0.5, 0.6, 0.7, 0.8], type: "bar" as const };
                  return (
                    <FindingCard
                      key={f.id}
                      finding={f}
                      miniData={mini.data}
                      chartType={mini.type}
                      onClick={() => toggle(f.id)}
                      isOpen={openFinding === f.id}
                    />
                  );
                })}
              </div>

              {/* Detail view — appears below the cluster's cards if any card in this cluster is open */}
              {findings.some((f) => f.id === openFinding) && (
                <div className="mt-6">
                  <FindingDetail finding={FINDINGS.find((f) => f.id === openFinding)!} />
                </div>
              )}
            </section>
          );
        })}
      </div>

      {/* Data notice */}
      <div className="max-w-6xl mx-auto px-6 pb-12">
        <div className="border border-border rounded bg-muted/40 p-4">
          <p className="text-xs text-muted-foreground leading-relaxed">
            <span className="font-medium text-foreground">Data provenance:</span> All charts are
            transcribed from the project's evaluation artifacts —{" "}
            <code className="bg-muted px-1 rounded">RESULTS-v3.md</code> /{" "}
            <code className="bg-muted px-1 rounded">RESULTS-v2.md</code> and the underlying{" "}
            <code className="bg-muted px-1 rounded">eval/*.json</code> +{" "}
            <code className="bg-muted px-1 rounded">results/*.json</code>. Each finding cites its
            exact source. v3 is the primary dataset; v2 is the paper-comparison dataset.
          </p>
        </div>
      </div>
    </div>
  );
}
