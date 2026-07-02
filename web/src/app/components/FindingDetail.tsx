import { FindingMeta, DS_COLORS, NEUTRAL_COLOR, NEUTRAL_LIGHT } from "../data/findings";
import { useDataset } from "../context/DatasetContext";
import { DatasetKey } from "../context/DatasetContext";
import { ContributionBadge } from "./ContributionBadge";
import { StatCallout } from "./StatCallout";
import { MethodologyNote } from "./MethodologyNote";
import { CitationBlock } from "./CitationBlock";
import { FigureCaption } from "./FigureCaption";
import { GroupedBarChart } from "./charts/GroupedBarChart";
import { MultiLineChart } from "./charts/MultiLineChart";
import { HorizontalBarChart } from "./charts/HorizontalBarChart";
import { AuditFlowDiagram } from "./charts/AuditFlowDiagram";
import {
  f1_gnn_vs_mlp, f1_stats,
  f2_dirichlet, f2_stats,
  f3_perclass, f3_uplift, f3_focal_delta, f3_stats,
  f4_backbone, f4_depth, f4_stats,
  f5_trajectory, f5_stats,
  f6_mu, f6_stats,
  f7_alerts, f7_stats,
  f8_impact, f8_stats,
  f9_intersection, f9_corroboration, f9_stats,
  f10_dlg, f10_stats,
  f11_latency, f11_stats,
  f12_detector, f12_stats,
} from "../data/findings";

interface Props {
  finding: FindingMeta;
}

export function FindingDetail({ finding }: Props) {
  const { dataset } = useDataset();
  const color = DS_COLORS[dataset];

  return (
    <div
      className="border border-border rounded-lg bg-card p-6 space-y-6"
      style={{ fontFamily: "var(--font-sans)" }}
      id={`finding-detail-${finding.id}`}
    >
      {/* Header */}
      <div className="flex flex-col gap-2 pb-4 border-b border-border">
        <div className="flex items-center gap-2">
          <span className="text-xs text-muted-foreground" style={{ fontVariantNumeric: "tabular-nums" }}>
            Finding {String(finding.id).padStart(2, "0")}
          </span>
          <ContributionBadge tag={finding.tag} />
        </div>
        <h2
          className="leading-tight"
          style={{ fontFamily: "var(--font-serif)", color: "var(--ink)", fontSize: "1.35rem", fontWeight: 600 }}
        >
          {finding.question}
        </h2>
        <p className="text-sm text-muted-foreground leading-relaxed max-w-2xl">
          {finding.claim[dataset]}
        </p>
      </div>

      {/* Finding-specific content */}
      <FindingContent id={finding.id} dataset={dataset} color={color} />

      {/* Methodology + Citation */}
      <div className="space-y-3 pt-4 border-t border-border">
        <MethodologyNote>{finding.methodology}</MethodologyNote>
        <CitationBlock source={finding.citation[dataset]} />
      </div>
    </div>
  );
}

function FindingContent({ id, dataset, color }: { id: number; dataset: DatasetKey; color: string }) {
  switch (id) {
    case 1: {
      const data = f1_gnn_vs_mlp[dataset];
      const stats = f1_stats[dataset];
      const helps = dataset === "v3";
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.gnnMean} label="GNN macro-F1" accent />
            <StatCallout value={stats.mlpMean} label="MLP macro-F1 (no graph)" />
            <StatCallout value={stats.delta} label={helps ? "Graph helps (Δ macro-F1)" : "Graph does NOT help (Δ)"} accent={helps} />
          </div>
          <figure>
            <GroupedBarChart
              data={data}
              categoryKey="name"
              series={[
                { key: "gnn", label: "GNN (graph structure)", color },
                { key: "mlp", label: "MLP (no graph)", color: NEUTRAL_COLOR },
              ]}
              yDomain={[0.5, 1.0]}
              yLabel="Macro-F1"
            />
            <FigureCaption number="1.1">
              GNN vs MLP macro-F1 per organization and overall. {helps
                ? "Graph structure helps most on the hard Org A (+0.155)."
                : "On v2 the MLP matches or beats the GAT — flows are near-linearly separable."}
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 2: {
      const data = f2_dirichlet[dataset];
      const stats = f2_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.worst} label="Worst-case (most skewed)" />
            <StatCallout value={stats.best} label="Best (most IID)" accent />
            <StatCallout value={stats.trend} label="Trend" />
          </div>
          <figure>
            <MultiLineChart
              data={data}
              xKey="alpha"
              series={[{ key: "globalF1", label: "Federated global F1 (µ=0.01)", color }]}
              yDomain={[0.65, 0.9]}
              yLabel="Global F1"
            />
            <FigureCaption number="2.1">
              Federated global F1 across five Dirichlet non-IID severity levels. Lower α = more skewed org data.
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 3: {
      const perclass = f3_perclass[dataset];
      const uplift = f3_uplift[dataset];
      const focal = f3_focal_delta[dataset];
      const stats = f3_stats[dataset];
      const upliftHasNeg = uplift.some((d) => d.value < 0);
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.bestLocal} label="Best-local macro-F1" />
            <StatCallout value={stats.federated} label="Federated macro-F1" accent />
            <StatCallout value={stats.uplift} label="Macro uplift from federation" accent />
          </div>
          <figure>
            <HorizontalBarChart
              data={perclass.map((d) => ({ label: `${d.label} (n=${d.support.toLocaleString()})`, value: d.f1 }))}
              color={color}
              xDomain={[0, 1]}
              xLabel="Federated per-class F1 (weighted-CE typer)"
              valueLabel="F1"
              height={300}
            />
            <FigureCaption number="3.1">
              Per-attack F1 of the federated 10-class typer, with pooled-test support. The two ~100-row rare classes (mitm, ransomware) are the noisy tail.
            </FigureCaption>
          </figure>
          <figure>
            <HorizontalBarChart
              data={uplift}
              color={color}
              xDomain={upliftHasNeg ? [-0.4, 0.7] : [0, 0.6]}
              xLabel="Per-class F1 uplift (federated − best-local)"
              valueLabel="ΔF1"
              height={300}
            />
            <FigureCaption number="3.2">
              Per-class F1 uplift from federating the typer. {upliftHasNeg
                ? "Most classes gain (password +0.61); the two tiniest v2 classes (backdoor, mitm) regress."
                : "Every class gains; password gains most (+0.55)."}
            </FigureCaption>
          </figure>
          <figure>
            <HorizontalBarChart
              data={focal}
              color={NEUTRAL_COLOR}
              xDomain={[-0.65, 0.35]}
              xLabel="Class-balanced focal − weighted-CE ΔF1"
              valueLabel="ΔF1"
              height={300}
            />
            <FigureCaption number="3.3">
              Why focal loss was rejected: net macro {stats.focal}. {dataset === "v3"
                ? "Focal helps rare classes (ddos +0.23, ransomware +0.18) but collapses scanning (-0.57)."
                : "No class shows a decisive win; weighted CE is retained."}
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 4: {
      const backbone = f4_backbone[dataset];
      const depth = f4_depth[dataset];
      const stats = f4_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.winner} label={`Winning backbone (${dataset})`} accent />
            <StatCallout value={stats.winnerF1} label="Best mean test F1" accent />
            <StatCallout value="2 layers" label="Optimal depth (both datasets)" />
          </div>
          <figure>
            <GroupedBarChart
              data={backbone}
              categoryKey="name"
              series={[{ key: "f1", label: "Mean test F1 (5 seeds)", color }]}
              yDomain={[0.75, 1.0]}
              yLabel="Mean test F1"
            />
            <FigureCaption number="4.1">
              Backbone comparison (mean over 5 seeds). Ranking is dataset-dependent — {dataset === "v3" ? "GCN > R-GAT > SAGE on v3." : "SAGE > GCN > R-GAT on v2."}
            </FigureCaption>
          </figure>
          <figure>
            <GroupedBarChart
              data={depth}
              categoryKey="depth"
              series={[{ key: "f1", label: "R-GAT macro-F1", color: NEUTRAL_COLOR }]}
              yDomain={[0.7, 1.0]}
              yLabel="Macro-F1"
            />
            <FigureCaption number="4.2">
              R-GAT layer-depth sweep: 2-layer is optimal; 3-layer oversmooths (embedding variance collapses) at ~1.6× the parameters.
            </FigureCaption>
          </figure>
          <p className="text-xs text-muted-foreground italic">{stats.note}</p>
        </div>
      );
    }
    case 5: {
      const data = f5_trajectory[dataset];
      const stats = f5_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.finalGlobal} label="Final global F1 (round 20)" accent />
            <StatCallout value={stats.orgA} label="Org A (bottleneck)" />
            <StatCallout value={stats.orgBC} label="Org B / Org C (final)" />
          </div>
          <figure>
            <MultiLineChart
              data={data}
              xKey="round"
              series={[
                { key: "global", label: "Global (aggregate)", color },
                { key: "orgA", label: "Org A", color: "#ef4444", dashed: true },
                { key: "orgB", label: "Org B", color: NEUTRAL_COLOR },
                { key: "orgC", label: "Org C", color: NEUTRAL_LIGHT },
              ]}
              yDomain={[0.2, 1.0]}
              xLabel="Federated round"
              yLabel="F1"
            />
            <FigureCaption number="5.1">
              20-round production FedProx trajectory. Org A (hard, benign-dominated on v3) is the persistent bottleneck; Orgs B/C plateau above 0.90.
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 6: {
      const data = f6_mu[dataset];
      const stats = f6_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={`µ=${stats.optMu}`} label="Optimal proximal term" accent />
            <StatCallout value={stats.optF1} label="Global F1 at optimal µ" accent />
            <StatCallout value={dataset === "v3" ? "0.1 (v3)" : "1.0 (v2)"} label="Flips across datasets" />
          </div>
          <figure>
            <GroupedBarChart
              data={data}
              categoryKey="mu"
              series={[
                { key: "f1", label: "Final global F1", color },
                { key: "orgA", label: "Org A F1", color: NEUTRAL_COLOR },
              ]}
              yDomain={[0.4, 0.9]}
              yLabel="F1"
            />
            <FigureCaption number="6.1">
              Final-round global F1 and Org A F1 across the FedProx µ sweep. {stats.note}
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 7: {
      const alerts = f7_alerts[dataset];
      const stats = f7_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <StatCallout value={stats.specialty} label="Org A specialty" accent />
            <StatCallout value={stats.flagged} label="Flagged flows" />
          </div>
          <div className="space-y-3">
            {alerts.map((a, i) => (
              <div key={i} className="border border-border rounded-lg bg-muted/30 p-4">
                <div className="flex items-center justify-between gap-2 mb-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="text-xs font-semibold px-2 py-0.5 rounded uppercase tracking-wide"
                      style={{ background: color, color: "#fff" }}
                    >
                      {a.attack}
                    </span>
                    <span className="text-xs text-muted-foreground" style={{ fontVariantNumeric: "tabular-nums" }}>
                      {a.ip}
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-muted-foreground">conf {a.conf}</span>
                    <span className="text-xs font-semibold px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 border border-emerald-200">
                      {a.verdict}
                    </span>
                  </div>
                </div>
                <p className="text-sm text-foreground leading-relaxed">
                  <span className="text-muted-foreground">Top explanation: </span>
                  {a.explanation}
                </p>
              </div>
            ))}
          </div>
          <p className="text-xs text-muted-foreground italic border-l-2 pl-3" style={{ borderColor: color }}>
            {stats.keyFinding}
          </p>
          <FigureCaption number="7.1">
            GNNExplainer edge-mask alerts on Org A high-confidence detections (Figure 3). Attention edge-masks double as the explanation mechanism — why R-GAT is retained as production (Finding 4).
          </FigureCaption>
        </div>
      );
    }
    case 8: {
      const data = f8_impact[dataset];
      const stats = f8_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.integrity} label="C4 integrity verified" accent />
            <StatCallout value={stats.detection} label="Byzantine detection" />
            <StatCallout value={stats.impact} label="Attack impact" />
          </div>
          <figure>
            <GroupedBarChart
              data={data}
              categoryKey="org"
              series={[
                { key: "clean", label: "Clean training", color: NEUTRAL_COLOR },
                { key: "attacked", label: "Under label-flip attack", color },
              ]}
              yDomain={[0, 1.0]}
              yLabel="Pooled / per-org F1"
              height={300}
            />
            <FigureCaption number="8.1">
              F1 under a 1-of-3 label-flipping attacker (Org B). Integrity is provable but the attack is NOT flagged — C4 commits only the aggregate hash.
            </FigureCaption>
          </figure>
          <p className="text-xs text-muted-foreground italic border-l-2 pl-3" style={{ borderColor: "#ef4444" }}>
            Proposed cosine-distance monitor (C4-v2): {stats.monitor}. C4 guarantees integrity, not Byzantine detection.
          </p>
        </div>
      );
    }
    case 9: {
      const intersection = f9_intersection[dataset];
      const corrob = f9_corroboration[dataset];
      const stats = f9_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.sharedAll} label="Shared by all 3 orgs" accent />
            <StatCallout value={stats.corrob} label="1-bit corroboration effect" />
            <StatCallout value={stats.payload} label="Realizable via subgraph extension" accent />
          </div>
          <figure>
            <HorizontalBarChart
              data={intersection.map((d) => ({ label: d.pair, value: d.shared }))}
              color={color}
              xDomain={[0, dataset === "v3" ? 600 : 450]}
              xLabel="Shared IP identities (Bloom-filter PSI)"
              valueLabel="Shared IPs"
              valueDigits={0}
              height={180}
            />
            <FigureCaption number="9.1">
              Real cross-org IP overlap discovered by PSI — with zero raw-IP disclosure.
            </FigureCaption>
          </figure>
          <figure>
            <GroupedBarChart
              data={corrob}
              categoryKey="org"
              series={[
                { key: "without", label: "Without PSI", color: NEUTRAL_COLOR },
                { key: "with", label: "With PSI corroboration", color },
              ]}
              yDomain={[0, 1.0]}
              yLabel="F1"
            />
            <FigureCaption number="9.2">
              F1 with vs without the 1-bit corroboration feature — near-identical. PSI is corroboration, not a direct F1 uplift.
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 10: {
      const data = f10_dlg[dataset];
      const stats = f10_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.baseline} label="Raw gradients" />
            <StatCallout value={stats.defended} label="After SecAgg+" accent />
            <StatCallout value={stats.cosine} label="Recovered-gradient correlation" />
          </div>
          <figure>
            <HorizontalBarChart
              data={data.map((d) => ({ label: d.scenario, value: d.recon }))}
              color={color}
              xDomain={[0, 1]}
              xLabel="Reconstruction success (1 = fully leaked, 0 = private)"
              valueLabel="Recon rate"
              valueDigits={2}
              height={140}
            />
            <FigureCaption number="10.1">
              Deep Leakage from Gradients: unprotected gradients leak raw traffic 100% of the time; SecAgg+ masking drops it to 0% (no DP noise needed).
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 11: {
      const stats = f11_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.rounds} label="Rounds committed + verified" accent />
            <StatCallout value={stats.tamper} label="Tamper test" />
            <StatCallout value={stats.verifyLatency} label="Verify latency (host->WSL2)" />
          </div>
          <figure>
            <AuditFlowDiagram
              latencyData={[
                { operation: "On-chain commit", latencyMs: 25.18 },
                { operation: "On-chain verify", latencyMs: 11.27 },
                { operation: "E2E verify", latencyMs: dataset === "v3" ? 147 : 143 },
              ]}
              accentColor={color}
            />
            <FigureCaption number="11.1">
              End-to-end audit pipeline: SHA-256 model hash committed to the AuditChain contract each round (blockchain-primary), re-verified on-chain.
            </FigureCaption>
          </figure>
          <figure>
            <GroupedBarChart
              data={f11_latency}
              categoryKey="op"
              series={[
                { key: "blockchain", label: "Blockchain (chosen)", color },
                { key: "signedlog", label: "Signed-log (HMAC fallback)", color: NEUTRAL_COLOR },
              ]}
              yLabel="Latency (ms)"
            />
            <FigureCaption number="11.2">
              Backend latency benchmark (native WSL, dataset-independent). Blockchain is ~210× slower to commit than the HMAC signed-log but negligible vs a federated round — chosen for decentralized, independently verifiable records.
            </FigureCaption>
          </figure>
        </div>
      );
    }
    case 12: {
      const data = f12_detector[dataset];
      const stats = f12_stats[dataset];
      return (
        <div className="space-y-4">
          <div className="grid grid-cols-3 gap-3">
            <StatCallout value={stats.macroF1} label="Macro F1 (binary detector)" accent />
            <StatCallout value={stats.orgA} label="Org A (the tell)" />
            <StatCallout value={dataset === "v3" ? "hard" : "easy"} label="Org A difficulty" />
          </div>
          <figure>
            <GroupedBarChart
              data={data}
              categoryKey="org"
              series={[
                { key: "f1", label: "F1", color },
                { key: "precision", label: "Precision", color: NEUTRAL_COLOR },
                { key: "recall", label: "Recall", color: NEUTRAL_LIGHT },
                { key: "auc", label: "AUC-ROC", color: "#94a3b8" },
              ]}
              yDomain={[0.5, 1.0]}
              yLabel="Score"
              height={300}
            />
            <FigureCaption number="12.1">
              Per-org binary detector quality (F1 / precision / recall / AUC). {dataset === "v3"
                ? "Org A's precision-recall gap (0.59 vs 0.98) is the signature of the hard, benign-dominated org."
                : "All orgs are balanced and high on v2."}
            </FigureCaption>
          </figure>
          <p className="text-xs text-muted-foreground italic border-l-2 pl-3" style={{ borderColor: color }}>
            {stats.note}
          </p>
        </div>
      );
    }
    default:
      return <p className="text-sm text-muted-foreground">Detail view not available.</p>;
  }
}
