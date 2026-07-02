import { useDataset } from "../context/DatasetContext";

export function DatasetToggle() {
  const { dataset, setDataset } = useDataset();

  return (
    <div
      className="flex items-center gap-1 rounded border border-border p-0.5"
      style={{ fontFamily: "var(--font-sans)" }}
      role="group"
      aria-label="Select dataset version"
    >
      <button
        onClick={() => setDataset("v3")}
        aria-pressed={dataset === "v3"}
        className="px-3 py-1 rounded text-sm transition-colors"
        style={{
          background: dataset === "v3" ? "var(--ds-v3)" : "transparent",
          color: dataset === "v3" ? "#ffffff" : "var(--muted-foreground)",
          fontWeight: dataset === "v3" ? 600 : 400,
        }}
      >
        v3
      </button>
      <button
        onClick={() => setDataset("v2")}
        aria-pressed={dataset === "v2"}
        className="px-3 py-1 rounded text-sm transition-colors"
        style={{
          background: dataset === "v2" ? "var(--ds-v2)" : "transparent",
          color: dataset === "v2" ? "#ffffff" : "var(--muted-foreground)",
          fontWeight: dataset === "v2" ? 600 : 400,
        }}
      >
        v2
      </button>
    </div>
  );
}
