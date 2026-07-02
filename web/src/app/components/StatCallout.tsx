interface Props {
  value: string;
  unit?: string;
  label: string;
  accent?: boolean;
}

export function StatCallout({ value, unit, label, accent = false }: Props) {
  return (
    <div
      className="flex flex-col gap-1 p-4 border border-border rounded bg-card"
      style={{ fontFamily: "var(--font-sans)" }}
    >
      <div className="flex items-baseline gap-1">
        <span
          className="text-3xl"
          style={{
            fontVariantNumeric: "tabular-nums",
            fontWeight: 600,
            color: accent ? "var(--ds-v3)" : "var(--ink)",
            fontFamily: "var(--font-sans)",
          }}
        >
          {value}
        </span>
        {unit && (
          <span className="text-sm text-muted-foreground">{unit}</span>
        )}
      </div>
      <p className="text-sm text-muted-foreground leading-snug">{label}</p>
    </div>
  );
}
