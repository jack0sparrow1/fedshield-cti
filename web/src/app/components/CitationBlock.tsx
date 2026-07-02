interface Props {
  source: string;
}

export function CitationBlock({ source }: Props) {
  return (
    <div
      className="flex items-start gap-2 mt-2"
      style={{ fontFamily: "var(--font-sans)" }}
    >
      <span className="text-xs font-medium text-muted-foreground uppercase tracking-widest mt-0.5 shrink-0">
        Source
      </span>
      <code className="text-xs text-muted-foreground break-all bg-muted px-1.5 py-0.5 rounded">
        {source}
      </code>
    </div>
  );
}
