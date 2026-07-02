import type { ReactNode } from "react";

interface Props {
  children: ReactNode;
}

export function MethodologyNote({ children }: Props) {
  return (
    <div
      className="border-l-2 border-border pl-4 py-1"
      style={{ fontFamily: "var(--font-sans)" }}
    >
      <p className="text-xs font-medium text-muted-foreground uppercase tracking-widest mb-1">
        Methodology
      </p>
      <p className="text-sm text-foreground leading-relaxed">{children}</p>
    </div>
  );
}
