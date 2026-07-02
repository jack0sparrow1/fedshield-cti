import type { ReactNode } from "react";

interface Props {
  number?: string;
  children: ReactNode;
  placeholder?: boolean;
}

export function FigureCaption({ number, children, placeholder = false }: Props) {
  return (
    <figcaption
      className="mt-2 text-xs text-muted-foreground leading-relaxed"
      style={{ fontFamily: "var(--font-sans)" }}
    >
      {number && (
        <span className="font-medium text-foreground">Figure {number}. </span>
      )}
      {children}
      {placeholder && (
        <span className="ml-1 italic opacity-70">
          [Placeholder data — not real FedShield-CTI results]
        </span>
      )}
    </figcaption>
  );
}
