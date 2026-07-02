import { Link, useLocation } from "react-router";
import { DatasetToggle } from "./DatasetToggle";

export function TopNav() {
  const location = useLocation();
  const isExperiments = location.pathname.startsWith("/experiments");

  const navLink = (to: string, label: string) => {
    const active = location.pathname === to || (to !== "/" && location.pathname.startsWith(to));
    return (
      <Link
        to={to}
        className="text-sm px-1 py-0.5 transition-colors"
        style={{
          fontFamily: "var(--font-sans)",
          color: active ? "var(--ink)" : "var(--muted-foreground)",
          fontWeight: active ? 600 : 400,
          borderBottom: active ? "2px solid var(--ink)" : "2px solid transparent",
          textDecoration: "none",
        }}
      >
        {label}
      </Link>
    );
  };

  return (
    <header
      className="sticky top-0 z-50 border-b border-border bg-background"
      style={{ fontFamily: "var(--font-sans)" }}
    >
      <div className="max-w-6xl mx-auto px-6 h-14 flex items-center justify-between gap-6">
        <div className="flex items-center gap-6">
          <Link
            to="/"
            className="text-sm font-semibold tracking-tight"
            style={{ color: "var(--ink)", textDecoration: "none", fontFamily: "var(--font-serif)" }}
          >
            FedShield-CTI
          </Link>
          <nav className="flex items-center gap-4" aria-label="Primary navigation">
            {navLink("/experiments", "Experiments")}
            {navLink("/irl", "IRL")}
          </nav>
        </div>
        {isExperiments && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-muted-foreground" style={{ fontFamily: "var(--font-sans)" }}>
              Dataset
            </span>
            <DatasetToggle />
          </div>
        )}
      </div>
    </header>
  );
}
