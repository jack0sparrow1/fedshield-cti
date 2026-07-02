import { Outlet, ScrollRestoration } from "react-router";
import { TopNav } from "../components/TopNav";
import { DatasetProvider } from "../context/DatasetContext";

export function Root() {
  return (
    <DatasetProvider>
      <ScrollRestoration />
      <div className="min-h-screen flex flex-col bg-background">
        <TopNav />
        <main className="flex-1">
          <Outlet />
        </main>
        <footer
          className="border-t border-border py-8 mt-16"
          style={{ fontFamily: "var(--font-sans)" }}
        >
          <div className="max-w-6xl mx-auto px-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-muted-foreground">
            <div className="flex flex-col gap-1">
              <span className="font-medium" style={{ color: "var(--ink)", fontFamily: "var(--font-serif)" }}>
                FedShield-CTI
              </span>
              <span>Federated Cyber Threat Intelligence · ICDCN 2027 (target)</span>
            </div>
            <div className="flex items-center gap-4">
              <a
                href="#"
                className="hover:text-foreground transition-colors"
                aria-label="Paper PDF (forthcoming)"
              >
                Paper PDF — forthcoming
              </a>
              <span>·</span>
              <a
                href="#"
                className="hover:text-foreground transition-colors"
                aria-label="GitHub Repository (forthcoming)"
              >
                GitHub — forthcoming
              </a>
            </div>
          </div>
        </footer>
      </div>
    </DatasetProvider>
  );
}
