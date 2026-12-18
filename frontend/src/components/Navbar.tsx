import React from "react";
import { History, Info, LayoutDashboard, Table2 } from "lucide-react";
import { BrandLogo } from "./BrandLogo";
import type { HealthInfo, SessionSummary } from "../types";

export type AppPage = "dashboard" | "workspace" | "history" | "about";

interface NavbarProps {
  currentPage: AppPage;
  onNavigate: (page: AppPage) => void;
  hasActiveSession: boolean;
  health?: HealthInfo | null;
  activeSession?: SessionSummary | null;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentPage,
  onNavigate,
  hasActiveSession,
  activeSession,
}) => {
  const inWorkspace = currentPage === "workspace" && Boolean(activeSession);

  return (
    <header className="dj-navbar">
      <div className="dj-navbar-inner">
        <div className="dj-navbar-left">
          <button
            type="button"
            className="dj-brand"
            onClick={() => onNavigate("dashboard")}
            title="Go to Dashboard"
          >
            <BrandLogo size={30} />
            <span className="dj-brand-title">The Data Janitor</span>
          </button>

          <span className="dj-nav-divider" aria-hidden="true" />

          <nav className="dj-nav-links" aria-label="Main navigation">
            <button
              type="button"
              className={`dj-nav-tab ${currentPage === "dashboard" ? "active" : ""}`}
              onClick={() => onNavigate("dashboard")}
            >
              <LayoutDashboard size={16} />
              <span>Dashboard</span>
            </button>

            {hasActiveSession && (
              <button
                type="button"
                className={`dj-nav-tab ${currentPage === "workspace" ? "active" : ""}`}
                onClick={() => onNavigate("workspace")}
              >
                <Table2 size={16} />
                <span>Workspace</span>
              </button>
            )}

            <button
              type="button"
              className={`dj-nav-tab ${currentPage === "history" ? "active" : ""}`}
              onClick={() => onNavigate("history")}
            >
              <History size={16} />
              <span>History</span>
            </button>

            <button
              type="button"
              className={`dj-nav-tab ${currentPage === "about" ? "active" : ""}`}
              onClick={() => onNavigate("about")}
            >
              <Info size={16} />
              <span>About</span>
            </button>
          </nav>
        </div>

        {inWorkspace && activeSession && (
          <div className="dj-nav-meta">
            <span className="dj-nav-ledger" title={activeSession.dataset_name}>
              <span>{activeSession.dataset_name}</span>
              <span className="dj-nav-ledger-sep">/</span>
              <span>{activeSession.cleaned_rows.toLocaleString()} rows</span>
            </span>
          </div>
        )}
      </div>
    </header>
  );
};
