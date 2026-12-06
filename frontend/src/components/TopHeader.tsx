import {
  Activity,
  Copy,
  Layers,
  Lock,
  MessageSquare,
  Moon,
  Settings,
  ShieldAlert,
  Sun,
} from "lucide-react";
import type { DashboardTab, HealthResponse, IndexJobStateOut } from "../types/api";

interface TopHeaderProps {
  activeTab: DashboardTab;
  onSelectTab: (tab: DashboardTab) => void;
  health: HealthResponse | null;
  jobState: IndexJobStateOut | null;
  onOpenSettings: () => void;
  onRefreshHealth?: () => void;
  theme?: "light" | "dark";
  onToggleTheme?: () => void;
}

const TABS: Array<{ id: DashboardTab; label: string; icon: typeof MessageSquare }> = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "duplicates", label: "Exact Duplicate Detection", icon: Copy },
  { id: "topics", label: "Topic Organization", icon: Layers },
  { id: "health", label: "Health Audit", icon: Activity },
];

export function TopHeader({
  activeTab,
  onSelectTab,
  health,
  jobState,
  onOpenSettings,
  onRefreshHealth,
  theme = "light",
  onToggleTheme,
}: TopHeaderProps) {
  const isReadOnly = health?.read_only ?? true;
  const indexingRunning = jobState?.running ?? false;

  return (
    <header className="top-header">
      <div className="header-row">
        <div className="brand-group">
          <div className="brand-logo" aria-hidden="true">
            FM
          </div>
          <div>
            <h1 className="brand-title">FileMind</h1>
            <div className="brand-subtitle">Local-First Knowledge &amp; File Agent</div>
          </div>
        </div>

        <nav className="primary-nav" aria-label="Primary dashboard modules">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                className={`nav-tab ${active ? "active" : ""}`}
                aria-current={active ? "page" : undefined}
                onClick={() => onSelectTab(tab.id)}
              >
                <Icon size={16} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="status-controls">
          <button
            type="button"
            className="header-pill header-pill pill-button"
            onClick={onOpenSettings}
            title="Open live indexing monitor & folder settings"
          >
            <span className={`dot ${indexingRunning ? "dot-amber" : "dot-green"}`} />
            <span>
              {indexingRunning && jobState
                ? `Indexing ${jobState.files_scanned}/${jobState.files_total} (${jobState.progress_pct}%)`
                : `Indexed: ${health?.stats.indexed_files ?? 0} files (${health?.vector_count ?? 0} vecs)`}
            </span>
          </button>

          <button
            type="button"
            className="header-pill pill-button"
            onClick={onRefreshHealth}
            title={
              health?.ollama_online
                ? `Local Ollama (${health.ollama_model}) connected — click to re-check`
                : `Local Ollama (${health?.ollama_model ?? "qwen2.5:7b"}) offline at 127.0.0.1:11434 — run 'ollama serve' and click to re-check`
            }
          >
            <span className={`dot ${health?.ollama_online ? "dot-green" : "dot-gray"}`} />
            <span>{health?.ollama_online ? "LLM Online" : "LLM Offline"}</span>
          </button>

          <button
            type="button"
            className={`header-pill pill-button ${isReadOnly ? "pill-readonly" : "pill-write"}`}
            onClick={onOpenSettings}
            title="Manage Read-Only and session Write Mode scopes"
          >
            {isReadOnly ? <Lock size={14} /> : <ShieldAlert size={14} />}
            <span>{isReadOnly ? "Read-Only" : "Write Mode"}</span>
          </button>

          <button
            type="button"
            className="header-pill pill-button"
            onClick={onOpenSettings}
            aria-label="Open Settings and Indexing Drawer"
          >
            <Settings size={15} />
            <span>Settings</span>
          </button>

          {onToggleTheme && (
            <button
              type="button"
              className="header-pill pill-button"
              onClick={onToggleTheme}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-pressed={theme === "dark"}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
              <span>{theme === "dark" ? "Light" : "Dark"}</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
}
