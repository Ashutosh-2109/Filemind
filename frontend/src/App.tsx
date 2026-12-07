import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import { ChatWorkspace } from "./components/ChatWorkspace";
import { ExactDuplicatesView } from "./components/ExactDuplicatesView";
import { HealthAuditView } from "./components/HealthAuditView";
import { PreviewModal } from "./components/PreviewModal";
import { SettingsIndexingDrawer } from "./components/SettingsIndexingDrawer";
import { TopHeader } from "./components/TopHeader";
import { TopicOrganizationView } from "./components/TopicOrganizationView";
import type {
  DashboardTab,
  FilePreviewOut,
  HealthResponse,
  IndexJobStateOut,
} from "./types/api";

type ThemeMode = "light" | "dark";
const THEME_STORAGE_KEY = "filemind-theme";

function getInitialTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") {
      return saved;
    }
    if (typeof window.matchMedia === "function") {
      return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
  } catch {
    // Ignore storage or matchMedia access errors
  }
  return "light";
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [activeTab, setActiveTab] = useState<DashboardTab>("chat");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [jobState, setJobState] = useState<IndexJobStateOut | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [preview, setPreview] = useState<FilePreviewOut | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [globalNotice, setGlobalNotice] = useState<{
    kind: "info" | "success" | "warning" | "danger";
    text: string;
  } | null>(null);

  const refreshState = useCallback(async () => {
    const [h, j] = await Promise.all([api.getHealth(), api.getIndexingStatus()]);
    setHealth(h);
    setJobState(j);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next: ThemeMode = prev === "dark" ? "light" : "dark";
      try {
        window.localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch {
        // Ignore storage write errors
      }
      return next;
    });
  }, []);

  useEffect(() => {
    void refreshState().catch(() => {
      // Initial backend check may retry smoothly on next interaction/poll
    });
  }, [refreshState]);

  // Periodically re-check /api/health while local Ollama is offline so starting 'ollama serve' flips online automatically.
  useEffect(() => {
    if (health === null || health.ollama_online) {
      return;
    }
    const timer = window.setInterval(() => {
      void refreshState().catch(() => {
        // Ignore transient poll errors
      });
    }, 10_000);
    return () => {
      window.clearInterval(timer);
    };
  }, [health, refreshState]);

  // Subscribe to SSE stream whenever background indexing starts running.
  useEffect(() => {
    if (!jobState?.running || typeof EventSource === "undefined") {
      return;
    }
    const es = new EventSource("/api/indexing/events");
    es.onmessage = (evt) => {
      try {
        const next = JSON.parse(evt.data) as IndexJobStateOut;
        setJobState(next);
        if (!next.running) {
          es.close();
          void refreshState();
        }
      } catch {
        // Ignore malformed frame
      }
    };
    es.onerror = () => {
      es.close();
      void refreshState();
    };
    return () => {
      es.close();
    };
  }, [jobState?.running, refreshState]);

  async function handlePreviewFile(path: string, sectionLabel?: string | null) {
    setPreview(null);
    setPreviewError(null);
    setPreviewLoading(true);
    try {
      const prev = await api.previewFile(path, sectionLabel ?? null, 6000);
      setPreview(prev);
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewLoading(false);
    }
  }

  async function handleOpenDocument(path: string, sectionLabel?: string | null) {
    setGlobalNotice(null);
    try {
      const res = await api.openFile(path, sectionLabel ?? null);
      setGlobalNotice({
        kind: res.opened ? (res.navigated_to_page ? "success" : "info") : "danger",
        text: res.message,
      });
    } catch (err) {
      setGlobalNotice({
        kind: "danger",
        text: err instanceof Error ? err.message : String(err),
      });
    }
  }

  return (
    <div className="app-shell">
      <TopHeader
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        jobState={jobState}
        onOpenSettings={() => setSettingsOpen(true)}
        onRefreshHealth={() => void refreshState()}
        theme={theme}
        onToggleTheme={handleToggleTheme}
      />

      <main className="main-content">
        {globalNotice && (
          <div className={`alert alert-${globalNotice.kind}`}>
            <span>{globalNotice.text}</span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setGlobalNotice(null)}
            >
              Dismiss
            </button>
          </div>
        )}

        {activeTab === "chat" && (
          <ChatWorkspace
            onPreviewFile={(path, sec) => void handlePreviewFile(path, sec)}
            onOpenDocument={(path, sec) => void handleOpenDocument(path, sec)}
          />
        )}

        {activeTab === "duplicates" && (
          <ExactDuplicatesView
            health={health}
            onPreviewFile={(path) => void handlePreviewFile(path)}
            onOpenDocument={(path) => void handleOpenDocument(path)}
            onOpenSettings={() => setSettingsOpen(true)}
            onRefreshState={refreshState}
          />
        )}

        {activeTab === "topics" && (
          <TopicOrganizationView
            health={health}
            onPreviewFile={(path) => void handlePreviewFile(path)}
            onOpenDocument={(path) => void handleOpenDocument(path)}
            onOpenSettings={() => setSettingsOpen(true)}
          />
        )}

        {activeTab === "health" && (
          <HealthAuditView
            health={health}
            onOpenSettings={() => setSettingsOpen(true)}
          />
        )}
      </main>

      <SettingsIndexingDrawer
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        health={health}
        jobState={jobState}
        onRefreshState={refreshState}
      />

      <PreviewModal
        preview={preview}
        loading={previewLoading}
        error={previewError}
        onClose={() => {
          setPreview(null);
          setPreviewError(null);
        }}
        onOpenDocument={(path, sec) => void handleOpenDocument(path, sec)}
      />
    </div>
  );
}

export default App;
