import React, { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import { Navbar, type AppPage } from "./components/Navbar";
import { ProcessingView } from "./components/ProcessingView";
import { AboutPage } from "./pages/AboutPage";
import { DashboardPage } from "./pages/DashboardPage";
import { HistoryPage } from "./pages/HistoryPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import type { HealthInfo, ProcessingStageInfo, SessionSummary } from "./types";

function parseAppRoute(pathname: string): { page: AppPage; sessionId: string | null } {
  const clean = pathname.replace(/\/+$/, "") || "/";
  if (clean === "/history") return { page: "history", sessionId: null };
  if (clean === "/about") return { page: "about", sessionId: null };
  const wsMatch = clean.match(/^\/workspace\/([A-Za-z0-9_-]{6,64})$/);
  if (wsMatch) return { page: "workspace", sessionId: wsMatch[1] };
  return { page: "dashboard", sessionId: null };
}

function buildAppPath(page: AppPage, sessionId: string | null): string {
  if (page === "workspace" && sessionId) return `/workspace/${sessionId}`;
  if (page === "history") return "/history";
  if (page === "about") return "/about";
  return "/";
}

export function App() {
  const initialRoute =
    typeof window !== "undefined"
      ? parseAppRoute(window.location.pathname)
      : { page: "dashboard" as AppPage, sessionId: null };

  const [page, setPage] = useState<AppPage>(initialRoute.page);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [workspaceSummary, setWorkspaceSummary] = useState<SessionSummary | null>(null);
  const sessionsRequest = useRef(0);

  const [activeSessionId, setActiveSessionId] = useState<string | null>(initialRoute.sessionId);
  const [processingSessionId, setProcessingSessionId] = useState<string | null>(null);
  const [processingName, setProcessingName] = useState("");
  const [stageInfo, setStageInfo] = useState<ProcessingStageInfo | null>(null);

  const refreshSessions = useCallback(async () => {
    const request = ++sessionsRequest.current;
    try {
      const list = await api.listSessions();
      if (request !== sessionsRequest.current) return;
      setSessions(list);
      setHistoryError(null);
    } catch (err) {
      if (request === sessionsRequest.current) {
        setHistoryError(err instanceof Error ? err.message : "Unable to refresh History.");
      }
    }
  }, []);

  const navigate = useCallback(
    (nextPage: AppPage, nextSessionId?: string | null, replace = false) => {
      const resolvedSessionId = nextSessionId !== undefined ? nextSessionId : activeSessionId;
      const targetPath = buildAppPath(nextPage, resolvedSessionId ?? null);
      if (typeof window !== "undefined" && window.location.pathname !== targetPath) {
        const statePayload = { page: nextPage, sessionId: resolvedSessionId ?? null };
        if (replace) {
          window.history.replaceState(statePayload, "", targetPath);
        } else {
          window.history.pushState(statePayload, "", targetPath);
        }
      }
      setProcessingSessionId(null);
      setPage(nextPage);
      if (nextSessionId !== undefined) {
        setActiveSessionId(nextSessionId);
      }
      if (nextPage === "history" || nextPage === "dashboard") {
        refreshSessions();
      }
    },
    [activeSessionId, refreshSessions]
  );

  useEffect(() => {
    const onPopState = () => {
      const parsed = parseAppRoute(window.location.pathname);
      setProcessingSessionId(null);
      setPage(parsed.page);
      if (parsed.sessionId) {
        setActiveSessionId(parsed.sessionId);
      }
      if (parsed.page === "history") void refreshSessions();
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [refreshSessions]);

  useEffect(() => {
    if (page !== "history" || !sessions.some((s) => ["processing", "queued"].includes(s.status))) return;
    const timer = window.setTimeout(refreshSessions, 2000);
    return () => window.clearTimeout(timer);
  }, [page, sessions, refreshSessions]);

  useEffect(() => {
    api.health().then(setHealth).catch(() => null);
    refreshSessions();
  }, [refreshSessions]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [page, processingSessionId]);

  // Stream live stage progress via Server-Sent Events (SSE), falling back to polling if SSE errors
  useEffect(() => {
    if (!processingSessionId) return;
    let cancelled = false;
    let completionScheduled = false;
    let completionTimer: number | undefined;
    let pollTimer: number | undefined;
    let eventSource: EventSource | null = null;

    const handleStageUpdate = (st: ProcessingStageInfo) => {
      if (cancelled) return;
      setStageInfo(st);
      if (st.status === "completed" && !completionScheduled) {
        completionScheduled = true;
        if (eventSource) {
          eventSource.close();
          eventSource = null;
        }
        if (pollTimer !== undefined) {
          window.clearInterval(pollTimer);
          pollTimer = undefined;
        }
        // Brief 400ms completion pulse at 100% before opening the workspace
        completionTimer = window.setTimeout(() => {
          if (cancelled) return;
          const targetPath = buildAppPath("workspace", processingSessionId);
          if (typeof window !== "undefined" && window.location.pathname !== targetPath) {
            window.history.pushState(
              { page: "workspace", sessionId: processingSessionId },
              "",
              targetPath
            );
          }
          setActiveSessionId(processingSessionId);
          setProcessingSessionId(null);
          setPage("workspace");
          refreshSessions();
        }, 400);
      } else if (st.status === "failed") {
        if (eventSource) {
          eventSource.close();
          eventSource = null;
        }
        if (pollTimer !== undefined) {
          window.clearInterval(pollTimer);
          pollTimer = undefined;
        }
      }
    };

    const startPollingFallback = () => {
      if (cancelled || pollTimer !== undefined || completionScheduled) return;
      const poll = async () => {
        try {
          const st = await api.getStatus(processingSessionId);
          handleStageUpdate(st);
        } catch {
          // retry next tick
        }
      };
      void poll();
      pollTimer = window.setInterval(poll, 350);
    };

    if (typeof EventSource !== "undefined") {
      try {
        eventSource = new EventSource(api.streamUrl(processingSessionId));
        eventSource.onmessage = (ev) => {
          try {
            const parsed = JSON.parse(ev.data) as ProcessingStageInfo;
            handleStageUpdate(parsed);
          } catch {
            // ignore malformed frame
          }
        };
        eventSource.onerror = () => {
          if (eventSource) {
            eventSource.close();
            eventSource = null;
          }
          startPollingFallback();
        };
      } catch {
        startPollingFallback();
      }
    } else {
      startPollingFallback();
    }

    return () => {
      cancelled = true;
      if (eventSource) {
        eventSource.close();
      }
      if (pollTimer !== undefined) {
        window.clearInterval(pollTimer);
      }
      if (completionTimer !== undefined) {
        window.clearTimeout(completionTimer);
      }
    };
  }, [processingSessionId, refreshSessions]);

  const handleUploadStart = async (
    file: File,
    opts?: { sheets?: string[]; recipeFile?: File | null }
  ) => {
    const res = await api.uploadFile(file, opts);
    setProcessingName(file.name);
    setStageInfo(null);
    setProcessingSessionId(res.session_id);
  };

  const handleOpenSession = (sessionId: string) => {
    navigate("workspace", sessionId);
  };

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await api.deleteSession(sessionId);
    } catch (err) {
      setHistoryError(err instanceof Error ? err.message : "Could not delete this session.");
      return;
    }
    setSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
    if (activeSessionId === sessionId) {
      if (page === "workspace") {
        navigate("history", null);
      } else {
        setActiveSessionId(null);
      }
    }
    await refreshSessions();
  };

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      <Navbar
        currentPage={page}
        onNavigate={(p) => navigate(p)}
        hasActiveSession={Boolean(activeSessionId)}
        health={health}
        activeSession={workspaceSummary?.session_id === activeSessionId ? workspaceSummary : null}
      />

      <main style={{ flex: 1 }}>
        {processingSessionId ? (
          <ProcessingView
            datasetName={processingName}
            stageInfo={stageInfo}
            error={stageInfo?.status === "failed" ? stageInfo.error || "Processing failed" : null}
            onRetry={() => navigate("dashboard")}
          />
        ) : page === "dashboard" ? (
          <DashboardPage
            health={health}
            onUploadStart={handleUploadStart}
          />
        ) : page === "workspace" && activeSessionId ? (
          <WorkspacePage
            key={activeSessionId}
            sessionId={activeSessionId}
            onBackToDashboard={() => navigate("dashboard", null)}
            onSessionUpdated={setWorkspaceSummary}
          />
        ) : page === "history" ? (
          <HistoryPage
            sessions={sessions}
            error={historyError}
            onRefresh={refreshSessions}
            onOpenSession={handleOpenSession}
            onDeleteSession={handleDeleteSession}
          />
        ) : (
          <AboutPage health={health} onGoToDashboard={() => navigate("dashboard")} />
        )}
      </main>
    </div>
  );
}

export default App;
