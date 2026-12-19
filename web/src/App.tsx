import React, { useCallback, useEffect, useState } from "react";
import {
  fetchHealth,
  fetchShowcaseCase,
  fetchShowcaseList,
  runLiveQuery,
} from "./api";
import { AgentTracePanel } from "./components/AgentTracePanel";
import { BevViewport } from "./components/BevViewport";
import { CameraViewport } from "./components/CameraViewport";
import { TelemetryPanel } from "./components/TelemetryPanel";
import type {
  HealthResponse,
  InspectorQueryResponse,
  ShowcaseCaseSummary,
} from "./types";
import { badgeClassForLabel, friendlyLabel, shortConflictId } from "./utils";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [showcase, setShowcase] = useState<ShowcaseCaseSummary[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string | null>(null);
  const [response, setResponse] = useState<InspectorQueryResponse | null>(null);
  const [candIdx, setCandIdx] = useState(0);
  const [selectedConflictId, setSelectedConflictId] = useState<string | null>(
    null
  );

  const [queryInput, setQueryInput] = useState("");
  const [selectedVersion, setSelectedVersion] = useState("v1.0-trainval");
  const [loading, setLoading] = useState(false);
  const [loadingShowcase, setLoadingShowcase] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadShowcaseCase = useCallback(async (caseId: string) => {
    setErrorMsg(null);
    setLoadingShowcase(true);
    setActiveCaseId(caseId);
    try {
      const res = await fetchShowcaseCase(caseId);
      setResponse(res);
      setCandIdx(0);
      setSelectedConflictId(
        res.candidates[0]?.conflict_id ??
          res.candidates[0]?.frame.selected_conflict_id ??
          null
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingShowcase(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [h, list] = await Promise.all([
          fetchHealth(),
          fetchShowcaseList(),
        ]);
        if (cancelled) return;
        setHealth(h);
        setSelectedVersion(h.default_version);
        setShowcase(list);
        if (list.length > 0) {
          await loadShowcaseCase(list[0].case_id);
        } else {
          setLoadingShowcase(false);
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
          setLoadingShowcase(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [loadShowcaseCase]);

  const handleSelectCandidate = (idx: number) => {
    if (!response || !response.candidates[idx]) return;
    setCandIdx(idx);
    setSelectedConflictId(response.candidates[idx].conflict_id);
  };

  const handleLiveSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const q = queryInput.trim();
    if (q.length < 2) {
      setErrorMsg("Enter at least 2 characters for a live S4 SOTIF query.");
      return;
    }
    setErrorMsg(null);
    setLoading(true);
    setActiveCaseId(null);
    try {
      const res = await runLiveQuery({
        query: q,
        version: selectedVersion,
        top_k: 10,
        verify_k: 3,
      });
      setResponse(res);
      setCandIdx(0);
      setSelectedConflictId(res.candidates[0]?.conflict_id ?? null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const activeCandidate = response?.candidates[candIdx] ?? null;

  return (
    <div className="app-shell">
      {/* Top Workstation Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <circle cx="12" cy="12" r="9" />
              <circle cx="12" cy="12" r="4" />
              <path d="M12 3v3M12 18v3M3 12h3M18 12h3" />
            </svg>
          </div>
          <div>
            <div className="brand-title">SOTIF-Mine</div>
            <div className="brand-subtitle">Radar–Camera Conflict Inspector</div>
          </div>
        </div>

        <form className="query-form" onSubmit={handleLiveSubmit}>
          <input
            type="text"
            className="query-input"
            placeholder="Run live S4 query (e.g. camera misses pedestrian at night within 30m)..."
            value={queryInput}
            onChange={(e) => setQueryInput(e.target.value)}
            aria-label="Natural-language SOTIF query"
          />
          <select
            className="version-select"
            value={selectedVersion}
            onChange={(e) => setSelectedVersion(e.target.value)}
            aria-label="Dataset version"
          >
            {(health?.available_versions ?? ["v1.0-trainval", "v1.0-mini"]).map(
              (v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              )
            )}
          </select>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={loading}
          >
            {loading && <span className="spinner" />}
            {loading ? "Triaging..." : "Run S4"}
          </button>
        </form>

        <div className="status-group">
          <span className="status-chip">
            geom: {health?.geometry_backend ?? "..."}
          </span>
          <span
            className={`status-chip ${
              health?.ollama_reachable ? "status-chip-ok" : "status-chip-warn"
            }`}
          >
            ollama: {health?.ollama_reachable ? health.vlm_model : "offline"}
          </span>
        </div>
      </header>

      {/* Precomputed Held-Out Test Showcase Ribbon */}
      {showcase.length > 0 && (
        <nav className="showcase-ribbon" aria-label="Held-Out Test Showcase Cases">
          <span className="ribbon-label">Held-Out Test Showcase:</span>
          <div className="showcase-list">
            {showcase.map((sc) => (
              <button
                key={sc.case_id}
                type="button"
                className={`showcase-btn ${activeCaseId === sc.case_id ? "active" : ""}`}
                onClick={() => void loadShowcaseCase(sc.case_id)}
                title={sc.query_text}
              >
                <span className={`cat-swatch cat-${sc.category}`} />
                <span className="showcase-id">{sc.case_id}</span>
                <span>{sc.title}</span>
              </button>
            ))}
          </div>
        </nav>
      )}

      {errorMsg && (
        <div className="error-banner" role="alert">
          <span>{errorMsg}</span>
          <button
            type="button"
            className="rank-btn"
            onClick={() => setErrorMsg(null)}
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Active Query Context & Candidate Rank Selector */}
      {response && (
        <div className="context-strip">
          <div className="context-left">
            <span
              className={
                response.source === "precomputed_heldout_test"
                  ? "badge badge-cyan"
                  : "badge badge-sky"
              }
            >
              {response.source === "precomputed_heldout_test"
                ? `Precomputed ${response.case_id}`
                : "Live S4"}
            </span>
            <span
              className={
                activeCandidate
                  ? badgeClassForLabel(activeCandidate.effective_label)
                  : "badge badge-red"
              }
            >
              {activeCandidate
                ? friendlyLabel(activeCandidate.effective_label)
                : response.abstention_reason}
            </span>
            <span className="query-text-active" title={response.query}>
              &ldquo;{response.query}&rdquo;
            </span>
          </div>

          {response.candidates.length > 0 && (
            <div className="rank-strip" aria-label="Candidate rank selector">
              {response.candidates.map((c, idx) => (
                <button
                  key={c.conflict_id}
                  type="button"
                  className={`rank-btn ${idx === candIdx ? "active" : ""}`}
                  onClick={() => handleSelectCandidate(idx)}
                >
                  #{c.rank} {shortConflictId(c.conflict_id)} ({c.frame.channel})
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Main Content */}
      {loading || loadingShowcase ? (
        <div className="empty-state">
          <span className="spinner" style={{ width: 20, height: 20, marginRight: 8 }} />
          {loading
            ? "Running Query Planner → Hybrid RRF → Geometric Verifier → Local VLM Critic..."
            : "Loading runtime frame & telemetry..."}
        </div>
      ) : response && activeCandidate ? (
        <>
          <main className="workstation-grid">
            <CameraViewport
              frame={activeCandidate.frame}
              primaryConflictId={activeCandidate.conflict_id}
              selectedConflictId={selectedConflictId}
              onSelectConflict={setSelectedConflictId}
            />
            <BevViewport
              frame={activeCandidate.frame}
              primaryConflictId={activeCandidate.conflict_id}
              selectedConflictId={selectedConflictId}
              onSelectConflict={setSelectedConflictId}
            />
          </main>

          <section className="bottom-grid">
            <TelemetryPanel
              frame={activeCandidate.frame}
              primaryConflictId={activeCandidate.conflict_id}
              selectedConflictId={selectedConflictId}
              onSelectConflict={setSelectedConflictId}
            />
            <AgentTracePanel
              response={response}
              candidate={activeCandidate}
            />
          </section>
        </>
      ) : response ? (
        <main>
          <div className="abstain-hero">
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span className="badge badge-red">{response.abstention_reason}</span>
              <span className="badge badge-muted">{response.regime ?? "query_guard"}</span>
            </div>
            <h1 className="abstain-title">
              Calibrated Query-Level Abstention Triggered
            </h1>
            <p className="abstain-desc">{response.summary}</p>
            <p className="panel-meta">
              No candidate frames were fabricated or returned. Inspect the
              planner decision trace below.
            </p>
          </div>
          <div style={{ padding: "0 14px 16px", maxWidth: 920 }}>
            <AgentTracePanel response={response} candidate={null} />
          </div>
        </main>
      ) : (
        <div className="empty-state">
          Select a Held-Out test showcase case above or run a live S4 query.
        </div>
      )}

      <footer className="footer-note">
        <span>
          Runtime-isolated view · Zero ground-truth boxes or human scene captions served at runtime
        </span>
        <span>
          SOTIF-Mine v{health?.sotif_mine_version ?? "0.1.0"} · {health?.default_version ?? "v1.0-trainval"}
        </span>
      </footer>
    </div>
  );
}
