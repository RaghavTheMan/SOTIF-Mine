import React from "react";
import type { InspectorCandidate, InspectorQueryResponse } from "../types";
import { badgeClassForLabel, fmtNum, friendlyLabel, shortConflictId } from "../utils";

interface AgentTracePanelProps {
  response: InspectorQueryResponse;
  candidate: InspectorCandidate | null;
}

export const AgentTracePanel: React.FC<AgentTracePanelProps> = ({
  response,
  candidate,
}) => {
  const lat = response.stage_latencies_ms;
  const plannerMs = lat.planner_ms ?? 0;
  const retrievalMs = lat.retrieval_ms ?? 0;
  const verifierMs = lat.verifier_ms ?? 0;
  const criticMs = lat.critic_ms ?? 0;
  const sumMs = Math.max(1, plannerMs + retrievalMs + verifierMs + criticMs);

  const tfEntries = Object.entries(
    response.query_plan?.telemetry_filter ?? {}
  ).filter(([k, v]) => k !== "dataset_version" && v !== null && v !== undefined);

  return (
    <section className="panel" aria-label="Grounded Agent Trace">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="panel-title">Grounded Agent Trace</h2>
          <span className="panel-meta">
            {response.model_id} ·{" "}
            {response.source === "precomputed_heldout_test"
              ? "Held-Out Test"
              : "Live S4"}
          </span>
        </div>
        <span className="panel-meta">
          {response.total_latency_ms > 0
            ? `${(response.total_latency_ms / 1000).toFixed(2)}s total`
            : "precomputed"}
        </span>
      </div>

      <div className="panel-body">
        {/* Stage Latency Breakdown */}
        {(plannerMs > 0 || retrievalMs > 0 || verifierMs > 0 || criticMs > 0) && (
          <div>
            <div className="latency-bar" aria-label="Stage latency breakdown">
              {plannerMs > 0 && (
                <div
                  className="latency-seg seg-planner"
                  style={{ width: `${(plannerMs / sumMs) * 100}%` }}
                />
              )}
              {retrievalMs > 0 && (
                <div
                  className="latency-seg seg-retrieval"
                  style={{ width: `${(retrievalMs / sumMs) * 100}%` }}
                />
              )}
              {verifierMs > 0 && (
                <div
                  className="latency-seg seg-verifier"
                  style={{ width: `${(verifierMs / sumMs) * 100}%` }}
                />
              )}
              {criticMs > 0 && (
                <div
                  className="latency-seg seg-critic"
                  style={{ width: `${(criticMs / sumMs) * 100}%` }}
                />
              )}
            </div>
            <div className="latency-legend" style={{ marginTop: 4 }}>
              <span>Plan: {plannerMs.toFixed(0)}ms</span>
              <span>RRF: {retrievalMs.toFixed(0)}ms</span>
              <span>Verify: {verifierMs.toFixed(0)}ms</span>
              <span>Critic: {criticMs.toFixed(0)}ms</span>
            </div>
          </div>
        )}

        {/* Query Planner Output */}
        {response.query_plan && (
          <div className="plan-box">
            <div className="critic-header">
              <span className="trace-label" style={{ margin: 0 }}>
                Query Plan
              </span>
              <span className="badge badge-sky">
                {response.query_plan.query_intent ?? response.regime ?? "query"}
              </span>
            </div>
            {response.query_plan.visual_query && (
              <div className="panel-meta">
                visual: &ldquo;{response.query_plan.visual_query}&rdquo;
              </div>
            )}
            {tfEntries.length > 0 && (
              <div className="filter-chips">
                {tfEntries.map(([k, v]) => (
                  <span key={k} className="filter-chip">
                    {k}={Array.isArray(v) ? v.join(",") : String(v)}
                  </span>
                ))}
              </div>
            )}
            {response.query_plan.unsupported_reason && (
              <p className="trace-prose" style={{ color: "#fca5a5" }}>
                {response.query_plan.unsupported_reason}
              </p>
            )}
          </div>
        )}

        {/* Critic Assessment & Faithfulness */}
        {candidate ? (
          <>
            <div className="critic-box">
              <div className="critic-header">
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span className={badgeClassForLabel(candidate.effective_label)}>
                    {friendlyLabel(candidate.effective_label)}
                  </span>
                  <span className="panel-meta">
                    {shortConflictId(candidate.conflict_id)}
                  </span>
                </div>
                <div className="conf-meter">
                  <span>conf {(candidate.confidence * 100).toFixed(0)}%</span>
                  <div className="conf-track">
                    <div
                      className="conf-fill"
                      style={{ width: `${Math.round(candidate.confidence * 100)}%` }}
                    />
                  </div>
                </div>
              </div>

              {candidate.calibrated_abstention_reasons.length > 0 && (
                <div className="filter-chips">
                  {candidate.calibrated_abstention_reasons.map((r) => (
                    <span key={r} className="badge badge-red">
                      {r}
                    </span>
                  ))}
                </div>
              )}

              {candidate.visual_evidence && (
                <div>
                  <div className="trace-label">Visual Evidence</div>
                  <p className="trace-prose">{candidate.visual_evidence}</p>
                </div>
              )}
              {candidate.root_cause_summary && (
                <div>
                  <div className="trace-label">Root Cause Summary</div>
                  <p className="trace-prose">{candidate.root_cause_summary}</p>
                </div>
              )}
              {candidate.sotif_triggering_condition && (
                <div>
                  <div className="trace-label">SOTIF Triggering Condition</div>
                  <p className="trace-prose">{candidate.sotif_triggering_condition}</p>
                </div>
              )}
            </div>

            {candidate.faithfulness && (
              <div>
                <div className="critic-header" style={{ marginBottom: 5 }}>
                  <span className="trace-label" style={{ margin: 0 }}>
                    Numeric Citation Faithfulness
                  </span>
                  <span
                    className={
                      candidate.faithfulness.passed
                        ? "badge badge-emerald"
                        : "badge badge-amber"
                    }
                  >
                    {candidate.faithfulness.passed ? "PASS" : "CHECK"} ·{" "}
                    {candidate.faithfulness.matched_count} matched /{" "}
                    {candidate.faithfulness.mismatched_count} mismatch /{" "}
                    {candidate.faithfulness.fabricated_count} fabricated
                  </span>
                </div>
                <div className="table-wrap" style={{ maxHeight: 168 }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Field</th>
                        <th>Cited</th>
                        <th>Measured</th>
                        <th>Δ Err</th>
                        <th>Tol</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {candidate.faithfulness.structured_checks.map((chk) => (
                        <tr key={chk.field_name}>
                          <td>{chk.field_name}</td>
                          <td>{fmtNum(chk.cited_value, 3)}</td>
                          <td>{fmtNum(chk.measured_value, 3)}</td>
                          <td>{fmtNum(chk.abs_error, 4)}</td>
                          <td>±{chk.tolerance}</td>
                          <td className={`faith-status-${chk.status}`}>
                            {chk.status}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </>
        ) : (
          <div className="critic-box">
            <span className="badge badge-red">{response.abstention_reason}</span>
            <p className="trace-prose">{response.summary}</p>
          </div>
        )}
      </div>
    </section>
  );
};
