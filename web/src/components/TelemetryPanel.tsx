import React, { useMemo } from "react";
import type { FrameInspectionPayload } from "../types";
import {
  fmtNum,
  friendlyLabel,
  shortConflictId,
  sortConflictsForTable,
} from "../utils";

interface TelemetryPanelProps {
  frame: FrameInspectionPayload;
  primaryConflictId: string | null;
  selectedConflictId: string | null;
  onSelectConflict: (conflictId: string) => void;
}

export const TelemetryPanel: React.FC<TelemetryPanelProps> = ({
  frame,
  primaryConflictId,
  selectedConflictId,
  onSelectConflict,
}) => {
  const selected = useMemo(
    () =>
      frame.projected_conflicts.find(
        (c) => c.conflict_id === selectedConflictId
      ) ?? null,
    [frame.projected_conflicts, selectedConflictId]
  );

  const sortedConflicts = useMemo(
    () =>
      sortConflictsForTable(
        frame.projected_conflicts,
        primaryConflictId,
        selectedConflictId
      ),
    [frame.projected_conflicts, primaryConflictId, selectedConflictId]
  );

  const fq = frame.frame_quality;
  const lowLuma = fq.mean_luma < 16.0;
  const highGlare = fq.glare_ratio > 0.2;
  const lowBlur = fq.blur_laplacian < 25.0;
  const overRange =
    selected?.range_m !== null &&
    selected?.range_m !== undefined &&
    selected.range_m > 50.0;

  return (
    <section className="panel" aria-label="Measured Telemetry and Conflicts">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="panel-title">Measured Telemetry &amp; Frame Conflicts</h2>
          <span className="panel-meta">
            {selected ? shortConflictId(selected.conflict_id) : "—"} ·{" "}
            {selected ? friendlyLabel(selected.conflict_type) : "None"}
          </span>
        </div>
        {selected && (
          <span
            className={
              selected.conflict_id === primaryConflictId
                ? "badge badge-sky"
                : "badge badge-muted"
            }
          >
            {selected.conflict_id === primaryConflictId
              ? "Triage Target"
              : "Inspected Peer"}
          </span>
        )}
      </div>

      <div className="panel-body">
        {selected ? (
          <div className="kv-grid">
            <div className="kv-cell">
              <div className="kv-label">Range / Depth</div>
              <div className={`kv-val ${overRange ? "warn" : ""}`}>
                {fmtNum(selected.range_m, 2, " m")}
                {selected.depth_m !== null
                  ? ` / ${selected.depth_m.toFixed(1)}`
                  : ""}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-label">Comp. Speed</div>
              <div className="kv-val">
                {fmtNum(selected.speed_comp_mps, 2, " m/s")}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-label">vₓ / vᵧ (ego)</div>
              <div className="kv-val">
                {selected.vx_comp_ego !== null
                  ? `${selected.vx_comp_ego.toFixed(2)}, ${fmtNum(selected.vy_comp_ego, 2)}`
                  : "—"}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-label">RCS (Max / Mean)</div>
              <div className="kv-val">
                {selected.max_rcs !== null
                  ? `${selected.max_rcs.toFixed(1)} / ${fmtNum(selected.mean_rcs, 1)}`
                  : "—"}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-label">Valid / Cluster Pts</div>
              <div className="kv-val">
                {selected.cluster_point_count !== null
                  ? `${selected.valid_point_count ?? 0} / ${selected.cluster_point_count}`
                  : "—"}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-label">Inv / Ambig / Dyn</div>
              <div className="kv-val">
                {selected.dominant_invalid_state !== null
                  ? `${selected.dominant_invalid_state} / ${selected.dominant_ambig_state ?? "—"} / ${selected.dominant_dyn_prop ?? "—"}`
                  : "—"}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-label">Image (u, v)</div>
              <div className="kv-val">
                {fmtNum(selected.u, 1)}, {fmtNum(selected.v, 1)}
              </div>
            </div>
            <div className="kv-cell">
              <div className="kv-label">Detector Class</div>
              <div className="kv-val">
                {selected.class_name
                  ? `${selected.class_name} (${fmtNum(selected.det_score, 2)})`
                  : "None"}
              </div>
            </div>
          </div>
        ) : (
          <div className="panel-meta">No conflict selected.</div>
        )}

        <div className="quality-row">
          <span className={`quality-pill ${lowLuma ? "flag" : ""}`}>
            Luma: {fq.mean_luma.toFixed(1)}
          </span>
          <span className={`quality-pill ${highGlare ? "flag" : ""}`}>
            Glare: {(fq.glare_ratio * 100).toFixed(1)}%
          </span>
          <span className="quality-pill">
            Dark: {(fq.dark_pixel_ratio * 100).toFixed(1)}%
          </span>
          <span className={`quality-pill ${lowBlur ? "flag" : ""}`}>
            Blur: {fq.blur_laplacian.toFixed(1)}
          </span>
          <span className="quality-pill">
            Ego v: {fq.ego_speed_mps.toFixed(2)} m/s
          </span>
          <span className="quality-pill">
            a: {fq.ego_accel_mps2.toFixed(2)} m/s²
          </span>
          <span className="quality-pill">
            ω: {fq.ego_yaw_rate_rad_s.toFixed(3)} rad/s
          </span>
        </div>

        <div className="table-wrap" role="region" aria-label="Frame conflict table">
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Type</th>
                <th>Range</th>
                <th>Speed</th>
                <th>RCS</th>
                <th>Class / Pts</th>
                <th>(u, v)</th>
              </tr>
            </thead>
            <tbody>
              {sortedConflicts.map((cf) => {
                const isSel = cf.conflict_id === selectedConflictId;
                const isPri = cf.conflict_id === primaryConflictId;
                return (
                  <tr
                    key={cf.conflict_id}
                    className={`${isSel ? "row-selected" : ""} ${isPri ? "row-primary" : ""}`}
                    onClick={() => onSelectConflict(cf.conflict_id)}
                  >
                    <td>{shortConflictId(cf.conflict_id)}</td>
                    <td>{friendlyLabel(cf.conflict_type)}</td>
                    <td>{fmtNum(cf.range_m, 1, "m")}</td>
                    <td>{fmtNum(cf.speed_comp_mps, 1, "m/s")}</td>
                    <td>{fmtNum(cf.max_rcs, 1)}</td>
                    <td>
                      {cf.class_name
                        ? `${cf.class_name}`
                        : cf.cluster_point_count !== null
                          ? `${cf.valid_point_count}/${cf.cluster_point_count} pts`
                          : "—"}
                    </td>
                    <td>
                      {fmtNum(cf.u, 0)}, {fmtNum(cf.v, 0)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
};
