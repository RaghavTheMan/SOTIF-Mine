import React, { useEffect, useMemo, useRef, useState } from "react";
import type { FrameInspectionPayload, ProjectedConflictItem } from "../types";
import { CONFLICT_COLORS, fmtNum, shortConflictId } from "../utils";

interface BevViewportProps {
  frame: FrameInspectionPayload;
  primaryConflictId: string | null;
  selectedConflictId: string | null;
  onSelectConflict: (conflictId: string) => void;
}

type BevRangeMode = "60" | "85" | "auto";

export const BevViewport: React.FC<BevViewportProps> = ({
  frame,
  primaryConflictId,
  selectedConflictId,
  onSelectConflict,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [canvasSize, setCanvasSize] = useState({ w: 500, h: 410 });
  const [rangeMode, setRangeMode] = useState<BevRangeMode>("auto");
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [showVelocity, setShowVelocity] = useState(true);

  const transformRef = useRef<{
    cx: number;
    cy: number;
    ppm: number;
    originX: number;
    originY: number;
    rotAngle: number;
  }>({ cx: 250, cy: 205, ppm: 4, originX: 0, originY: 0, rotAngle: 0 });

  const conflictMap = useMemo(() => {
    const map = new Map<string, ProjectedConflictItem>();
    for (const c of frame.projected_conflicts) map.set(c.conflict_id, c);
    return map;
  }, [frame.projected_conflicts]);

  // Rotate BEV so camera boresight always points UP on screen for intuitive correspondence.
  const maxRangeM = useMemo(() => {
    if (rangeMode !== "auto") return Number(rangeMode);
    let maxR = 45;
    for (const cl of frame.radar_clusters) {
      if (cl.range_m > maxR) maxR = cl.range_m;
    }
    const sel = selectedConflictId
      ? conflictMap.get(selectedConflictId)
      : undefined;
    if (sel?.range_m && sel.range_m > maxR) maxR = sel.range_m;
    return Math.min(90, Math.ceil((maxR + 8) / 10) * 10);
  }, [rangeMode, frame.radar_clusters, selectedConflictId, conflictMap]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(200, Math.floor(entry.contentRect.width));
        const h = Math.max(200, Math.floor(entry.contentRect.height));
        setCanvasSize({ w, h });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // World ego (x forward, y left) -> rotated view aligned with camera boresight UP.
  const makeProjector = (w: number, h: number) => {
    const boresightYaw = frame.camera_fov.boresight_yaw_rad;
    const cosA = Math.cos(-boresightYaw);
    const sinA = Math.sin(-boresightYaw);
    const usableH = h - 48;
    const usableW = w - 36;
    const ppm = Math.min(usableH / maxRangeM, usableW / (maxRangeM * 1.15));
    const cx = w * 0.5;
    const cy = h - 28;
    transformRef.current = {
      cx,
      cy,
      ppm,
      originX: 0,
      originY: 0,
      rotAngle: -boresightYaw,
    };
    const project = (egoX: number, egoY: number) => {
      // Rotate so boresight aligns with +u (forward UP).
      const fwd = egoX * cosA - egoY * sinA;
      const left = egoX * sinA + egoY * cosA;
      return {
        x: cx - left * ppm,
        y: cy - fwd * ppm,
        fwd,
        left,
      };
    };
    const projectDir = (dx: number, dy: number) => {
      const fwd = dx * cosA - dy * sinA;
      const left = dx * sinA + dy * cosA;
      return { sx: -left, sy: -fwd };
    };
    return { project, projectDir, cx, cy, ppm, cosA, sinA };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvasSize.w * dpr);
    canvas.height = Math.round(canvasSize.h * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Subtle radar-scope dark background.
    ctx.fillStyle = "#070b12";
    ctx.fillRect(0, 0, canvasSize.w, canvasSize.h);

    const { project, projectDir, cx, cy, ppm } = makeProjector(
      canvasSize.w,
      canvasSize.h
    );

    // 1) Camera FOV wedge in ego frame.
    const hfov = frame.camera_fov.hfov_rad;
    const camOrigin = project(frame.camera_fov.tx, frame.camera_fov.ty);
    const fovDist = maxRangeM * ppm * 1.15;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(camOrigin.x, camOrigin.y);
    // Canvas angle -PI/2 is UP (aligned with boresight).
    ctx.arc(
      camOrigin.x,
      camOrigin.y,
      fovDist,
      -Math.PI / 2 - hfov * 0.5,
      -Math.PI / 2 + hfov * 0.5
    );
    ctx.closePath();
    ctx.fillStyle = "rgba(56, 189, 248, 0.065)";
    ctx.fill();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.34)";
    ctx.lineWidth = 1.1;
    ctx.stroke();
    ctx.restore();

    // 2) Concentric range rings (highlight 50m calibrated reliable radar cutoff).
    const step = maxRangeM <= 60 ? 10 : 15;
    for (let r = step; r <= maxRangeM + 10; r += step) {
      if (r === 50) continue;
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, r * ppm, Math.PI, Math.PI * 2);
      ctx.strokeStyle = "rgba(100, 116, 139, 0.22)";
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = "#64748b";
      ctx.font = "10px 'JetBrains Mono', Consolas, monospace";
      ctx.fillText(`${r}m`, cx + 4, cy - r * ppm + 11);
      ctx.restore();
    }

    // Highlighted dashed 50m reliable radar cutoff ring.
    if (50 <= maxRangeM + 10) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, 50 * ppm, Math.PI, Math.PI * 2);
      ctx.strokeStyle = "rgba(239, 68, 68, 0.65)";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.fillStyle = "#f87171";
      ctx.font = "600 10px 'JetBrains Mono', Consolas, monospace";
      ctx.fillText("50m cutoff", cx + 6, cy - 50 * ppm - 4);
      ctx.restore();
    }

    // Cross axes.
    ctx.save();
    ctx.strokeStyle = "rgba(100, 116, 139, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx, 12);
    ctx.moveTo(12, cy);
    ctx.lineTo(canvasSize.w - 12, cy);
    ctx.stroke();
    ctx.restore();

    // 3) Unmatched camera-only bearing rays.
    for (const cf of frame.projected_conflicts) {
      if (cf.conflict_type !== "UNMATCHED_CAMERA_DETECTION") continue;
      const isSel = cf.conflict_id === selectedConflictId;
      const isHov = cf.conflict_id === hoveredId;
      const dx = Math.cos(cf.bearing_rad_ego);
      const dy = Math.sin(cf.bearing_rad_ego);
      const dir = projectDir(dx, dy);
      const rayLen = (isSel ? maxRangeM * 0.96 : maxRangeM * 0.7) * ppm;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(camOrigin.x, camOrigin.y);
      ctx.lineTo(camOrigin.x + dir.sx * rayLen, camOrigin.y + dir.sy * rayLen);
      ctx.strokeStyle = isSel ? "#facc15" : "#f43f5e";
      ctx.lineWidth = isSel ? 2.2 : isHov ? 1.8 : 1.0;
      ctx.globalAlpha = isSel ? 0.95 : isHov ? 0.85 : 0.38;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.restore();
    }

    // 4) Radar clusters & compensated Doppler velocity arrows.
    const drawCluster = (
      cl: (typeof frame.radar_clusters)[number],
      isSel: boolean
    ) => {
      const p = project(cl.ego_x, cl.ego_y);
      const linked = cl.linked_conflict_id
        ? conflictMap.get(cl.linked_conflict_id)
        : undefined;
      const ctype = linked?.conflict_type ?? "UNMATCHED_RADAR_IN_FRUSTUM";
      const isHov =
        cl.linked_conflict_id !== null && cl.linked_conflict_id === hoveredId;
      const isPrimary =
        cl.linked_conflict_id !== null &&
        cl.linked_conflict_id === primaryConflictId;

      const color = isSel ? "#facc15" : CONFLICT_COLORS[ctype];
      const baseR = Math.max(3.5, Math.min(8.5, 4.0 + (cl.max_rcs + 5) * 0.14));
      const r = isSel ? baseR + 2.2 : isHov ? baseR + 1.5 : baseR;

      // Velocity vector (vx_comp_ego, vy_comp_ego) scaled 1.6s lookahead.
      if (showVelocity && cl.speed_comp_mps >= 0.4) {
        const vDir = projectDir(cl.vx_comp_ego, cl.vy_comp_ego);
        const arrowLen = Math.min(54, Math.max(10, cl.speed_comp_mps * 1.4 * ppm));
        const norm = Math.hypot(vDir.sx, vDir.sy) || 1;
        const ex = p.x + (vDir.sx / norm) * arrowLen;
        const ey = p.y + (vDir.sy / norm) * arrowLen;
        ctx.save();
        ctx.strokeStyle = isSel ? "#facc15" : color;
        ctx.lineWidth = isSel ? 2.0 : 1.3;
        ctx.globalAlpha = isSel ? 0.95 : 0.72;
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(ex, ey);
        ctx.stroke();

        // Arrowhead.
        const ang = Math.atan2(ey - p.y, ex - p.x);
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 5 * Math.cos(ang - 0.5), ey - 5 * Math.sin(ang - 0.5));
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 5 * Math.cos(ang + 0.5), ey - 5 * Math.sin(ang + 0.5));
        ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      if (isSel) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r + 5, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(250, 204, 21, 0.75)";
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.globalAlpha = isSel || isHov || isPrimary ? 1.0 : 0.78;
      ctx.fill();
      ctx.lineWidth = isSel ? 1.8 : 1.0;
      ctx.strokeStyle = "#06090e";
      ctx.stroke();

      if (isSel || isHov) {
        const tag = `${shortConflictId(cl.linked_conflict_id)} ${cl.range_m.toFixed(1)}m`;
        ctx.font = "700 10.5px 'JetBrains Mono', Consolas, monospace";
        const tw = ctx.measureText(tag).width + 8;
        const tx = Math.max(6, Math.min(canvasSize.w - tw - 6, p.x + 10));
        const ty = Math.max(6, p.y - 16);
        ctx.fillStyle = "rgba(9, 13, 20, 0.92)";
        ctx.fillRect(tx, ty, tw, 15);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.strokeRect(tx, ty, tw, 15);
        ctx.fillStyle = isSel ? "#fef08a" : "#e2e8f0";
        ctx.fillText(tag, tx + 4, ty + 11);
      }
      ctx.restore();
    };

    let selectedCluster: (typeof frame.radar_clusters)[number] | null = null;
    for (const cl of frame.radar_clusters) {
      const isSel =
        cl.linked_conflict_id !== null &&
        cl.linked_conflict_id === selectedConflictId;
      if (isSel) {
        selectedCluster = cl;
      } else {
        drawCluster(cl, false);
      }
    }
    if (selectedCluster) drawCluster(selectedCluster, true);

    // 5) Ego vehicle marker.
    ctx.save();
    ctx.fillStyle = "#0f172a";
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.6;
    ctx.fillRect(cx - 6, cy - 10, 12, 20);
    ctx.strokeRect(cx - 6, cy - 10, 12, 20);
    ctx.beginPath();
    ctx.moveTo(cx, cy - 14);
    ctx.lineTo(cx - 4, cy - 9);
    ctx.lineTo(cx + 4, cy - 9);
    ctx.closePath();
    ctx.fillStyle = "#38bdf8";
    ctx.fill();
    ctx.restore();

    // HUD corner readout.
    ctx.save();
    ctx.fillStyle = "rgba(9, 13, 20, 0.8)";
    ctx.fillRect(8, 8, 224, 20);
    ctx.font = "600 10.5px 'JetBrains Mono', Consolas, monospace";
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(
      `FOV UP · ${((hfov * 180) / Math.PI).toFixed(0)}° · ego ${frame.frame_quality.ego_speed_mps.toFixed(1)}m/s`,
      14,
      21.5
    );
    ctx.restore();
  }, [
    canvasSize,
    frame,
    maxRangeM,
    showVelocity,
    selectedConflictId,
    primaryConflictId,
    hoveredId,
    conflictMap,
  ]);

  const hitTest = (clientX: number, clientY: number): string | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    const { project, projectDir } = makeProjector(canvasSize.w, canvasSize.h);

    let bestId: string | null = null;
    let bestDist = 14;
    for (const cl of frame.radar_clusters) {
      if (!cl.linked_conflict_id) continue;
      const p = project(cl.ego_x, cl.ego_y);
      const d = Math.hypot(p.x - mx, p.y - my);
      if (d < bestDist) {
        bestDist = d;
        bestId = cl.linked_conflict_id;
      }
    }
    if (bestId) return bestId;

    // Fallback: hit-test unmatched camera bearing rays.
    const camOrigin = project(frame.camera_fov.tx, frame.camera_fov.ty);
    const dxm = mx - camOrigin.x;
    const dym = my - camOrigin.y;
    if (Math.hypot(dxm, dym) > 16) {
      let bestRayDist = 10;
      for (const cf of frame.projected_conflicts) {
        if (cf.conflict_type !== "UNMATCHED_CAMERA_DETECTION") continue;
        const dir = projectDir(
          Math.cos(cf.bearing_rad_ego),
          Math.sin(cf.bearing_rad_ego)
        );
        const proj = dxm * dir.sx + dym * dir.sy;
        if (proj < 0) continue;
        const perp = Math.abs(dxm * dir.sy - dym * dir.sx);
        if (perp < bestRayDist) {
          bestRayDist = perp;
          bestId = cf.conflict_id;
        }
      }
    }
    return bestId;
  };

  const active = selectedConflictId
    ? conflictMap.get(selectedConflictId)
    : undefined;

  return (
    <section className="panel" aria-label="Bird's-Eye View Radar Viewport">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="panel-title">Synchronized BEV (Ego Frame)</h2>
          <span className="panel-meta">
            {maxRangeM}m scale
          </span>
        </div>
        <div className="layer-controls">
          <button
            type="button"
            className={`toggle-chip ${showVelocity ? "on" : ""}`}
            onClick={() => setShowVelocity((v) => !v)}
          >
            Doppler
          </button>
          {(["auto", "60", "85"] as BevRangeMode[]).map((mode) => (
            <button
              key={mode}
              type="button"
              className={`toggle-chip ${rangeMode === mode ? "on" : ""}`}
              onClick={() => setRangeMode(mode)}
            >
              {mode === "auto" ? "Auto" : `${mode}m`}
            </button>
          ))}
        </div>
      </div>

      <div className="viewport-frame" ref={containerRef}>
        <canvas
          ref={canvasRef}
          className="viewport-canvas"
          tabIndex={0}
          aria-label="Interactive bird's-eye view radar clusters and camera FOV"
          onClick={(e) => {
            const hit = hitTest(e.clientX, e.clientY);
            if (hit) onSelectConflict(hit);
          }}
          onMouseMove={(e) => {
            setHoveredId(hitTest(e.clientX, e.clientY));
          }}
          onMouseLeave={() => setHoveredId(null)}
        />
      </div>

      <div className="viewport-footer">
        <span>
          Size ∝ RCS · Arrow = compensated (vₓ, vᵧ)
        </span>
        <span>
          {hoveredId
            ? `Click → ${shortConflictId(hoveredId)}`
            : active?.ego_x !== null && active?.ego_x !== undefined
              ? `ego (${fmtNum(active.ego_x, 1)}, ${fmtNum(active.ego_y, 1)}) m`
              : active
                ? `bearing ${fmtNum((active.bearing_rad_ego * 180) / Math.PI, 1)}°`
                : "Click cluster to sync Camera"}
        </span>
      </div>
    </section>
  );
};
