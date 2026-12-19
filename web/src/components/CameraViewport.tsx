import React, { useEffect, useMemo, useRef, useState } from "react";
import type { FrameInspectionPayload, ProjectedConflictItem } from "../types";
import { CONFLICT_COLORS, fmtNum, shortConflictId } from "../utils";

interface CameraViewportProps {
  frame: FrameInspectionPayload;
  primaryConflictId: string | null;
  selectedConflictId: string | null;
  onSelectConflict: (conflictId: string) => void;
}

interface DrawRect {
  x: number;
  y: number;
  w: number;
  h: number;
  scale: number;
}

function computeFitRect(
  cw: number,
  ch: number,
  iw: number,
  ih: number
): DrawRect {
  const scale = Math.min(cw / Math.max(1, iw), ch / Math.max(1, ih));
  const w = iw * scale;
  const h = ih * scale;
  return {
    x: (cw - w) * 0.5,
    y: (ch - h) * 0.5,
    w,
    h,
    scale,
  };
}

function drawCrosshair(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  radius: number,
  color: string,
  lineWidth: number
): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x - radius - 5, y);
  ctx.lineTo(x + radius + 5, y);
  ctx.moveTo(x, y - radius - 5);
  ctx.lineTo(x, y + radius + 5);
  ctx.stroke();
  ctx.restore();
}

export const CameraViewport: React.FC<CameraViewportProps> = ({
  frame,
  primaryConflictId,
  selectedConflictId,
  onSelectConflict,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const fitRef = useRef<DrawRect>({ x: 0, y: 0, w: 1, h: 1, scale: 1 });

  const [imgLoadedUrl, setImgLoadedUrl] = useState<string | null>(null);
  const [imgError, setImgError] = useState(false);
  const [canvasSize, setCanvasSize] = useState({ w: 720, h: 410 });
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const [showDetections, setShowDetections] = useState(true);
  const [showRadar, setShowRadar] = useState(true);
  const [showConflicts, setShowConflicts] = useState(true);
  const [showLabels, setShowLabels] = useState(true);

  const detToConflict = useMemo(() => {
    const map = new Map<string, string>();
    for (const c of frame.projected_conflicts) {
      if (c.detection_id) map.set(c.detection_id, c.conflict_id);
    }
    return map;
  }, [frame.projected_conflicts]);

  const conflictMap = useMemo(() => {
    const map = new Map<string, ProjectedConflictItem>();
    for (const c of frame.projected_conflicts) map.set(c.conflict_id, c);
    return map;
  }, [frame.projected_conflicts]);

  // Load camera frame JPEG.
  useEffect(() => {
    let cancelled = false;
    setImgError(false);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (!cancelled) {
        imgRef.current = img;
        setImgLoadedUrl(frame.raw_image_url);
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        setImgError(true);
      }
    };
    img.src = frame.raw_image_url;
    return () => {
      cancelled = true;
    };
  }, [frame.raw_image_url]);

  // Track container size cleanly.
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

  // Draw camera frame & synchronized vector overlays.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvasSize.w * dpr);
    canvas.height = Math.round(canvasSize.h * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#06090e";
    ctx.fillRect(0, 0, canvasSize.w, canvasSize.h);

    const fit = computeFitRect(
      canvasSize.w,
      canvasSize.h,
      frame.image_width,
      frame.image_height
    );
    fitRef.current = fit;

    const toX = (px: number) => fit.x + px * fit.scale;
    const toY = (py: number) => fit.y + py * fit.scale;

    if (imgRef.current && imgLoadedUrl === frame.raw_image_url) {
      ctx.drawImage(imgRef.current, fit.x, fit.y, fit.w, fit.h);
    } else if (imgError) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px monospace";
      ctx.textAlign = "center";
      ctx.fillText(
        "Raw camera image unavailable on disk",
        canvasSize.w * 0.5,
        canvasSize.h * 0.5
      );
      ctx.textAlign = "start";
    }

    // 1) 2D RT-DETRv2 detector boxes (emerald green).
    if (showDetections) {
      for (const box of frame.detector_boxes) {
        const bx = toX(box.x1);
        const by = toY(box.y1);
        const bw = (box.x2 - box.x1) * fit.scale;
        const bh = (box.y2 - box.y1) * fit.scale;
        ctx.save();
        ctx.strokeStyle = "#10b981";
        ctx.lineWidth = 1.6;
        ctx.strokeRect(bx, by, bw, bh);
        if (showLabels) {
          const text = `${box.class_name} ${box.score.toFixed(2)}`;
          ctx.font = "600 10px 'JetBrains Mono', Consolas, monospace";
          const tw = ctx.measureText(text).width + 6;
          const ly = Math.max(fit.y, by - 14);
          ctx.fillStyle = "rgba(6, 78, 59, 0.85)";
          ctx.fillRect(bx, ly, tw, 13);
          ctx.fillStyle = "#ecfdf5";
          ctx.fillText(text, bx + 3, ly + 10);
        }
        ctx.restore();
      }
    }

    // 2) Projected conflict ROIs (unmatched radar/camera).
    if (showConflicts) {
      for (const cf of frame.projected_conflicts) {
        if (
          cf.conflict_type === "CROSS_MODAL_MATCH" &&
          cf.conflict_id !== selectedConflictId &&
          cf.conflict_id !== hoveredId
        ) {
          continue;
        }
        const rx = toX(cf.roi_x1);
        const ry = toY(cf.roi_y1);
        const rw = (cf.roi_x2 - cf.roi_x1) * fit.scale;
        const rh = (cf.roi_y2 - cf.roi_y1) * fit.scale;
        const color = CONFLICT_COLORS[cf.conflict_type];
        const isSel = cf.conflict_id === selectedConflictId;
        const isHov = cf.conflict_id === hoveredId;

        ctx.save();
        ctx.strokeStyle = isSel ? "#facc15" : color;
        ctx.lineWidth = isSel ? 2.6 : isHov ? 2.1 : 1.3;
        if (!isSel && cf.conflict_type === "UNMATCHED_RADAR_IN_FRUSTUM") {
          ctx.setLineDash([4, 3]);
        }
        ctx.globalAlpha = isSel ? 1.0 : isHov ? 0.95 : 0.72;
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.restore();
      }
    }

    // 3) Projected radar cluster markers (click targets).
    if (showRadar) {
      for (const cl of frame.radar_clusters) {
        const cx = toX(cl.u_center);
        const cy = toY(cl.v_center);
        const linked = cl.linked_conflict_id
          ? conflictMap.get(cl.linked_conflict_id)
          : undefined;
        const ctype = linked?.conflict_type ?? "UNMATCHED_RADAR_IN_FRUSTUM";
        const isSel =
          cl.linked_conflict_id !== null &&
          cl.linked_conflict_id === selectedConflictId;
        const isHov =
          cl.linked_conflict_id !== null && cl.linked_conflict_id === hoveredId;
        const isPrimary =
          cl.linked_conflict_id !== null &&
          cl.linked_conflict_id === primaryConflictId;

        if (isSel) continue; // draw selected last on top
        const color = CONFLICT_COLORS[ctype];
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, isHov ? 6.5 : isPrimary ? 5.5 : 4.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = isHov || isPrimary ? 0.95 : 0.78;
        ctx.fill();
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = "#090d14";
        ctx.stroke();

        if (showLabels && (isHov || isPrimary)) {
          const lbl = `${cl.range_m.toFixed(1)}m · ${cl.speed_comp_mps.toFixed(1)}m/s`;
          ctx.font = "600 10px 'JetBrains Mono', Consolas, monospace";
          const tw = ctx.measureText(lbl).width + 6;
          const tx = Math.min(fit.x + fit.w - tw - 2, cx + 8);
          const ty = Math.max(fit.y + 2, cy - 16);
          ctx.fillStyle = "rgba(9, 13, 20, 0.85)";
          ctx.fillRect(tx, ty, tw, 14);
          ctx.fillStyle = color;
          ctx.fillText(lbl, tx + 3, ty + 10.5);
        }
        ctx.restore();
      }
    }

    // 4) Draw active selected conflict on top with crisp yellow reticle.
    const active = selectedConflictId
      ? conflictMap.get(selectedConflictId)
      : undefined;
    if (active) {
      const rx = toX(active.roi_x1);
      const ry = toY(active.roi_y1);
      const rw = (active.roi_x2 - active.roi_x1) * fit.scale;
      const rh = (active.roi_y2 - active.roi_y1) * fit.scale;

      ctx.save();
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.6;
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.fillStyle = "rgba(250, 204, 21, 0.12)";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.restore();

      const tx = toX(active.u);
      const ty = toY(active.v);
      drawCrosshair(ctx, tx, ty, 10, "#facc15", 2.2);

      const tagParts = [shortConflictId(active.conflict_id)];
      if (active.range_m !== null) tagParts.push(`${active.range_m.toFixed(1)}m`);
      if (active.speed_comp_mps !== null)
        tagParts.push(`${active.speed_comp_mps.toFixed(1)}m/s`);
      if (active.max_rcs !== null)
        tagParts.push(`${active.max_rcs.toFixed(1)}dBsm`);
      if (active.class_name) tagParts.push(active.class_name);
      const tag = tagParts.join(" · ");

      ctx.save();
      ctx.font = "700 11px 'JetBrains Mono', Consolas, monospace";
      const tw = ctx.measureText(tag).width + 10;
      const lx = Math.max(fit.x + 2, Math.min(fit.x + fit.w - tw - 2, rx));
      const ly = Math.max(fit.y + 2, ry - 20);
      ctx.fillStyle = "rgba(9, 13, 20, 0.92)";
      ctx.fillRect(lx, ly, tw, 17);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 1;
      ctx.strokeRect(lx, ly, tw, 17);
      ctx.fillStyle = "#fef08a";
      ctx.fillText(tag, lx + 5, ly + 12.2);
      ctx.restore();
    }

    // Top-left minimal HUD stamp inside camera view.
    ctx.save();
    ctx.fillStyle = "rgba(9, 13, 20, 0.78)";
    ctx.fillRect(fit.x + 8, fit.y + 8, 250, 20);
    ctx.font = "600 10.5px 'JetBrains Mono', Consolas, monospace";
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(
      `${frame.channel} · ${frame.image_width}×${frame.image_height} · luma ${frame.frame_quality.mean_luma.toFixed(1)}`,
      fit.x + 14,
      fit.y + 21.5
    );
    ctx.restore();
  }, [
    canvasSize,
    frame,
    imgLoadedUrl,
    imgError,
    showDetections,
    showRadar,
    showConflicts,
    showLabels,
    selectedConflictId,
    primaryConflictId,
    hoveredId,
    conflictMap,
  ]);

  const hitTest = (clientX: number, clientY: number): string | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const fit = fitRef.current;
    if (x < fit.x || x > fit.x + fit.w || y < fit.y || y > fit.y + fit.h) {
      return null;
    }
    const imgX = (x - fit.x) / fit.scale;
    const imgY = (y - fit.y) / fit.scale;

    // 1) Nearest radar cluster marker within 14 canvas px.
    let bestId: string | null = null;
    let bestDist = 14 / fit.scale;
    for (const cl of frame.radar_clusters) {
      if (!cl.linked_conflict_id) continue;
      const d = Math.hypot(cl.u_center - imgX, cl.v_center - imgY);
      if (d < bestDist) {
        bestDist = d;
        bestId = cl.linked_conflict_id;
      }
    }
    if (bestId) return bestId;

    // 2) Smallest containing conflict ROI.
    let bestArea = Infinity;
    for (const cf of frame.projected_conflicts) {
      if (
        imgX >= cf.roi_x1 &&
        imgX <= cf.roi_x2 &&
        imgY >= cf.roi_y1 &&
        imgY <= cf.roi_y2
      ) {
        const area = (cf.roi_x2 - cf.roi_x1) * (cf.roi_y2 - cf.roi_y1);
        if (area < bestArea) {
          bestArea = area;
          bestId = cf.conflict_id;
        }
      }
    }
    if (bestId) return bestId;

    // 3) Containing detector box mapped to its conflict.
    for (const box of frame.detector_boxes) {
      if (imgX >= box.x1 && imgX <= box.x2 && imgY >= box.y1 && imgY <= box.y2) {
        const mapped = detToConflict.get(box.detection_id);
        if (mapped) return mapped;
      }
    }
    return null;
  };

  const active = selectedConflictId
    ? conflictMap.get(selectedConflictId)
    : undefined;

  return (
    <section className="panel" aria-label="Camera Overlay Viewport">
      <div className="panel-header">
        <div className="panel-title-group">
          <h2 className="panel-title">Camera Projection Overlay</h2>
          <span className="panel-meta">
            {frame.scene_name} · {frame.location}
          </span>
        </div>
        <div className="layer-controls">
          <button
            type="button"
            className={`toggle-chip ${showDetections ? "on" : ""}`}
            onClick={() => setShowDetections((v) => !v)}
          >
            Detections ({frame.detector_boxes.length})
          </button>
          <button
            type="button"
            className={`toggle-chip ${showRadar ? "on" : ""}`}
            onClick={() => setShowRadar((v) => !v)}
          >
            Radar ({frame.radar_clusters.length})
          </button>
          <button
            type="button"
            className={`toggle-chip ${showConflicts ? "on" : ""}`}
            onClick={() => setShowConflicts((v) => !v)}
          >
            ROIs
          </button>
          <button
            type="button"
            className={`toggle-chip ${showLabels ? "on" : ""}`}
            onClick={() => setShowLabels((v) => !v)}
          >
            Labels
          </button>
        </div>
      </div>

      <div className="viewport-frame" ref={containerRef}>
        <canvas
          ref={canvasRef}
          className="viewport-canvas"
          tabIndex={0}
          aria-label="Clickable projected radar and camera detection overlay"
          onClick={(e) => {
            const hit = hitTest(e.clientX, e.clientY);
            if (hit) onSelectConflict(hit);
          }}
          onMouseMove={(e) => {
            const hit = hitTest(e.clientX, e.clientY);
            setHoveredId(hit);
          }}
          onMouseLeave={() => setHoveredId(null)}
        />
      </div>

      <div className="viewport-footer">
        <div className="legend-row">
          <span className="legend-item">
            <span className="legend-box" style={{ background: "#10b981" }} />
            Camera box
          </span>
          <span className="legend-item">
            <span className="legend-box" style={{ background: "#f97316" }} />
            Unmatched radar
          </span>
          <span className="legend-item">
            <span className="legend-box" style={{ background: "#f43f5e" }} />
            Unmatched camera
          </span>
          <span className="legend-item">
            <span className="legend-box" style={{ background: "#22d3ee" }} />
            Match
          </span>
          <span className="legend-item">
            <span className="legend-box" style={{ background: "#facc15" }} />
            Selected
          </span>
        </div>
        <span>
          {hoveredId
            ? `Click → ${shortConflictId(hoveredId)}`
            : active
              ? `Active ${shortConflictId(active.conflict_id)} (${fmtNum(active.u, 0)}, ${fmtNum(active.v, 0)} px)`
              : "Click any marker or ROI to sync BEV"}
        </span>
      </div>
    </section>
  );
};
