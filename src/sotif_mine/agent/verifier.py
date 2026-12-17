"""Deterministic Geometric Verifier rendering exact projected radar/camera overlays."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import duckdb
from PIL import Image, ImageDraw, ImageFont

from sotif_mine.agent.schemas import (
    AbstentionConfig,
    AbstentionReason,
    FrameQualitySignals,
    MeasuredRadarTelemetry,
    VerificationPacket,
)
from sotif_mine.config import RUNTIME_DIR, assert_runtime_path_allowed
from sotif_mine.indexing.siglip_indexer import compute_conflict_salience

DEFAULT_VERIFIER_CACHE_DIR: Path = RUNTIME_DIR / "verifier_cache"


def _resolve_image_path(
    extracted_root: Path,
    dataset_version: str,
    filename: str,
) -> Path:
    """Resolve raw camera image path under `extracted_root`."""
    candidates = [
        extracted_root / dataset_version / filename,
        extracted_root / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return assert_runtime_path_allowed(cand)
    raise FileNotFoundError(
        f"Camera image not found for dataset_version={dataset_version!r}, filename={filename!r} "
        f"under {extracted_root}"
    )


def _row_to_telemetry(row: tuple[Any, ...]) -> MeasuredRadarTelemetry:
    return MeasuredRadarTelemetry(
        conflict_id=str(row[0]),
        conflict_type=row[1],
        cluster_id=str(row[2]) if row[2] is not None else None,
        detection_id=str(row[3]) if row[3] is not None else None,
        detected_class=row[4],
        det_score=float(row[5]) if row[5] is not None else None,
        u_px=float(row[6]),
        v_px=float(row[7]),
        roi_xyxy=(float(row[8]), float(row[9]), float(row[10]), float(row[11])),
        range_m=float(row[12]) if row[12] is not None else None,
        depth_m=float(row[13]) if row[13] is not None else None,
        ego_x_m=float(row[14]) if row[14] is not None else None,
        ego_y_m=float(row[15]) if row[15] is not None else None,
        vx_comp_mps=float(row[16]) if row[16] is not None else None,
        vy_comp_mps=float(row[17]) if row[17] is not None else None,
        speed_comp_mps=float(row[18]) if row[18] is not None else None,
        radial_vel_mps=float(row[19]) if row[19] is not None else None,
        max_rcs_dbsm=float(row[20]) if row[20] is not None else None,
        mean_rcs_dbsm=float(row[21]) if row[21] is not None else None,
        cluster_point_count=int(row[22]) if row[22] is not None else None,
        valid_point_count=int(row[23]) if row[23] is not None else None,
        invalid_point_count=int(row[24]) if row[24] is not None else None,
        dominant_invalid_state=int(row[25]) if row[25] is not None else None,
        dominant_ambig_state=int(row[26]) if row[26] is not None else None,
        dominant_dyn_prop=int(row[27]) if row[27] is not None else None,
        nearest_det_dist_px=float(row[28]) if row[28] is not None else None,
    )


def _telemetry_salience_dict(tel: MeasuredRadarTelemetry) -> dict[str, Any]:
    return {
        "conflict_id": tel.conflict_id,
        "conflict_type": tel.conflict_type,
        "class_name": tel.detected_class,
        "det_score": tel.det_score,
        "roi_x1": tel.roi_xyxy[0],
        "roi_y1": tel.roi_xyxy[1],
        "roi_x2": tel.roi_xyxy[2],
        "roi_y2": tel.roi_xyxy[3],
        "range_m": tel.range_m,
        "speed_comp_mps": tel.speed_comp_mps,
        "max_rcs": tel.max_rcs_dbsm,
        "cluster_point_count": tel.cluster_point_count,
        "valid_point_count": tel.valid_point_count,
        "dominant_invalid_state": tel.dominant_invalid_state,
    }


def compute_verifier_abstention_triggers(
    frame_quality: FrameQualitySignals,
    target_conflict: MeasuredRadarTelemetry,
    config: AbstentionConfig,
) -> list[AbstentionReason]:
    """Compute deterministic physical/signal abstention triggers from observable signals."""
    triggers: list[AbstentionReason] = []

    if (
        target_conflict.conflict_type == "UNMATCHED_RADAR_IN_FRUSTUM"
        and target_conflict.range_m is not None
        and target_conflict.range_m > config.max_reliable_radar_range_m
    ):
        triggers.append("BEYOND_RELIABLE_RANGE")

    low_luma = frame_quality.mean_luma < config.min_visual_luma
    dark_extreme = (
        frame_quality.dark_pixel_ratio > config.max_dark_pixel_ratio_with_low_luma
        and frame_quality.mean_luma < config.low_luma_with_dark_ratio
    )
    high_glare = frame_quality.glare_ratio > config.max_glare_ratio
    extreme_blur = frame_quality.blur_laplacian < config.min_blur_laplacian
    if low_luma or dark_extreme or high_glare or extreme_blur:
        triggers.append("LOW_VISUAL_QUALITY")

    if (
        target_conflict.conflict_type == "UNMATCHED_RADAR_IN_FRUSTUM"
        and target_conflict.valid_point_count == 0
        and (
            frame_quality.mean_luma < 30.0
            or (target_conflict.range_m is not None and target_conflict.range_m > 40.0)
        )
    ):
        triggers.append("LOW_RADAR_QUALITY")

    return triggers


def _format_hud_lines(
    channel: str,
    fq: FrameQualitySignals,
    target: MeasuredRadarTelemetry,
) -> list[str]:
    line1 = (
        f"TARGET {target.conflict_id} | {target.conflict_type} | "
        f"ch={channel} | luma={fq.mean_luma:.1f} glare={fq.glare_ratio:.3f} "
        f"ego_v={fq.ego_speed_mps:.2f}m/s"
    )
    if target.range_m is not None:
        spd = f"{target.speed_comp_mps:.2f}" if target.speed_comp_mps is not None else "NA"
        vx = f"{target.vx_comp_mps:.2f}" if target.vx_comp_mps is not None else "NA"
        vy = f"{target.vy_comp_mps:.2f}" if target.vy_comp_mps is not None else "NA"
        rcs = f"{target.max_rcs_dbsm:.1f}" if target.max_rcs_dbsm is not None else "NA"
        pts = (
            f"{target.valid_point_count}/{target.cluster_point_count}"
            if target.cluster_point_count is not None
            else "NA"
        )
        line2 = (
            f"range={target.range_m:.2f}m | speed={spd}m/s (vx={vx}, vy={vy}) | "
            f"max_rcs={rcs}dBsm | valid/pts={pts} | inv={target.dominant_invalid_state} "
            f"ambig={target.dominant_ambig_state} | uv=({target.u_px:.1f},{target.v_px:.1f})"
        )
    else:
        score = f"{target.det_score:.2f}" if target.det_score is not None else "NA"
        line2 = (
            f"class={target.detected_class} score={score} | NO MATCHED RADAR CLUSTER | "
            f"uv=({target.u_px:.1f},{target.v_px:.1f})"
        )
    return [line1, line2]


def _draw_crosshair(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    *,
    radius: int,
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        outline=color,
        width=width,
    )
    draw.line((x - radius - 4, y, x + radius + 4, y), fill=color, width=width)
    draw.line((x, y - radius - 4, x, y + radius + 4), fill=color, width=width)


class DeterministicGeometricVerifier:
    """Renders exact projected radar overlays/crops and verifies observable telemetry."""

    def __init__(
        self,
        runtime_db_path: Path,
        extracted_root: Path,
        *,
        output_dir: Path | None = None,
        abstention_config: AbstentionConfig | None = None,
        det_score_threshold: float = 0.45,
        overlay_max_width: int = 960,
        roi_max_side: int = 448,
    ) -> None:
        self.runtime_db_path = assert_runtime_path_allowed(runtime_db_path)
        self.extracted_root = assert_runtime_path_allowed(extracted_root)
        self.output_dir = assert_runtime_path_allowed(
            output_dir if output_dir is not None else DEFAULT_VERIFIER_CACHE_DIR
        )
        self.abstention_config = (
            abstention_config if abstention_config is not None else AbstentionConfig()
        )
        self.det_score_threshold = float(det_score_threshold)
        self.overlay_max_width = int(overlay_max_width)
        self.roi_max_side = int(roi_max_side)

    def verify(
        self,
        sample_data_token: str,
        *,
        target_conflict_id: str | None = None,
        preferred_conflict_types: list[str] | None = None,
        render_images: bool = True,
    ) -> VerificationPacket:
        """Load runtime signals for `sample_data_token` and render exact verification images."""
        conn = duckdb.connect(str(self.runtime_db_path), read_only=True)
        try:
            frame_row = conn.execute(
                """
                SELECT
                    cf.sample_data_token, cf.sample_token, cf.scene_token, cf.dataset_version,
                    cf.channel, cf.filename, cf.width, cf.height,
                    cf.mean_luma, cf.glare_ratio, cf.dark_pixel_ratio, cf.blur_laplacian,
                    ep.speed_mps, ep.yaw_rate_rad_s, ep.accel_mps2
                FROM camera_frames cf
                JOIN ego_poses ep ON ep.ego_pose_token = cf.ego_pose_token
                WHERE cf.sample_data_token = ?;
                """,
                [sample_data_token],
            ).fetchone()
            if frame_row is None:
                raise KeyError(f"Unknown sample_data_token in runtime DB: {sample_data_token}")

            det_rows = conn.execute(
                """
                SELECT detection_id, class_name, score, x1, y1, x2, y2
                FROM detector_boxes_2d
                WHERE sample_data_token = ?
                  AND class_name IS NOT NULL
                  AND score >= ?
                ORDER BY score DESC, detection_id;
                """,
                [sample_data_token, self.det_score_threshold],
            ).fetchall()

            cluster_rows = conn.execute(
                """
                SELECT cluster_id, u_center, v_center, range_m, speed_comp_mps, max_rcs,
                       valid_point_count, cluster_point_count
                FROM radar_clusters
                WHERE sample_data_token = ?
                ORDER BY cluster_id;
                """,
                [sample_data_token],
            ).fetchall()

            conflict_rows = conn.execute(
                """
                SELECT
                    conflict_id, conflict_type, cluster_id, detection_id,
                    class_name, det_score, u, v, roi_x1, roi_y1, roi_x2, roi_y2,
                    range_m, depth_m, ego_x, ego_y, vx_comp_ego, vy_comp_ego,
                    speed_comp_mps, radial_vel_mps, max_rcs, mean_rcs,
                    cluster_point_count, valid_point_count, invalid_point_count,
                    dominant_invalid_state, dominant_ambig_state, dominant_dyn_prop,
                    nearest_det_dist_px
                FROM projected_conflicts
                WHERE sample_data_token = ?
                ORDER BY conflict_id;
                """,
                [sample_data_token],
            ).fetchall()
        finally:
            conn.close()

        dataset_version = str(frame_row[3])
        channel = str(frame_row[4])
        filename = str(frame_row[5])
        width = int(frame_row[6])
        height = int(frame_row[7])

        frame_quality = FrameQualitySignals(
            mean_luma=float(frame_row[8]),
            glare_ratio=float(frame_row[9]),
            dark_pixel_ratio=float(frame_row[10]),
            blur_laplacian=float(frame_row[11]),
            ego_speed_mps=float(frame_row[12]),
            ego_yaw_rate_rad_s=float(frame_row[13]),
            ego_accel_mps2=float(frame_row[14]),
        )

        conflicts = [_row_to_telemetry(r) for r in conflict_rows]
        if not conflicts:
            raise ValueError(
                f"Frame {sample_data_token} has zero projected_conflicts rows to verify."
            )

        target_conflict = self._select_target_conflict(
            conflicts,
            target_conflict_id=target_conflict_id,
            preferred_conflict_types=preferred_conflict_types,
        )
        nearby = [c for c in conflicts if c.conflict_id != target_conflict.conflict_id]
        nearby.sort(
            key=lambda c: (-compute_conflict_salience(_telemetry_salience_dict(c)), c.conflict_id)
        )
        nearby = nearby[:6]

        raw_image_path = _resolve_image_path(self.extracted_root, dataset_version, filename)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_cf_tag = target_conflict.conflict_id.replace(":", "_")
        overlay_path = assert_runtime_path_allowed(
            self.output_dir / f"{safe_cf_tag}_overlay.jpg"
        )
        roi_crop_path = assert_runtime_path_allowed(
            self.output_dir / f"{safe_cf_tag}_roi.jpg"
        )

        if render_images:
            self._render_visual_artifacts(
                raw_image_path=raw_image_path,
                overlay_path=overlay_path,
                roi_crop_path=roi_crop_path,
                width=width,
                height=height,
                channel=channel,
                frame_quality=frame_quality,
                det_rows=det_rows,
                cluster_rows=cluster_rows,
                target=target_conflict,
            )

        triggers = compute_verifier_abstention_triggers(
            frame_quality, target_conflict, self.abstention_config
        )
        proj_pts_count = sum(int(c[7]) for c in cluster_rows)

        return VerificationPacket(
            sample_data_token=str(frame_row[0]),
            sample_token=str(frame_row[1]),
            scene_token=str(frame_row[2]),
            dataset_version=dataset_version,
            channel=channel,
            image_width=width,
            image_height=height,
            raw_image_path=str(raw_image_path),
            overlay_image_path=str(overlay_path),
            roi_crop_image_path=str(roi_crop_path),
            frame_quality=frame_quality,
            target_conflict=target_conflict,
            nearby_conflicts=nearby,
            detector_boxes_count=len(det_rows),
            projected_radar_points_count=proj_pts_count,
            abstention_triggers=triggers,
        )

    @staticmethod
    def _select_target_conflict(
        conflicts: list[MeasuredRadarTelemetry],
        *,
        target_conflict_id: str | None,
        preferred_conflict_types: list[str] | None,
    ) -> MeasuredRadarTelemetry:
        if target_conflict_id is not None:
            for cf in conflicts:
                if cf.conflict_id == target_conflict_id:
                    return cf
            raise KeyError(f"Conflict ID {target_conflict_id!r} not found in frame conflicts")

        pool = conflicts
        if preferred_conflict_types:
            filtered = [c for c in conflicts if c.conflict_type in preferred_conflict_types]
            if filtered:
                pool = filtered

        non_match = [c for c in pool if c.conflict_type != "CROSS_MODAL_MATCH"]
        candidates = non_match if non_match else pool
        return max(
            candidates,
            key=lambda c: (compute_conflict_salience(_telemetry_salience_dict(c)), c.conflict_id),
        )

    def _render_visual_artifacts(
        self,
        *,
        raw_image_path: Path,
        overlay_path: Path,
        roi_crop_path: Path,
        width: int,
        height: int,
        channel: str,
        frame_quality: FrameQualitySignals,
        det_rows: list[tuple[Any, ...]],
        cluster_rows: list[tuple[Any, ...]],
        target: MeasuredRadarTelemetry,
    ) -> None:
        font = ImageFont.load_default()
        with Image.open(raw_image_path) as im:
            rgb = im.convert("RGB")

        # 1) Full annotated overlay image (downscaled to overlay_max_width).
        scale = min(1.0, float(self.overlay_max_width) / float(max(1, width)))
        ov_w = max(1, int(round(width * scale)))
        ov_h = max(1, int(round(height * scale)))
        overlay_img = rgb.resize((ov_w, ov_h), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(overlay_img)

        # Draw 2D detector boxes in green.
        for _det_id, cls_name, score, x1, y1, x2, y2 in det_rows:
            sx1, sy1 = float(x1) * scale, float(y1) * scale
            sx2, sy2 = float(x2) * scale, float(y2) * scale
            draw.rectangle((sx1, sy1, sx2, sy2), outline=(0, 220, 90), width=2)
            label = f"{cls_name} {float(score):.2f}"
            draw.rectangle(
                (sx1, max(0.0, sy1 - 12), sx1 + 6 * len(label) + 4, sy1),
                fill=(0, 110, 45),
            )
            draw.text((sx1 + 2, max(0.0, sy1 - 11)), label, fill=(255, 255, 255), font=font)

        # Draw all radar clusters in cyan.
        for cl_id, cu, cv, crange, _cspd, _crcs, _cv, _cp in cluster_rows:
            if str(cl_id) == target.cluster_id:
                continue
            sx, sy = float(cu) * scale, float(cv) * scale
            _draw_crosshair(draw, sx, sy, radius=5, color=(0, 210, 255), width=2)
            draw.text((sx + 7, sy - 6), f"{float(crange):.1f}m", fill=(0, 230, 255), font=font)

        # Highlight target conflict ROI + crosshair in bold red/yellow.
        rx1, ry1, rx2, ry2 = target.roi_xyxy
        draw.rectangle(
            (rx1 * scale, ry1 * scale, rx2 * scale, ry2 * scale),
            outline=(255, 45, 45),
            width=3,
        )
        _draw_crosshair(
            draw,
            target.u_px * scale,
            target.v_px * scale,
            radius=9,
            color=(255, 220, 0),
            width=2,
        )

        # Top-left dark telemetry HUD banner.
        hud_lines = _format_hud_lines(channel, frame_quality, target)
        draw.rectangle((0, 0, ov_w, 30), fill=(12, 16, 22))
        draw.text((6, 3), hud_lines[0], fill=(240, 245, 255), font=font)
        draw.text((6, 16), hud_lines[1], fill=(255, 215, 90), font=font)
        overlay_img.save(overlay_path, format="JPEG", quality=90)

        # 2) 1.4x padded ROI crop around target conflict.
        roi_w = max(24.0, rx2 - rx1)
        roi_h = max(24.0, ry2 - ry1)
        cx = 0.5 * (rx1 + rx2)
        cy = 0.5 * (ry1 + ry2)
        half_w = 0.70 * roi_w
        half_h = 0.70 * roi_h
        crop_x1 = max(0, int(math.floor(cx - half_w)))
        crop_y1 = max(0, int(math.floor(cy - half_h)))
        crop_x2 = min(width, int(math.ceil(cx + half_w)))
        crop_y2 = min(height, int(math.ceil(cy + half_h)))
        if crop_x2 <= crop_x1:
            crop_x1, crop_x2 = 0, width
        if crop_y2 <= crop_y1:
            crop_y1, crop_y2 = 0, height

        crop_img = rgb.crop((crop_x1, crop_y1, crop_x2, crop_y2))
        cw, ch = crop_img.size
        cscale = float(self.roi_max_side) / float(max(1, cw, ch))
        new_cw = max(1, int(round(cw * cscale)))
        new_ch = max(1, int(round(ch * cscale)))
        crop_resized = crop_img.resize((new_cw, new_ch), Image.Resampling.BILINEAR)
        cdraw = ImageDraw.Draw(crop_resized)

        # Draw detector boxes overlapping crop in green.
        for _det_id, cls_name, score, x1, y1, x2, y2 in det_rows:
            if (
                float(x2) < crop_x1
                or float(x1) > crop_x2
                or float(y2) < crop_y1
                or float(y1) > crop_y2
            ):
                continue
            bx1 = (float(x1) - crop_x1) * cscale
            by1 = (float(y1) - crop_y1) * cscale
            bx2 = (float(x2) - crop_x1) * cscale
            by2 = (float(y2) - crop_y1) * cscale
            cdraw.rectangle((bx1, by1, bx2, by2), outline=(0, 220, 90), width=2)
            cdraw.text(
                (max(2.0, bx1 + 2), max(2.0, by1 + 2)),
                f"{cls_name} {float(score):.2f}",
                fill=(0, 255, 110),
                font=font,
            )

        # Draw target ROI rectangle & projected point crosshair in crop coordinates.
        trx1 = (rx1 - crop_x1) * cscale
        try1 = (ry1 - crop_y1) * cscale
        trx2 = (rx2 - crop_x1) * cscale
        try2 = (ry2 - crop_y1) * cscale
        cdraw.rectangle((trx1, try1, trx2, try2), outline=(255, 45, 45), width=3)
        tu = (target.u_px - crop_x1) * cscale
        tv = (target.v_px - crop_y1) * cscale
        _draw_crosshair(cdraw, tu, tv, radius=10, color=(255, 220, 0), width=2)
        crop_resized.save(roi_crop_path, format="JPEG", quality=92)
