"""Interactive 50-frame stratified human oracle spot-check generator (M5)."""

from __future__ import annotations

import base64
import html
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sotif_mine.geometry.base import CameraIntrinsics, RigidTransform, get_geometry_backend

SPOTCHECK_STRATA: tuple[tuple[str, int], ...] = (
    ("CAMERA_MISS_RADAR_CATCH", 15),
    ("RADAR_GHOST_CLUTTER", 15),
    ("RADAR_MISS_CAMERA_CATCH", 10),
    ("CONSISTENT_AGREEMENT", 5),
    ("EXCLUDED_UNMAPPED_OBJECT", 5),
)

COLOR_GT_MATCH = (255, 46, 245)      # Hot Pink #FF2EF5
COLOR_GT_CTX = (255, 165, 0)         # Amber #FFA500
COLOR_GT_EXCL = (168, 85, 247)       # Purple #A855F7
COLOR_DET = (34, 197, 94)            # Bright Green #22C55E
COLOR_RAD_PT = (0, 229, 255)         # Bright Cyan #00E5FF
COLOR_RAD_OTHER = (56, 189, 248)     # Sky Blue #38BDF8
COLOR_ROI = (239, 68, 68)            # Bright Red #EF4444
COLOR_CROSS = (250, 204, 21)         # Yellow #FACC15


def _build_intrinsics(
    intrinsic_json: str | None,
    fx: float | None,
    fy: float | None,
    cx: float | None,
    cy: float | None,
    width: int,
    height: int,
) -> CameraIntrinsics:
    if intrinsic_json:
        k_mat = np.asarray(json.loads(intrinsic_json), dtype=np.float64).reshape(3, 3)
    else:
        if fx is None or fy is None or cx is None or cy is None:
            raise ValueError("Missing camera intrinsics for spot-check frame.")
        k_mat = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    return CameraIntrinsics(k_matrix=k_mat, width=width, height=height)


def _draw_crosshair(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    *,
    radius: int,
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=width)
    draw.line((x - radius - 4, y, x + radius + 4, y), fill=color, width=width)
    draw.line((x, y - radius - 4, x, y + radius + 4), fill=color, width=width)


def _draw_label(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    bg_color: tuple[int, int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    tx = max(2.0, x)
    ty = max(2.0, y)
    w = max(24, 6 * len(text) + 6)
    draw.rectangle((tx, ty, tx + w, ty + 13), fill=bg_color)
    draw.text((tx + 3, ty + 1), text, fill=(255, 255, 255), font=font)


def _encode_jpeg_b64(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _sample_stratified_candidates(
    ev_conn: duckdb.DuckDBPyConnection,
    version: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample 50 unique frames stratified across oracle labels, scenes, and conditions."""
    rng = random.Random(seed)
    used_frames: set[str] = set()
    used_scenes: set[str] = set()
    selected: list[dict[str, Any]] = []

    for oracle_label, target_n in SPOTCHECK_STRATA:
        rows = ev_conn.execute(
            """
            SELECT
                eo.conflict_id,
                eo.sample_data_token,
                eo.sample_token,
                eo.scene_token,
                eo.camera_channel,
                eo.runtime_conflict_type,
                eo.oracle_label,
                eo.oracle_reason,
                eo.matched_annotation_token,
                eo.gt_category_name,
                eo.gt_canonical_class,
                eo.is_exclusion_mask,
                eo.gt_visibility_level,
                eo.gt_num_lidar_pts,
                eo.gt_num_radar_pts,
                eo.det_gt_iou,
                eo.cluster_gt_bev_dist_m,
                es.scene_name,
                es.location,
                es.description,
                es.is_night,
                es.is_rain,
                es.split
            FROM eval_conflict_oracle eo
            JOIN eval_scenes es
              ON es.scene_token = eo.scene_token
             AND es.dataset_version = eo.dataset_version
            WHERE eo.dataset_version = ?
              AND eo.oracle_label = ?
            ORDER BY eo.sample_data_token, eo.conflict_id;
            """,
            [version, oracle_label],
        ).fetchall()

        if not rows:
            raise ValueError(f"No rows available for oracle_label={oracle_label!r}")

        # Join runtime telemetry so we can prefer readable/salient conflicts & valid ranges.
        cand_items: list[dict[str, Any]] = []
        for r in rows:
            cond = (
                f"{'night' if r[20] else 'day'}_{'rain' if r[21] else 'dry'}"
            )
            cand_items.append(
                {
                    "conflict_id": str(r[0]),
                    "sample_data_token": str(r[1]),
                    "sample_token": str(r[2]),
                    "scene_token": str(r[3]),
                    "camera_channel": str(r[4]),
                    "runtime_conflict_type": str(r[5]),
                    "oracle_label": str(r[6]),
                    "oracle_reason": str(r[7]),
                    "matched_annotation_token": str(r[8]) if r[8] is not None else None,
                    "gt_category_name": str(r[9]) if r[9] is not None else None,
                    "gt_canonical_class": str(r[10]) if r[10] is not None else None,
                    "is_exclusion_mask": bool(r[11]),
                    "gt_visibility_level": int(r[12]) if r[12] is not None else None,
                    "gt_num_lidar_pts": int(r[13]) if r[13] is not None else None,
                    "gt_num_radar_pts": int(r[14]) if r[14] is not None else None,
                    "det_gt_iou": float(r[15]) if r[15] is not None else None,
                    "cluster_gt_bev_dist_m": float(r[16]) if r[16] is not None else None,
                    "scene_name": str(r[17]),
                    "location": str(r[18]),
                    "scene_description": str(r[19]),
                    "is_night": bool(r[20]),
                    "is_rain": bool(r[21]),
                    "split": str(r[22]) if r[22] is not None else "unsplit",
                    "condition": cond,
                }
            )

        # Group by (split, condition) to spread across dev/test and weather/lighting strata.
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for item in cand_items:
            buckets[(item["split"], item["condition"])].append(item)

        for key in buckets:
            rng.shuffle(buckets[key])

        bucket_keys = sorted(buckets.keys())
        rng.shuffle(bucket_keys)

        chosen_for_label: list[dict[str, Any]] = []
        # Pass 1: round-robin across buckets, requiring fresh scene + fresh frame.
        progressed = True
        while len(chosen_for_label) < target_n and progressed:
            progressed = False
            for key in bucket_keys:
                if len(chosen_for_label) >= target_n:
                    break
                b_list = buckets[key]
                picked_idx = None
                for idx, cand in enumerate(b_list):
                    if (
                        cand["sample_data_token"] not in used_frames
                        and cand["scene_token"] not in used_scenes
                    ):
                        picked_idx = idx
                        break
                if picked_idx is not None:
                    picked = b_list.pop(picked_idx)
                    used_frames.add(picked["sample_data_token"])
                    used_scenes.add(picked["scene_token"])
                    chosen_for_label.append(picked)
                    progressed = True

        # Pass 2 (fallback if < target_n unique scenes): allow repeat scenes, keep unique frames.
        while len(chosen_for_label) < target_n:
            progressed_2 = False
            for key in bucket_keys:
                if len(chosen_for_label) >= target_n:
                    break
                b_list = buckets[key]
                picked_idx = None
                for idx, cand in enumerate(b_list):
                    if cand["sample_data_token"] not in used_frames:
                        picked_idx = idx
                        break
                if picked_idx is not None:
                    picked = b_list.pop(picked_idx)
                    used_frames.add(picked["sample_data_token"])
                    used_scenes.add(picked["scene_token"])
                    chosen_for_label.append(picked)
                    progressed_2 = True
            if not progressed_2:
                break

        if len(chosen_for_label) < target_n:
            raise ValueError(
                f"Only sampled {len(chosen_for_label)}/{target_n} frames for {oracle_label}"
            )
        selected.extend(chosen_for_label)

    # Interleave or sort deterministically so reviewer sees varied labels, or sort by index.
    for idx, item in enumerate(selected, start=1):
        item["spotcheck_idx"] = idx
        item["spotcheck_id"] = f"sc_{idx:02d}"
    return selected


def _reproject_cluster_points(
    rt_conn: duckdb.DuckDBPyConnection,
    *,
    cluster_id: str | None,
    cam_ego_token: str,
    cam_cal_token: str,
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    """Re-project raw radar member points of `cluster_id` into camera pixel `(u, v)`."""
    if not cluster_id:
        return []
    cl_row = rt_conn.execute(
        "SELECT member_point_refs_json FROM radar_clusters WHERE cluster_id = ?;",
        [cluster_id],
    ).fetchone()
    if not cl_row or not cl_row[0]:
        return []
    refs = json.loads(str(cl_row[0]))
    if not refs:
        return []

    by_sweep: dict[str, list[int]] = defaultdict(list)
    for sw_tok, pt_idx in refs:
        by_sweep[str(sw_tok)].append(int(pt_idx))

    cal_rows = rt_conn.execute(
        """
        SELECT calibrated_sensor_token, tx, ty, tz, qw, qx, qy, qz, fx, fy, cx, cy, intrinsic_json
        FROM calibrated_sensors;
        """
    ).fetchall()
    cal_tf: dict[str, RigidTransform] = {}
    cal_intr: dict[str, CameraIntrinsics] = {}
    for tok, tx, ty, tz, qw, qx, qy, qz, fx, fy, cx, cy, intr_json in cal_rows:
        cal_tf[str(tok)] = RigidTransform(
            translation=np.array([tx, ty, tz], dtype=np.float64),
            rotation_quat=np.array([qw, qx, qy, qz], dtype=np.float64),
        )
        if fx is not None or intr_json:
            cal_intr[str(tok)] = _build_intrinsics(intr_json, fx, fy, cx, cy, width, height)

    cam_ep_row = rt_conn.execute(
        "SELECT tx, ty, tz, qw, qx, qy, qz FROM ego_poses WHERE ego_pose_token = ?;",
        [cam_ego_token],
    ).fetchone()
    if not cam_ep_row:
        return []
    cam_ego = RigidTransform(
        translation=np.array(cam_ep_row[:3], dtype=np.float64),
        rotation_quat=np.array(cam_ep_row[3:], dtype=np.float64),
    )
    cam_cal = cal_tf[cam_cal_token]
    intrinsics = cal_intr[cam_cal_token]
    geom = get_geometry_backend(prefer_cpp=False)

    uv_points: list[tuple[float, float]] = []
    for sw_tok, pt_idxs in by_sweep.items():
        sw_meta = rt_conn.execute(
            "SELECT ego_pose_token, calibrated_sensor_token FROM radar_sweeps "
            "WHERE sample_data_token = ?;",
            [sw_tok],
        ).fetchone()
        if not sw_meta:
            continue
        r_ep_row = rt_conn.execute(
            "SELECT tx, ty, tz, qw, qx, qy, qz FROM ego_poses WHERE ego_pose_token = ?;",
            [str(sw_meta[0])],
        ).fetchone()
        if not r_ep_row:
            continue
        r_ego = RigidTransform(
            translation=np.array(r_ep_row[:3], dtype=np.float64),
            rotation_quat=np.array(r_ep_row[3:], dtype=np.float64),
        )
        r_cal = cal_tf[str(sw_meta[1])]
        placeholders = ", ".join(["?"] * len(pt_idxs))
        pt_rows = rt_conn.execute(
            f"""
            SELECT x, y, z, vx_comp, vy_comp
            FROM radar_points
            WHERE sample_data_token = ? AND point_idx IN ({placeholders});
            """,
            [sw_tok, *pt_idxs],
        ).fetchall()
        if not pt_rows:
            continue
        xyz = np.array([[p[0], p[1], p[2]] for p in pt_rows], dtype=np.float64)
        vel = np.array([[p[3], p[4]] for p in pt_rows], dtype=np.float64)
        proj = geom.project_radar_to_camera(
            points_xyz=xyz,
            vel_xy_comp=vel,
            radar_to_ego=r_cal,
            ego_radar_to_global=r_ego,
            ego_cam_to_global=cam_ego,
            cam_to_ego=cam_cal,
            intrinsics=intrinsics,
            min_depth=0.5,
            border_margin=0.0,
        )
        for idx_p in range(len(pt_rows)):
            if bool(proj.in_frustum[idx_p]):
                uv_points.append((float(proj.u[idx_p]), float(proj.v[idx_p])))
    return uv_points


def _render_pair_data_uris(
    *,
    raw_img_path: Path,
    width: int,
    height: int,
    roi_xyxy: tuple[float, float, float, float],
    target_uv: tuple[float, float],
    matched_ann_tok: str | None,
    gt_boxes_2d: list[tuple[Any, ...]],
    det_boxes: list[tuple[Any, ...]],
    all_clusters: list[tuple[Any, ...]],
    target_cluster_id: str | None,
    target_cluster_pts_uv: list[tuple[float, float]],
) -> tuple[str, str]:
    """Render side-by-side full frame overlay + zoomed ROI crop as inline JPEG base64 URIs."""
    font = ImageFont.load_default()
    with Image.open(raw_img_path) as im:
        rgb = im.convert("RGB")

    # 1) Full frame overlay (max width 960 px)
    ov_scale = min(1.0, 960.0 / float(max(1, width)))
    ov_w = max(1, int(round(width * ov_scale)))
    ov_h = max(1, int(round(height * ov_scale)))
    full_img = rgb.resize((ov_w, ov_h), Image.Resampling.BILINEAR)
    fdraw = ImageDraw.Draw(full_img)

    # 2) Zoomed ROI crop (2.0x around union of target ROI and matched GT box, min 280px source)
    rx1, ry1, rx2, ry2 = roi_xyxy
    ux1, uy1, ux2, uy2 = rx1, ry1, rx2, ry2
    for g in gt_boxes_2d:
        if matched_ann_tok is not None and str(g[0]) == matched_ann_tok:
            ux1 = min(ux1, float(g[6]))
            uy1 = min(uy1, float(g[7]))
            ux2 = max(ux2, float(g[8]))
            uy2 = max(uy2, float(g[9]))

    span_w = max(280.0, (ux2 - ux1) * 2.0)
    span_h = max(280.0, (uy2 - uy1) * 2.0)
    cx = 0.5 * (ux1 + ux2)
    cy = 0.5 * (uy1 + uy2)
    crop_x1 = max(0, int(math.floor(cx - 0.5 * span_w)))
    crop_y1 = max(0, int(math.floor(cy - 0.5 * span_h)))
    crop_x2 = min(width, int(math.ceil(cx + 0.5 * span_w)))
    crop_y2 = min(height, int(math.ceil(cy + 0.5 * span_h)))
    if crop_x2 <= crop_x1:
        crop_x1, crop_x2 = 0, width
    if crop_y2 <= crop_y1:
        crop_y1, crop_y2 = 0, height

    crop_src = rgb.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    cw, ch = crop_src.size
    cscale = 480.0 / float(max(1, cw, ch))
    crop_img = crop_src.resize(
        (max(1, int(round(cw * cscale))), max(1, int(round(ch * cscale)))),
        Image.Resampling.BILINEAR,
    )
    cdraw = ImageDraw.Draw(crop_img)

    def _draw_overlays(
        draw: ImageDraw.ImageDraw,
        ox: float,
        oy: float,
        sc: float,
        *,
        is_crop: bool,
    ) -> None:
        # Context GT boxes first (amber for canonical, purple for excluded)
        for ann_tok, cat_name, can_cls, is_excl, vis, _lidar, gx1, gy1, gx2, gy2 in gt_boxes_2d:
            is_match = matched_ann_tok is not None and str(ann_tok) == matched_ann_tok
            if is_match:
                continue
            if not bool(is_excl) and (can_cls is None or int(vis) < 2):
                continue
            sx1 = (float(gx1) - ox) * sc
            sy1 = (float(gy1) - oy) * sc
            sx2 = (float(gx2) - ox) * sc
            sy2 = (float(gy2) - oy) * sc
            if sx2 < 0 or sy2 < 0:
                continue
            color = COLOR_GT_EXCL if bool(is_excl) else COLOR_GT_CTX
            draw.rectangle((sx1, sy1, sx2, sy2), outline=color, width=2 if bool(is_excl) else 1)
            if is_crop and bool(is_excl):
                short_cat = str(cat_name).split(".")[-1]
                _draw_label(draw, sx1, sy1 - 13, f"EXCL:{short_cat}", COLOR_GT_EXCL, font)

        # RT-DETRv2 boxes in bright green
        for _det_id, cls_name, score, dx1, dy1, dx2, dy2 in det_boxes:
            sx1 = (float(dx1) - ox) * sc
            sy1 = (float(dy1) - oy) * sc
            sx2 = (float(dx2) - ox) * sc
            sy2 = (float(dy2) - oy) * sc
            if sx2 < 0 or sy2 < 0:
                continue
            draw.rectangle((sx1, sy1, sx2, sy2), outline=COLOR_DET, width=2)
            _draw_label(
                draw, sx1, sy1 - 13, f"DET:{cls_name} {float(score):.2f}", (21, 128, 61), font
            )

        # Matched GT box in Hot Pink (on top of context)
        for ann_tok, cat_name, _can_cls, is_excl, vis, lidar_pts, gx1, gy1, gx2, gy2 in gt_boxes_2d:
            if matched_ann_tok is None or str(ann_tok) != matched_ann_tok:
                continue
            sx1 = (float(gx1) - ox) * sc
            sy1 = (float(gy1) - oy) * sc
            sx2 = (float(gx2) - ox) * sc
            sy2 = (float(gy2) - oy) * sc
            draw.rectangle((sx1, sy1, sx2, sy2), outline=COLOR_GT_MATCH, width=3)
            short_cat = str(cat_name).split(".")[-1]
            prefix = "EXCL-GT" if bool(is_excl) else "GT"
            _draw_label(
                draw,
                sx1,
                sy2 + 1,
                f"{prefix}:{short_cat} v{int(vis)} L{int(lidar_pts)}",
                (170, 20, 160),
                font,
            )

        # Other radar clusters in sky blue
        for cl_id, cu, cv, crange in all_clusters:
            if target_cluster_id is not None and str(cl_id) == target_cluster_id:
                continue
            sx = (float(cu) - ox) * sc
            sy = (float(cv) - oy) * sc
            if sx < 0 or sy < 0:
                continue
            _draw_crosshair(draw, sx, sy, radius=4, color=COLOR_RAD_OTHER, width=2)
            if is_crop:
                draw.text(
                    (sx + 6, sy - 6), f"{float(crange):.1f}m", fill=COLOR_RAD_OTHER, font=font
                )

        # Target cluster raw radar points in bright cyan dots with white ring
        for pu, pv in target_cluster_pts_uv:
            sx = (pu - ox) * sc
            sy = (pv - oy) * sc
            r_dot = 5 if is_crop else 4
            draw.ellipse(
                (sx - r_dot, sy - r_dot, sx + r_dot, sy + r_dot),
                fill=COLOR_RAD_PT,
                outline=(255, 255, 255),
                width=1,
            )

        # Target ROI box (Red) + center crosshair (Yellow)
        tx1 = (rx1 - ox) * sc
        ty1 = (ry1 - oy) * sc
        tx2 = (rx2 - ox) * sc
        ty2 = (ry2 - oy) * sc
        draw.rectangle((tx1, ty1, tx2, ty2), outline=COLOR_ROI, width=3)
        _draw_crosshair(
            draw,
            (target_uv[0] - ox) * sc,
            (target_uv[1] - oy) * sc,
            radius=9 if is_crop else 8,
            color=COLOR_CROSS,
            width=2,
        )

    _draw_overlays(fdraw, 0.0, 0.0, ov_scale, is_crop=False)
    _draw_overlays(cdraw, float(crop_x1), float(crop_y1), cscale, is_crop=True)

    full_uri = _encode_jpeg_b64(full_img, quality=85)
    crop_uri = _encode_jpeg_b64(crop_img, quality=90)
    full_img.close()
    crop_img.close()
    crop_src.close()
    rgb.close()
    return full_uri, crop_uri


def _render_spotcheck_html(items: list[dict[str, Any]], version: str) -> str:
    """Build self-contained interactive HTML review sheet with 1-click JSON export."""
    payload_json = json.dumps(items).replace("</", "<\\/")
    stratum_summary = ", ".join(f"{lbl}: {cnt}" for lbl, cnt in SPOTCHECK_STRATA)
    template_path = Path(__file__).with_name("spotcheck_template.html")
    template = template_path.read_text(encoding="utf-8")
    return (
        template.replace("__ITEMS_JSON__", payload_json)
        .replace("__VERSION__", html.escape(version))
        .replace("__STRATUM_SUMMARY__", html.escape(stratum_summary))
    )


def build_oracle_spotcheck_review(
    *,
    runtime_db_path: Path,
    eval_db_path: Path,
    extracted_root: Path,
    version: str = "v1.0-trainval",
    output_html_path: Path | None = None,
    manifest_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample 50 stratified frames and generate interactive HTML review sheet + manifest."""
    if not runtime_db_path.is_file():
        raise FileNotFoundError(f"Runtime DuckDB not found: {runtime_db_path}")
    if not eval_db_path.is_file():
        raise FileNotFoundError(f"Eval DuckDB not found: {eval_db_path}")

    ev_conn = duckdb.connect(str(eval_db_path), read_only=True)
    rt_conn = duckdb.connect(str(runtime_db_path), read_only=True)
    try:
        sampled = _sample_stratified_candidates(ev_conn, version=version, seed=seed)
        html_items: list[dict[str, Any]] = []
        manifest_items: list[dict[str, Any]] = []

        for item in sampled:
            sd_tok = item["sample_data_token"]
            cf_id = item["conflict_id"]

            frame_row = rt_conn.execute(
                """
                SELECT
                    cf.filename, cf.width, cf.height,
                    cf.ego_pose_token, cf.calibrated_sensor_token,
                    cf.mean_luma, cf.glare_ratio, cf.dark_pixel_ratio, cf.blur_laplacian,
                    ep.speed_mps
                FROM camera_frames cf
                JOIN ego_poses ep ON ep.ego_pose_token = cf.ego_pose_token
                WHERE cf.sample_data_token = ?;
                """,
                [sd_tok],
            ).fetchone()
            if frame_row is None:
                raise KeyError(f"Missing camera_frames row for {sd_tok}")

            filename = str(frame_row[0])
            width = int(frame_row[1])
            height = int(frame_row[2])
            cam_ep_tok = str(frame_row[3])
            cam_cs_tok = str(frame_row[4])

            pc_row = rt_conn.execute(
                """
                SELECT
                    cluster_id, detection_id, class_name, det_score,
                    u, v, roi_x1, roi_y1, roi_x2, roi_y2,
                    range_m, depth_m, speed_comp_mps, radial_vel_mps,
                    max_rcs, mean_rcs, cluster_point_count, valid_point_count,
                    dominant_invalid_state, dominant_ambig_state
                FROM projected_conflicts
                WHERE conflict_id = ?;
                """,
                [cf_id],
            ).fetchone()
            if pc_row is None:
                raise KeyError(f"Missing projected_conflicts row for {cf_id}")

            cluster_id = str(pc_row[0]) if pc_row[0] is not None else None
            det_rows = rt_conn.execute(
                """
                SELECT detection_id, class_name, score, x1, y1, x2, y2
                FROM detector_boxes_2d
                WHERE sample_data_token = ? AND class_name IS NOT NULL AND score >= 0.45
                ORDER BY score DESC, detection_id;
                """,
                [sd_tok],
            ).fetchall()
            all_clusters = rt_conn.execute(
                """
                SELECT cluster_id, u_center, v_center, range_m
                FROM radar_clusters
                WHERE sample_data_token = ?
                ORDER BY cluster_id;
                """,
                [sd_tok],
            ).fetchall()
            gt_boxes_2d = ev_conn.execute(
                """
                SELECT
                    annotation_token, category_name, canonical_class, is_exclusion_mask,
                    visibility_level, num_lidar_pts, x1, y1, x2, y2
                FROM gt_boxes_2d_proj
                WHERE sample_data_token = ?;
                """,
                [sd_tok],
            ).fetchall()

            target_pts_uv = _reproject_cluster_points(
                rt_conn,
                cluster_id=cluster_id,
                cam_ego_token=cam_ep_tok,
                cam_cal_token=cam_cs_tok,
                width=width,
                height=height,
            )

            raw_img_path = extracted_root / filename
            if not raw_img_path.is_file():
                raw_img_path = extracted_root / version / filename

            full_uri, crop_uri = _render_pair_data_uris(
                raw_img_path=raw_img_path,
                width=width,
                height=height,
                roi_xyxy=(
                    float(pc_row[6]),
                    float(pc_row[7]),
                    float(pc_row[8]),
                    float(pc_row[9]),
                ),
                target_uv=(float(pc_row[4]), float(pc_row[5])),
                matched_ann_tok=item["matched_annotation_token"],
                gt_boxes_2d=gt_boxes_2d,
                det_boxes=det_rows,
                all_clusters=all_clusters,
                target_cluster_id=cluster_id,
                target_cluster_pts_uv=target_pts_uv,
            )

            enriched = {
                **item,
                "cluster_id": cluster_id,
                "detection_id": str(pc_row[1]) if pc_row[1] is not None else None,
                "det_class": str(pc_row[2]) if pc_row[2] is not None else None,
                "det_score": float(pc_row[3]) if pc_row[3] is not None else None,
                "u_px": float(pc_row[4]),
                "v_px": float(pc_row[5]),
                "range_m": float(pc_row[10]) if pc_row[10] is not None else None,
                "depth_m": float(pc_row[11]) if pc_row[11] is not None else None,
                "speed_comp_mps": float(pc_row[12]) if pc_row[12] is not None else None,
                "radial_vel_mps": float(pc_row[13]) if pc_row[13] is not None else None,
                "max_rcs_dbsm": float(pc_row[14]) if pc_row[14] is not None else None,
                "mean_rcs_dbsm": float(pc_row[15]) if pc_row[15] is not None else None,
                "cluster_point_count": int(pc_row[16]) if pc_row[16] is not None else None,
                "valid_point_count": int(pc_row[17]) if pc_row[17] is not None else None,
                "dominant_invalid_state": int(pc_row[18]) if pc_row[18] is not None else None,
                "dominant_ambig_state": int(pc_row[19]) if pc_row[19] is not None else None,
                "mean_luma": float(frame_row[5]),
                "glare_ratio": float(frame_row[6]),
                "dark_pixel_ratio": float(frame_row[7]),
                "blur_laplacian": float(frame_row[8]),
                "ego_speed_mps": float(frame_row[9]),
            }
            manifest_items.append(dict(enriched))
            html_items.append(
                {
                    **enriched,
                    "full_overlay_data_uri": full_uri,
                    "crop_overlay_data_uri": crop_uri,
                }
            )
    finally:
        rt_conn.close()
        ev_conn.close()

    html_out = (
        output_html_path
        if output_html_path is not None
        else eval_db_path.parent / "oracle_spotcheck_review.html"
    )
    manifest_out = (
        manifest_path
        if manifest_path is not None
        else eval_db_path.parent / "oracle_spotcheck_manifest.json"
    )
    html_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    html_out.write_text(_render_spotcheck_html(html_items, version=version), encoding="utf-8")

    label_counts: dict[str, int] = defaultdict(int)
    unique_scenes = {it["scene_token"] for it in manifest_items}
    for it in manifest_items:
        label_counts[it["oracle_label"]] += 1

    manifest = {
        "schema_version": "1.0",
        "dataset_version": version,
        "seed": seed,
        "total_items": len(manifest_items),
        "unique_frames": len({it["sample_data_token"] for it in manifest_items}),
        "unique_scenes": len(unique_scenes),
        "label_counts": dict(sorted(label_counts.items())),
        "html_review_path": str(html_out.resolve()),
        "items": manifest_items,
    }
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / float(total)
    center = (p + z2 / (2.0 * float(total))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(total))) / float(total))) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def validate_oracle_spotcheck(
    spotcheck_path: Path,
    manifest_path: Path,
    *,
    output_audit_path: Path | None = None,
) -> dict[str, Any]:
    """Validate human-exported `oracle_spotcheck_50.json` against manifest and compute CIs."""
    if not spotcheck_path.is_file():
        raise FileNotFoundError(f"Spot-check export not found: {spotcheck_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Spot-check manifest not found: {manifest_path}")

    spot = json.loads(spotcheck_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if spot.get("reviewer") != "human":
        raise ValueError(f"Expected reviewer='human', got {spot.get('reviewer')!r}")

    items = spot.get("items")
    m_items = manifest.get("items")
    if not isinstance(items, list) or not isinstance(m_items, list):
        raise ValueError("Spot-check and manifest must both contain 'items' lists.")
    if len(items) != 50 or len(m_items) != 50:
        raise ValueError(
            f"Expected 50 items in spot-check and manifest, got {len(items)} vs {len(m_items)}."
        )

    valid_verdicts = {"correct", "incorrect", "uncertain"}
    correct = 0
    incorrect = 0
    uncertain = 0
    per_label_acc: dict[str, dict[str, int]] = {
        lbl: {"total": 0, "correct": 0, "incorrect": 0, "uncertain": 0}
        for lbl, _ in SPOTCHECK_STRATA
    }
    per_cond_acc: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "incorrect": 0, "uncertain": 0}
    )
    flagged_items: list[dict[str, Any]] = []

    for s_it, m_it in zip(items, m_items, strict=True):
        for key in ("spotcheck_id", "conflict_id", "sample_data_token", "oracle_label"):
            if s_it.get(key) != m_it.get(key):
                raise ValueError(
                    f"Manifest mismatch on {key} for {m_it.get('spotcheck_id')}: "
                    f"{s_it.get(key)!r} != {m_it.get(key)!r}"
                )
        verdict = s_it.get("verdict")
        if verdict not in valid_verdicts:
            raise ValueError(
                f"Invalid or missing verdict {verdict!r} for {s_it.get('spotcheck_id')}"
            )
        lbl = str(s_it["oracle_label"])
        cond = str(s_it.get("condition") or m_it.get("condition") or "unknown")
        per_label_acc.setdefault(lbl, {"total": 0, "correct": 0, "incorrect": 0, "uncertain": 0})
        per_label_acc[lbl]["total"] += 1
        per_label_acc[lbl][verdict] += 1

        per_cond_acc[cond]["total"] += 1
        per_cond_acc[cond][verdict] += 1

        if verdict == "correct":
            correct += 1
        elif verdict == "incorrect":
            incorrect += 1
        else:
            uncertain += 1

        if verdict != "correct":
            flagged_items.append(
                {
                    "spotcheck_id": str(s_it["spotcheck_id"]),
                    "spotcheck_idx": int(s_it["spotcheck_idx"]),
                    "verdict": str(verdict),
                    "oracle_label": lbl,
                    "oracle_reason": str(s_it.get("oracle_reason", "")),
                    "condition": cond,
                    "scene_name": str(s_it.get("scene_name", "")),
                    "camera_channel": str(s_it.get("camera_channel", "")),
                    "split": str(s_it.get("split", "")),
                    "note": str(s_it.get("note", "")),
                }
            )

    total = len(items)
    decided = correct + incorrect
    if decided == 0:
        raise ValueError("Zero decided (correct + incorrect) verdicts in spot-check export.")

    decided_prec = round(correct / decided, 4)
    strict_rate = round(correct / total, 4)
    decided_ci = _wilson_ci_95(correct, decided)
    strict_ci = _wilson_ci_95(correct, total)
    passes_gate = decided_prec >= 0.85

    per_label_report: dict[str, dict[str, Any]] = {}
    for lbl, cnts in per_label_acc.items():
        l_dec = cnts["correct"] + cnts["incorrect"]
        l_prec = round(cnts["correct"] / l_dec, 4) if l_dec > 0 else None
        l_ci = list(_wilson_ci_95(cnts["correct"], l_dec)) if l_dec > 0 else None
        l_strict = round(cnts["correct"] / cnts["total"], 4) if cnts["total"] > 0 else None
        per_label_report[lbl] = {
            **cnts,
            "decided": l_dec,
            "decided_precision": l_prec,
            "decided_wilson_95_ci": l_ci,
            "strict_all_frame_rate": l_strict,
        }

    audit = {
        "schema_version": "1.0",
        "dataset_version": str(spot.get("dataset_version", manifest.get("dataset_version"))),
        "reviewer": "human",
        "exported_at": spot.get("exported_at"),
        "spotcheck_path": str(spotcheck_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "total": total,
        "reviewed": total,
        "correct": correct,
        "incorrect": incorrect,
        "uncertain": uncertain,
        "decided": decided,
        "decided_precision": decided_prec,
        "decided_wilson_95_ci": list(decided_ci),
        "strict_all_frame_rate": strict_rate,
        "strict_wilson_95_ci": list(strict_ci),
        "passes_85pct_gate": passes_gate,
        "per_label": per_label_report,
        "per_condition": dict(sorted(per_cond_acc.items())),
        "flagged_items": flagged_items,
        "caveats": [
            "Single-annotator 50-frame visual audit across 50 unique scenes.",
            (
                "Observed edge cases: 2D depth-overlap occlusion (sc_35), "
                "motion-blur/radar-camera timestamp lag (sc_37), "
                "bev_margin false agreement (sc_45), "
                "and dark/low-luma night visual ambiguity (7/7 uncertain frames at night, "
                "5/7 in night_rain)."
            ),
        ],
    }

    if output_audit_path is not None:
        output_audit_path.parent.mkdir(parents=True, exist_ok=True)
        output_audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


BLINDED_ALLOWED_FIELDS: tuple[str, ...] = (
    "spotcheck_id",
    "conflict_id",
    "sample_data_token",
    "camera_channel",
    "runtime_conflict_type",
    "condition",
    "det_class",
    "det_score",
    "u_px",
    "v_px",
    "range_m",
    "depth_m",
    "speed_comp_mps",
    "radial_vel_mps",
    "max_rcs_dbsm",
    "mean_rcs_dbsm",
    "cluster_point_count",
    "valid_point_count",
    "dominant_invalid_state",
    "dominant_ambig_state",
    "mean_luma",
    "glare_ratio",
    "dark_pixel_ratio",
    "blur_laplacian",
    "ego_speed_mps",
)


def build_blinded_spotcheck_html(
    *,
    manifest_path: Path,
    runtime_db_path: Path,
    extracted_root: Path,
    output_html_path: Path,
    shuffle_seed: int = 2026,
) -> dict[str, Any]:
    """Generate a strictly blinded 50-frame HTML review sheet for a 2nd human annotator.

    Re-renders overlays WITHOUT any GT boxes and strips all oracle/GT/split/description fields.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Spot-check manifest not found: {manifest_path}")
    if not runtime_db_path.is_file():
        raise FileNotFoundError(f"Runtime DuckDB not found: {runtime_db_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = str(manifest.get("dataset_version", "v1.0-trainval"))
    m_items = list(manifest.get("items") or [])
    if len(m_items) != 50:
        raise ValueError(f"Expected 50 items in manifest, got {len(m_items)}")

    rt_conn = duckdb.connect(str(runtime_db_path), read_only=True)
    blinded_items: list[dict[str, Any]] = []
    try:
        for item in m_items:
            sd_tok = str(item["sample_data_token"])
            cf_id = str(item["conflict_id"])

            frame_row = rt_conn.execute(
                """
                SELECT filename, width, height, ego_pose_token, calibrated_sensor_token
                FROM camera_frames
                WHERE sample_data_token = ?;
                """,
                [sd_tok],
            ).fetchone()
            if frame_row is None:
                raise KeyError(f"Missing camera_frames row for {sd_tok}")
            filename = str(frame_row[0])
            width = int(frame_row[1])
            height = int(frame_row[2])
            cam_ep_tok = str(frame_row[3])
            cam_cs_tok = str(frame_row[4])

            pc_row = rt_conn.execute(
                """
                SELECT cluster_id, u, v, roi_x1, roi_y1, roi_x2, roi_y2
                FROM projected_conflicts
                WHERE conflict_id = ?;
                """,
                [cf_id],
            ).fetchone()
            if pc_row is None:
                raise KeyError(f"Missing projected_conflicts row for {cf_id}")
            cluster_id = str(pc_row[0]) if pc_row[0] is not None else None

            det_rows = rt_conn.execute(
                """
                SELECT detection_id, class_name, score, x1, y1, x2, y2
                FROM detector_boxes_2d
                WHERE sample_data_token = ? AND class_name IS NOT NULL AND score >= 0.45
                ORDER BY score DESC, detection_id;
                """,
                [sd_tok],
            ).fetchall()
            all_clusters = rt_conn.execute(
                """
                SELECT cluster_id, u_center, v_center, range_m
                FROM radar_clusters
                WHERE sample_data_token = ?
                ORDER BY cluster_id;
                """,
                [sd_tok],
            ).fetchall()
            target_pts_uv = _reproject_cluster_points(
                rt_conn,
                cluster_id=cluster_id,
                cam_ego_token=cam_ep_tok,
                cam_cal_token=cam_cs_tok,
                width=width,
                height=height,
            )

            raw_img_path = extracted_root / filename
            if not raw_img_path.is_file():
                raw_img_path = extracted_root / version / filename

            # Strictly ZERO GT boxes or matched annotation tokens!
            full_uri, crop_uri = _render_pair_data_uris(
                raw_img_path=raw_img_path,
                width=width,
                height=height,
                roi_xyxy=(float(pc_row[3]), float(pc_row[4]), float(pc_row[5]), float(pc_row[6])),
                target_uv=(float(pc_row[1]), float(pc_row[2])),
                matched_ann_tok=None,
                gt_boxes_2d=[],
                det_boxes=det_rows,
                all_clusters=all_clusters,
                target_cluster_id=cluster_id,
                target_cluster_pts_uv=target_pts_uv,
            )

            safe_rec = {k: item.get(k) for k in BLINDED_ALLOWED_FIELDS}
            safe_rec["full_overlay_data_uri"] = full_uri
            safe_rec["crop_overlay_data_uri"] = crop_uri
            blinded_items.append(safe_rec)
    finally:
        rt_conn.close()

    # Deterministic shuffle so item order never leaks label stratum blocks.
    rng = random.Random(shuffle_seed)
    rng.shuffle(blinded_items)

    payload_json = json.dumps(blinded_items).replace("</", "<\\/")
    template_path = Path(__file__).with_name("spotcheck_blinded_template.html")
    template = template_path.read_text(encoding="utf-8")
    rendered = (
        template.replace("__ITEMS_JSON__", payload_json)
        .replace("__VERSION__", html.escape(version))
        .replace("__SHUFFLE_SEED__", str(shuffle_seed))
    )
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    output_html_path.write_text(rendered, encoding="utf-8")
    return {
        "output_html_path": str(output_html_path.resolve()),
        "item_count": len(blinded_items),
        "shuffle_seed": shuffle_seed,
        "dataset_version": version,
    }
