"""Isolated deterministic evaluation oracle for cross-modal sensor conflicts."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from sotif_mine.geometry.base import (
    CameraIntrinsics,
    GeometryBackend,
    RigidTransform,
    get_geometry_backend,
)
from sotif_mine.ingest.schema import init_eval_schema

_GT_2D_PROJ_SCHEMA = pa.schema(
    [
        pa.field("gt_proj_id", pa.string()),
        pa.field("annotation_token", pa.string()),
        pa.field("sample_data_token", pa.string()),
        pa.field("sample_token", pa.string()),
        pa.field("scene_token", pa.string()),
        pa.field("dataset_version", pa.string()),
        pa.field("camera_channel", pa.string()),
        pa.field("category_name", pa.string()),
        pa.field("canonical_class", pa.string(), nullable=True),
        pa.field("is_exclusion_mask", pa.bool_()),
        pa.field("visibility_level", pa.int32()),
        pa.field("num_lidar_pts", pa.int32()),
        pa.field("num_radar_pts", pa.int32()),
        pa.field("x1", pa.float64()),
        pa.field("y1", pa.float64()),
        pa.field("x2", pa.float64()),
        pa.field("y2", pa.float64()),
        pa.field("area_px", pa.float64()),
        pa.field("depth_m", pa.float64()),
        pa.field("range_m", pa.float64()),
        pa.field("ego_x", pa.float64()),
        pa.field("ego_y", pa.float64()),
        pa.field("ego_z", pa.float64()),
    ]
)

_EVAL_ORACLE_SCHEMA = pa.schema(
    [
        pa.field("conflict_id", pa.string()),
        pa.field("sample_data_token", pa.string()),
        pa.field("sample_token", pa.string()),
        pa.field("scene_token", pa.string()),
        pa.field("dataset_version", pa.string()),
        pa.field("camera_channel", pa.string()),
        pa.field("runtime_conflict_type", pa.string()),
        pa.field("oracle_label", pa.string()),
        pa.field("oracle_reason", pa.string()),
        pa.field("matched_annotation_token", pa.string(), nullable=True),
        pa.field("gt_category_name", pa.string(), nullable=True),
        pa.field("gt_canonical_class", pa.string(), nullable=True),
        pa.field("is_exclusion_mask", pa.bool_()),
        pa.field("gt_visibility_level", pa.int32(), nullable=True),
        pa.field("gt_num_lidar_pts", pa.int32(), nullable=True),
        pa.field("gt_num_radar_pts", pa.int32(), nullable=True),
        pa.field("det_gt_iou", pa.float64(), nullable=True),
        pa.field("cluster_gt_bev_dist_m", pa.float64(), nullable=True),
    ]
)


@dataclass(frozen=True)
class OracleSummary:
    """Summary counts from deterministic conflict oracle evaluation."""

    dataset_version: str
    gt_boxes_2d_proj: int
    eval_conflict_oracle: int
    label_counts: dict[str, int]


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
            raise ValueError("Missing camera intrinsics.")
        k_mat = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    return CameraIntrinsics(k_matrix=k_mat, width=width, height=height)


def _bulk_insert_arrow(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    rows: list[dict[str, Any]],
    schema: pa.Schema,
) -> None:
    if not rows:
        return
    tbl = pa.Table.from_pylist(rows, schema=schema)
    view_name = f"__batch_{table_name}"
    conn.register(view_name, tbl)
    try:
        cols = ", ".join(tbl.column_names)
        conn.execute(f"INSERT INTO {table_name} ({cols}) SELECT {cols} FROM {view_name};")
    finally:
        conn.unregister(view_name)


def _match_point_to_gt_boxes_bev(
    ego_x: float,
    ego_y: float,
    gt_ego_centers: np.ndarray,
    gt_ego_yaws: np.ndarray,
    gt_sizes_wlh: np.ndarray,
) -> list[tuple[int, float]]:
    """Return `[(gt_idx, bev_surface_dist_m), ...]` for GT boxes enclosing `(ego_x, ego_y)`."""
    if gt_ego_centers.shape[0] == 0:
        return []
    range_m = float(math.hypot(ego_x, ego_y))
    pad = min(2.0, max(0.75, 0.03 * range_m))
    matches: list[tuple[int, float]] = []

    for g_idx in range(gt_ego_centers.shape[0]):
        dx = float(ego_x - gt_ego_centers[g_idx, 0])
        dy = float(ego_y - gt_ego_centers[g_idx, 1])
        yaw = float(gt_ego_yaws[g_idx])
        c = math.cos(yaw)
        s = math.sin(yaw)
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        half_l = 0.5 * float(gt_sizes_wlh[g_idx, 1])
        half_w = 0.5 * float(gt_sizes_wlh[g_idx, 0])
        if abs(lx) <= half_l + pad and abs(ly) <= half_w + pad:
            ox = max(abs(lx) - half_l, 0.0)
            oy = max(abs(ly) - half_w, 0.0)
            matches.append((g_idx, float(math.hypot(ox, oy))))

    matches.sort(key=lambda item: (item[1], item[0]))
    return matches


def _is_visible_canonical_3d(gt_row: tuple[Any, ...]) -> bool:
    is_excl = bool(gt_row[4])
    can_cls = gt_row[3]
    vis = int(gt_row[5])
    lidar_pts = int(gt_row[6])
    return (not is_excl) and (can_cls is not None) and vis >= 2 and lidar_pts >= 1


def _select_best_gt_by_iou(
    ious: np.ndarray,
    gt_proj_items: list[dict[str, Any]],
    preferred_class: str | None,
    min_iou: float = 0.30,
) -> tuple[int | None, float]:
    """Select best matching projected GT box by IoU >= `min_iou` with class preference."""
    if ious.size == 0:
        return None, 0.0
    above = np.flatnonzero(ious >= min_iou)
    if above.size == 0:
        max_val = float(np.max(ious))
        return None, max_val

    if preferred_class is not None:
        same_cls = [
            idx
            for idx in above.tolist()
            if gt_proj_items[idx]["canonical_class"] == preferred_class
        ]
        if same_cls:
            best_idx = max(same_cls, key=lambda idx: (float(ious[idx]), -idx))
            return best_idx, float(ious[best_idx])

    best_idx = max(above.tolist(), key=lambda idx: (float(ious[idx]), -idx))
    return best_idx, float(ious[best_idx])


def build_eval_oracle(
    runtime_db_path: Path,
    eval_db_path: Path,
    version: str,
    det_score_threshold: float = 0.45,
    det_gt_iou_threshold: float = 0.35,
    radar_ghost_max_range_m: float = 50.0,
    min_gt_proj_area_px: float = 200.0,
    chunk_samples: int = 50,
    backend: GeometryBackend | None = None,
) -> OracleSummary:
    """Populate `gt_boxes_2d_proj` and `eval_conflict_oracle` in isolated `eval_db_path`."""
    geom = backend if backend is not None else get_geometry_backend(prefer_cpp=True)

    rt_conn = duckdb.connect(str(runtime_db_path), read_only=True)
    ev_conn = duckdb.connect(str(eval_db_path))
    try:
        init_eval_schema(ev_conn)

        cal_rows = rt_conn.execute(
            """
            SELECT
                calibrated_sensor_token, tx, ty, tz, qw, qx, qy, qz,
                fx, fy, cx, cy, intrinsic_json
            FROM calibrated_sensors;
            """
        ).fetchall()
        cal_transforms: dict[str, RigidTransform] = {}
        cal_intrinsics_meta: dict[
            str, tuple[str | None, float | None, float | None, float | None, float | None]
        ] = {}
        for tok, tx, ty, tz, qw, qx, qy, qz, fx, fy, cx, cy, intr_json in cal_rows:
            cal_transforms[str(tok)] = RigidTransform(
                translation=np.array([tx, ty, tz], dtype=np.float64),
                rotation_quat=np.array([qw, qx, qy, qz], dtype=np.float64),
            )
            cal_intrinsics_meta[str(tok)] = (intr_json, fx, fy, cx, cy)

        sample_rows = rt_conn.execute(
            """
            SELECT sample_token
            FROM samples
            WHERE dataset_version = ?
            ORDER BY scene_token, timestamp, sample_token;
            """,
            [version],
        ).fetchall()
        sample_tokens = [str(r[0]) for r in sample_rows]

        total_gt_proj = 0
        total_oracle = 0
        label_counter: Counter[str] = Counter()

        ev_conn.begin()
        try:
            ev_conn.execute(
                "DELETE FROM eval_conflict_oracle WHERE dataset_version = ?;", [version]
            )
            ev_conn.execute("DELETE FROM gt_boxes_2d_proj WHERE dataset_version = ?;", [version])

            for start in range(0, len(sample_tokens), max(1, chunk_samples)):
                batch_samples = sample_tokens[start : start + max(1, chunk_samples)]
                placeholders = ", ".join(["?"] * len(batch_samples))

                pose_rows = rt_conn.execute(
                    f"""
                    SELECT ego_pose_token, tx, ty, tz, qw, qx, qy, qz
                    FROM ego_poses
                    WHERE dataset_version = ? AND sample_token IN ({placeholders});
                    """,
                    [version, *batch_samples],
                ).fetchall()
                ego_transforms: dict[str, RigidTransform] = {
                    str(tok): RigidTransform(
                        translation=np.array([tx, ty, tz], dtype=np.float64),
                        rotation_quat=np.array([qw, qx, qy, qz], dtype=np.float64),
                    )
                    for tok, tx, ty, tz, qw, qx, qy, qz in pose_rows
                }

                cam_rows = rt_conn.execute(
                    f"""
                    SELECT
                        sample_data_token, sample_token, scene_token, channel,
                        ego_pose_token, calibrated_sensor_token, width, height
                    FROM camera_frames
                    WHERE dataset_version = ? AND sample_token IN ({placeholders})
                    ORDER BY sample_token, channel;
                    """,
                    [version, *batch_samples],
                ).fetchall()
                cams_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
                for r in cam_rows:
                    cams_by_sample[str(r[1])].append(r)

                det_rows = rt_conn.execute(
                    f"""
                    SELECT
                        sample_data_token, detection_id, class_name, score,
                        x1, y1, x2, y2
                    FROM detector_boxes_2d
                    WHERE dataset_version = ?
                      AND sample_token IN ({placeholders})
                      AND class_name IS NOT NULL
                      AND score >= ?
                    ORDER BY sample_data_token, detection_id;
                    """,
                    [version, *batch_samples, det_score_threshold],
                ).fetchall()
                dets_by_cam: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
                for r in det_rows:
                    dets_by_cam[str(r[0])].append(r)

                cl_rows = rt_conn.execute(
                    f"""
                    SELECT
                        sample_data_token, cluster_id, u_center, v_center,
                        ego_x, ego_y, range_m
                    FROM radar_clusters
                    WHERE dataset_version = ? AND sample_token IN ({placeholders})
                    ORDER BY sample_data_token, cluster_id;
                    """,
                    [version, *batch_samples],
                ).fetchall()
                clusters_by_cam: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
                for r in cl_rows:
                    clusters_by_cam[str(r[0])].append(r)

                cf_rows = rt_conn.execute(
                    f"""
                    SELECT
                        conflict_id, sample_data_token, sample_token, scene_token,
                        camera_channel, conflict_type, cluster_id, detection_id,
                        class_name, u, v, range_m, ego_x, ego_y
                    FROM projected_conflicts
                    WHERE dataset_version = ? AND sample_token IN ({placeholders})
                    ORDER BY sample_data_token, conflict_id;
                    """,
                    [version, *batch_samples],
                ).fetchall()
                conflicts_by_cam: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
                for r in cf_rows:
                    conflicts_by_cam[str(r[1])].append(r)

                gt_rows = ev_conn.execute(
                    f"""
                    SELECT
                        annotation_token, sample_token, category_name, canonical_class,
                        is_exclusion_mask, visibility_level, num_lidar_pts, num_radar_pts,
                        tx, ty, tz, size_w, size_l, size_h, qw, qx, qy, qz
                    FROM gt_boxes_3d
                    WHERE dataset_version = ? AND sample_token IN ({placeholders})
                    ORDER BY sample_token, annotation_token;
                    """,
                    [version, *batch_samples],
                ).fetchall()
                gt_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
                for r in gt_rows:
                    gt_by_sample[str(r[1])].append(r)

                batch_gt_proj_rows: list[dict[str, Any]] = []
                batch_oracle_rows: list[dict[str, Any]] = []

                for sample_tok in batch_samples:
                    sample_cams = cams_by_sample.get(sample_tok, [])
                    sample_gts = gt_by_sample.get(sample_tok, [])

                    n_gt = len(sample_gts)
                    if n_gt > 0:
                        centers_g = np.array(
                            [[g[8], g[9], g[10]] for g in sample_gts], dtype=np.float64
                        )
                        sizes_wlh = np.array(
                            [[g[11], g[12], g[13]] for g in sample_gts], dtype=np.float64
                        )
                        quats_g = np.array(
                            [[g[14], g[15], g[16], g[17]] for g in sample_gts], dtype=np.float64
                        )
                    else:
                        centers_g = np.empty((0, 3), dtype=np.float64)
                        sizes_wlh = np.empty((0, 3), dtype=np.float64)
                        quats_g = np.empty((0, 4), dtype=np.float64)

                    for (
                        cam_sd_tok,
                        _s_tok,
                        scene_tok,
                        cam_chan,
                        cam_ep_tok,
                        cam_cs_tok,
                        width,
                        height,
                    ) in sample_cams:
                        cam_sd_str = str(cam_sd_tok)
                        cam_ego = ego_transforms[str(cam_ep_tok)]
                        cam_cal = cal_transforms[str(cam_cs_tok)]
                        intr_json, fx, fy, cx, cy = cal_intrinsics_meta[str(cam_cs_tok)]
                        intrinsics = _build_intrinsics(
                            intr_json, fx, fy, cx, cy, int(width), int(height)
                        )

                        boxes_2d, depths, ranges_ego, centers_ego, valid_mask = (
                            geom.project_boxes_3d_to_2d(
                                centers_global=centers_g,
                                sizes_wlh=sizes_wlh,
                                quats_wxyz=quats_g,
                                ego_cam_to_global=cam_ego,
                                cam_to_ego=cam_cal,
                                intrinsics=intrinsics,
                                min_depth=0.1,
                            )
                        )

                        r_ec2g = geom.quaternion_to_rotation_matrix(cam_ego.rotation_quat)
                        gt_ego_yaws = np.zeros(n_gt, dtype=np.float64)
                        for g_idx in range(n_gt):
                            r_box_g = geom.quaternion_to_rotation_matrix(quats_g[g_idx])
                            r_box_ego = r_ec2g.T @ r_box_g
                            gt_ego_yaws[g_idx] = math.atan2(
                                float(r_box_ego[1, 0]), float(r_box_ego[0, 0])
                            )

                        gt_proj_items: list[dict[str, Any]] = []
                        gt_idx_by_ann: dict[str, int] = {}
                        proj_idx_by_gt_idx: dict[int, int] = {}

                        for g_idx, g_row in enumerate(sample_gts):
                            ann_tok = str(g_row[0])
                            gt_idx_by_ann[ann_tok] = g_idx
                            if not bool(valid_mask[g_idx]):
                                continue
                            x1, y1, x2, y2 = [float(v) for v in boxes_2d[g_idx]]
                            area_px = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
                            item = {
                                "gt_proj_id": f"{cam_sd_str}:{ann_tok}",
                                "annotation_token": ann_tok,
                                "sample_data_token": cam_sd_str,
                                "sample_token": str(sample_tok),
                                "scene_token": str(scene_tok),
                                "dataset_version": version,
                                "camera_channel": str(cam_chan),
                                "category_name": str(g_row[2]),
                                "canonical_class": g_row[3],
                                "is_exclusion_mask": bool(g_row[4]),
                                "visibility_level": int(g_row[5]),
                                "num_lidar_pts": int(g_row[6]),
                                "num_radar_pts": int(g_row[7]),
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                                "area_px": area_px,
                                "depth_m": float(depths[g_idx]),
                                "range_m": float(ranges_ego[g_idx]),
                                "ego_x": float(centers_ego[g_idx, 0]),
                                "ego_y": float(centers_ego[g_idx, 1]),
                                "ego_z": float(centers_ego[g_idx, 2]),
                            }
                            proj_idx_by_gt_idx[g_idx] = len(gt_proj_items)
                            gt_proj_items.append(item)
                            batch_gt_proj_rows.append(item)
                            total_gt_proj += 1

                        cam_dets = dets_by_cam.get(cam_sd_str, [])
                        det_idx_by_id = {str(d[1]): idx for idx, d in enumerate(cam_dets)}
                        det_boxes = (
                            np.array([[d[4], d[5], d[6], d[7]] for d in cam_dets], dtype=np.float64)
                            if cam_dets
                            else np.empty((0, 4), dtype=np.float64)
                        )
                        gt_proj_boxes = (
                            np.array(
                                [
                                    [p["x1"], p["y1"], p["x2"], p["y2"]]
                                    for p in gt_proj_items
                                ],
                                dtype=np.float64,
                            )
                            if gt_proj_items
                            else np.empty((0, 4), dtype=np.float64)
                        )
                        iou_mat = geom.compute_iou_matrix(det_boxes, gt_proj_boxes)

                        cam_clusters = clusters_by_cam.get(cam_sd_str, [])
                        gt_has_radar_bev: set[int] = set()
                        for cl in cam_clusters:
                            for g_idx, _dist in _match_point_to_gt_boxes_bev(
                                float(cl[4]),
                                float(cl[5]),
                                centers_ego,
                                gt_ego_yaws,
                                sizes_wlh,
                            ):
                                gt_has_radar_bev.add(g_idx)

                        for cf in conflicts_by_cam.get(cam_sd_str, []):
                            cf_id = str(cf[0])
                            rt_type = str(cf[5])
                            det_id = cf[7]
                            det_cls = cf[8]
                            u_val = float(cf[9])
                            v_val = float(cf[10])
                            cl_range_m = float(cf[11]) if cf[11] is not None else None
                            cl_ego_x = float(cf[12]) if cf[12] is not None else None
                            cl_ego_y = float(cf[13]) if cf[13] is not None else None

                            matched_gt_row: tuple[Any, ...] | None = None
                            oracle_label = "AMBIGUOUS_HEAVY_OCCLUSION"
                            oracle_reason = "unresolved"
                            det_gt_iou_val: float | None = None
                            bev_dist_val: float | None = None

                            if rt_type == "UNMATCHED_RADAR_IN_FRUSTUM":
                                assert cl_ego_x is not None and cl_ego_y is not None
                                assert cl_range_m is not None
                                bev_matches = _match_point_to_gt_boxes_bev(
                                    cl_ego_x,
                                    cl_ego_y,
                                    centers_ego,
                                    gt_ego_yaws,
                                    sizes_wlh,
                                )

                                visible_cands: list[tuple[int, float]] = []
                                excl_cands: list[tuple[int, float]] = []
                                occluded_cands: list[tuple[int, float]] = []
                                for g_idx, b_dist in bev_matches:
                                    g_row = sample_gts[g_idx]
                                    if bool(g_row[4]):
                                        excl_cands.append((g_idx, b_dist))
                                    elif _is_visible_canonical_3d(g_row):
                                        p_idx = proj_idx_by_gt_idx.get(g_idx)
                                        if (
                                            p_idx is not None
                                            and float(gt_proj_items[p_idx]["area_px"])
                                            >= min_gt_proj_area_px
                                        ):
                                            visible_cands.append((g_idx, b_dist))
                                        else:
                                            occluded_cands.append((g_idx, b_dist))
                                    else:
                                        occluded_cands.append((g_idx, b_dist))

                                # Prefer visible canonical GT if closer than (or no) exclusion GT.
                                chosen_kind: str | None = None
                                chosen_pair: tuple[int, float] | None = None
                                if visible_cands and excl_cands:
                                    if visible_cands[0][1] <= excl_cands[0][1]:
                                        chosen_kind = "visible"
                                        chosen_pair = visible_cands[0]
                                    else:
                                        chosen_kind = "exclusion"
                                        chosen_pair = excl_cands[0]
                                elif visible_cands:
                                    chosen_kind = "visible"
                                    chosen_pair = visible_cands[0]
                                elif excl_cands:
                                    chosen_kind = "exclusion"
                                    chosen_pair = excl_cands[0]
                                elif occluded_cands:
                                    chosen_kind = "occluded"
                                    chosen_pair = occluded_cands[0]

                                if chosen_kind == "visible" and chosen_pair is not None:
                                    g_idx, b_dist = chosen_pair
                                    matched_gt_row = sample_gts[g_idx]
                                    bev_dist_val = b_dist
                                    p_idx = proj_idx_by_gt_idx[g_idx]
                                    max_iou = (
                                        float(np.max(iou_mat[:, p_idx]))
                                        if iou_mat.shape[0] > 0
                                        else 0.0
                                    )
                                    det_gt_iou_val = max_iou
                                    if max_iou >= det_gt_iou_threshold:
                                        oracle_label = "CONSISTENT_AGREEMENT"
                                        oracle_reason = "gt_already_detected_by_camera"
                                    else:
                                        oracle_label = "CAMERA_MISS_RADAR_CATCH"
                                        oracle_reason = "visible_canonical_gt_missed_by_camera"
                                elif chosen_kind == "exclusion" and chosen_pair is not None:
                                    g_idx, b_dist = chosen_pair
                                    matched_gt_row = sample_gts[g_idx]
                                    bev_dist_val = b_dist
                                    oracle_label = "EXCLUDED_UNMAPPED_OBJECT"
                                    oracle_reason = "barrier_cone_exclusion_mask"
                                elif chosen_kind == "occluded" and chosen_pair is not None:
                                    g_idx, b_dist = chosen_pair
                                    matched_gt_row = sample_gts[g_idx]
                                    bev_dist_val = b_dist
                                    oracle_label = "AMBIGUOUS_HEAVY_OCCLUSION"
                                    oracle_reason = "occluded_or_sparse_canonical_gt"
                                else:
                                    # Secondary 2D exclusion guard with depth check.
                                    excl_2d_idx: int | None = None
                                    best_range_diff = float("inf")
                                    for p_idx, p_item in enumerate(gt_proj_items):
                                        if not p_item["is_exclusion_mask"]:
                                            continue
                                        if (
                                            p_item["x1"] <= u_val <= p_item["x2"]
                                            and p_item["y1"] <= v_val <= p_item["y2"]
                                        ):
                                            r_diff = abs(float(p_item["range_m"]) - cl_range_m)
                                            if r_diff <= 3.0 and r_diff < best_range_diff:
                                                best_range_diff = r_diff
                                                excl_2d_idx = p_idx
                                    if excl_2d_idx is not None:
                                        p_item = gt_proj_items[excl_2d_idx]
                                        g_idx = gt_idx_by_ann[p_item["annotation_token"]]
                                        matched_gt_row = sample_gts[g_idx]
                                        oracle_label = "EXCLUDED_UNMAPPED_OBJECT"
                                        oracle_reason = "exclusion_mask_2d_depth_guard"
                                    elif cl_range_m > radar_ghost_max_range_m:
                                        oracle_label = "AMBIGUOUS_HEAVY_OCCLUSION"
                                        oracle_reason = "beyond_gt_eval_radius"
                                    else:
                                        oracle_label = "RADAR_GHOST_CLUTTER"
                                        oracle_reason = "no_gt_object_within_eval_radius"

                            elif rt_type == "UNMATCHED_CAMERA_DETECTION":
                                d_idx = (
                                    det_idx_by_id.get(str(det_id))
                                    if det_id is not None
                                    else None
                                )
                                if d_idx is not None and iou_mat.shape[1] > 0:
                                    p_idx, best_iou = _select_best_gt_by_iou(
                                        iou_mat[d_idx],
                                        gt_proj_items,
                                        preferred_class=str(det_cls) if det_cls else None,
                                        min_iou=0.30,
                                    )
                                    det_gt_iou_val = best_iou
                                else:
                                    p_idx = None
                                    det_gt_iou_val = 0.0

                                if p_idx is not None:
                                    p_item = gt_proj_items[p_idx]
                                    g_idx = gt_idx_by_ann[p_item["annotation_token"]]
                                    matched_gt_row = sample_gts[g_idx]
                                    if bool(matched_gt_row[4]):
                                        oracle_label = "EXCLUDED_UNMAPPED_OBJECT"
                                        oracle_reason = "camera_det_on_excluded_object"
                                    elif _is_visible_canonical_3d(matched_gt_row):
                                        if g_idx in gt_has_radar_bev:
                                            oracle_label = "CONSISTENT_AGREEMENT"
                                            oracle_reason = "radar_present_in_bev_margin"
                                        else:
                                            oracle_label = "RADAR_MISS_CAMERA_CATCH"
                                            oracle_reason = "visible_canonical_gt_missed_by_radar"
                                    else:
                                        oracle_label = "AMBIGUOUS_HEAVY_OCCLUSION"
                                        oracle_reason = "camera_det_on_occluded_gt"
                                else:
                                    oracle_label = "AMBIGUOUS_HEAVY_OCCLUSION"
                                    oracle_reason = "camera_false_positive_no_gt"

                            elif rt_type == "CROSS_MODAL_MATCH":
                                d_idx = (
                                    det_idx_by_id.get(str(det_id))
                                    if det_id is not None
                                    else None
                                )
                                p_idx: int | None = None
                                if d_idx is not None and iou_mat.shape[1] > 0:
                                    p_idx, best_iou = _select_best_gt_by_iou(
                                        iou_mat[d_idx],
                                        gt_proj_items,
                                        preferred_class=str(det_cls) if det_cls else None,
                                        min_iou=0.30,
                                    )
                                    det_gt_iou_val = best_iou

                                bev_matches = (
                                    _match_point_to_gt_boxes_bev(
                                        cl_ego_x,
                                        cl_ego_y,
                                        centers_ego,
                                        gt_ego_yaws,
                                        sizes_wlh,
                                    )
                                    if (cl_ego_x is not None and cl_ego_y is not None)
                                    else []
                                )

                                vis_g_idx: int | None = None
                                excl_g_idx: int | None = None
                                occ_g_idx: int | None = None

                                if p_idx is not None:
                                    g_idx = gt_idx_by_ann[gt_proj_items[p_idx]["annotation_token"]]
                                    g_row = sample_gts[g_idx]
                                    if bool(g_row[4]):
                                        excl_g_idx = g_idx
                                    elif _is_visible_canonical_3d(g_row):
                                        vis_g_idx = g_idx
                                    else:
                                        occ_g_idx = g_idx

                                if vis_g_idx is None:
                                    for g_idx, b_dist in bev_matches:
                                        g_row = sample_gts[g_idx]
                                        if bool(g_row[4]) and excl_g_idx is None:
                                            excl_g_idx = g_idx
                                            bev_dist_val = b_dist
                                        elif _is_visible_canonical_3d(g_row):
                                            vis_g_idx = g_idx
                                            bev_dist_val = b_dist
                                            break
                                        elif occ_g_idx is None:
                                            occ_g_idx = g_idx
                                            bev_dist_val = b_dist
                                elif bev_matches:
                                    for g_idx, b_dist in bev_matches:
                                        if g_idx == vis_g_idx:
                                            bev_dist_val = b_dist
                                            break

                                if vis_g_idx is not None:
                                    matched_gt_row = sample_gts[vis_g_idx]
                                    oracle_label = "CONSISTENT_AGREEMENT"
                                    oracle_reason = "cross_modal_verified_canonical_gt"
                                elif excl_g_idx is not None:
                                    matched_gt_row = sample_gts[excl_g_idx]
                                    oracle_label = "EXCLUDED_UNMAPPED_OBJECT"
                                    oracle_reason = "cross_modal_on_excluded_object"
                                else:
                                    if occ_g_idx is not None:
                                        matched_gt_row = sample_gts[occ_g_idx]
                                    oracle_label = "AMBIGUOUS_HEAVY_OCCLUSION"
                                    oracle_reason = "cross_modal_unverified_or_occluded"

                            label_counter[oracle_label] += 1
                            total_oracle += 1
                            batch_oracle_rows.append(
                                {
                                    "conflict_id": cf_id,
                                    "sample_data_token": cam_sd_str,
                                    "sample_token": str(sample_tok),
                                    "scene_token": str(scene_tok),
                                    "dataset_version": version,
                                    "camera_channel": str(cam_chan),
                                    "runtime_conflict_type": rt_type,
                                    "oracle_label": oracle_label,
                                    "oracle_reason": oracle_reason,
                                    "matched_annotation_token": (
                                        str(matched_gt_row[0]) if matched_gt_row else None
                                    ),
                                    "gt_category_name": (
                                        str(matched_gt_row[2]) if matched_gt_row else None
                                    ),
                                    "gt_canonical_class": (
                                        matched_gt_row[3] if matched_gt_row else None
                                    ),
                                    "is_exclusion_mask": (
                                        bool(matched_gt_row[4]) if matched_gt_row else False
                                    ),
                                    "gt_visibility_level": (
                                        int(matched_gt_row[5]) if matched_gt_row else None
                                    ),
                                    "gt_num_lidar_pts": (
                                        int(matched_gt_row[6]) if matched_gt_row else None
                                    ),
                                    "gt_num_radar_pts": (
                                        int(matched_gt_row[7]) if matched_gt_row else None
                                    ),
                                    "det_gt_iou": det_gt_iou_val,
                                    "cluster_gt_bev_dist_m": bev_dist_val,
                                }
                            )

                _bulk_insert_arrow(
                    ev_conn, "gt_boxes_2d_proj", batch_gt_proj_rows, _GT_2D_PROJ_SCHEMA
                )
                _bulk_insert_arrow(
                    ev_conn, "eval_conflict_oracle", batch_oracle_rows, _EVAL_ORACLE_SCHEMA
                )
                done_samples = min(len(sample_tokens), start + len(batch_samples))
                chunk_idx = (start // max(1, chunk_samples)) + 1
                if chunk_idx % 10 == 0 or done_samples == len(sample_tokens):
                    print(
                        f"[build-conflicts:eval_oracle:{version}] "
                        f"samples={done_samples}/{len(sample_tokens)} "
                        f"gt_2d={total_gt_proj} oracle={total_oracle}",
                        file=sys.stderr,
                    )

            ev_conn.commit()
        except Exception:
            ev_conn.rollback()
            raise
    finally:
        rt_conn.close()
        ev_conn.close()

    return OracleSummary(
        dataset_version=version,
        gt_boxes_2d_proj=total_gt_proj,
        eval_conflict_oracle=total_oracle,
        label_counts=dict(sorted(label_counter.items())),
    )
