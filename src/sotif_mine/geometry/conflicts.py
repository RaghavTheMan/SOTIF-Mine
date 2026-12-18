"""Runtime cross-modal radar-camera projection and conflict candidate builder."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.geometry.base import (
    CameraIntrinsics,
    GeometryBackend,
    RigidTransform,
    get_geometry_backend,
)
from sotif_mine.geometry.clustering import RadarCluster, build_radar_clusters_for_frame
from sotif_mine.ingest.schema import init_runtime_schema


@dataclass(frozen=True)
class RuntimeConflictSummary:
    """Summary counts for runtime radar clustering and projected conflict generation."""

    dataset_version: str
    backend_name: str
    samples_processed: int
    camera_frames_processed: int
    radar_clusters: int
    projected_conflicts: int
    unmatched_radar_in_frustum: int
    unmatched_camera_detection: int
    cross_modal_match: int


def _clip_roi(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    w = float(width)
    h = float(height)
    cx1 = float(np.clip(min(x1, x2), 0.0, w))
    cy1 = float(np.clip(min(y1, y2), 0.0, h))
    cx2 = float(np.clip(max(x1, x2), 0.0, w))
    cy2 = float(np.clip(max(y1, y2), 0.0, h))
    return cx1, cy1, cx2, cy2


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
            raise ValueError("Missing camera intrinsics for frame.")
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


_RADAR_CLUSTER_SCHEMA = pa.schema(
    [
        pa.field("cluster_id", pa.string()),
        pa.field("sample_data_token", pa.string()),
        pa.field("sample_token", pa.string()),
        pa.field("scene_token", pa.string()),
        pa.field("dataset_version", pa.string()),
        pa.field("camera_channel", pa.string()),
        pa.field("radar_channel", pa.string()),
        pa.field("cluster_point_count", pa.int32()),
        pa.field("valid_point_count", pa.int32()),
        pa.field("invalid_point_count", pa.int32()),
        pa.field("ambig_valid_count", pa.int32()),
        pa.field("u_center", pa.float64()),
        pa.field("v_center", pa.float64()),
        pa.field("u_min", pa.float64()),
        pa.field("v_min", pa.float64()),
        pa.field("u_max", pa.float64()),
        pa.field("v_max", pa.float64()),
        pa.field("depth_m", pa.float64()),
        pa.field("range_m", pa.float64()),
        pa.field("ego_x", pa.float64()),
        pa.field("ego_y", pa.float64()),
        pa.field("ego_z", pa.float64()),
        pa.field("vx_comp_ego", pa.float64()),
        pa.field("vy_comp_ego", pa.float64()),
        pa.field("speed_comp_mps", pa.float64()),
        pa.field("radial_vel_mps", pa.float64()),
        pa.field("mean_rcs", pa.float64()),
        pa.field("max_rcs", pa.float64()),
        pa.field("dominant_dyn_prop", pa.int32()),
        pa.field("dominant_invalid_state", pa.int32()),
        pa.field("dominant_ambig_state", pa.int32()),
        pa.field("member_point_refs_json", pa.string()),
    ]
)

_PROJECTED_CONFLICT_SCHEMA = pa.schema(
    [
        pa.field("conflict_id", pa.string()),
        pa.field("sample_data_token", pa.string()),
        pa.field("sample_token", pa.string()),
        pa.field("scene_token", pa.string()),
        pa.field("dataset_version", pa.string()),
        pa.field("camera_channel", pa.string()),
        pa.field("conflict_type", pa.string()),
        pa.field("cluster_id", pa.string(), nullable=True),
        pa.field("detection_id", pa.string(), nullable=True),
        pa.field("class_name", pa.string(), nullable=True),
        pa.field("det_score", pa.float64(), nullable=True),
        pa.field("u", pa.float64()),
        pa.field("v", pa.float64()),
        pa.field("roi_x1", pa.float64()),
        pa.field("roi_y1", pa.float64()),
        pa.field("roi_x2", pa.float64()),
        pa.field("roi_y2", pa.float64()),
        pa.field("range_m", pa.float64(), nullable=True),
        pa.field("depth_m", pa.float64(), nullable=True),
        pa.field("ego_x", pa.float64(), nullable=True),
        pa.field("ego_y", pa.float64(), nullable=True),
        pa.field("vx_comp_ego", pa.float64(), nullable=True),
        pa.field("vy_comp_ego", pa.float64(), nullable=True),
        pa.field("speed_comp_mps", pa.float64(), nullable=True),
        pa.field("radial_vel_mps", pa.float64(), nullable=True),
        pa.field("max_rcs", pa.float64(), nullable=True),
        pa.field("mean_rcs", pa.float64(), nullable=True),
        pa.field("cluster_point_count", pa.int32(), nullable=True),
        pa.field("valid_point_count", pa.int32(), nullable=True),
        pa.field("invalid_point_count", pa.int32(), nullable=True),
        pa.field("dominant_invalid_state", pa.int32(), nullable=True),
        pa.field("dominant_ambig_state", pa.int32(), nullable=True),
        pa.field("dominant_dyn_prop", pa.int32(), nullable=True),
        pa.field("nearest_det_dist_px", pa.float64(), nullable=True),
    ]
)


def build_runtime_conflicts(
    runtime_db_path: Path,
    version: str,
    det_score_threshold: float = 0.45,
    match_margin_px: float = 20.0,
    max_range_m: float = 80.0,
    min_box_area_px: float = 400.0,
    eps_xy: float = 2.0,
    eps_vel: float = 2.0,
    chunk_samples: int = 50,
    backend: GeometryBackend | None = None,
) -> RuntimeConflictSummary:
    """Project radar sweeps into camera frames and populate observable `projected_conflicts`."""
    safe_db_path = assert_runtime_path_allowed(runtime_db_path)
    geom = backend if backend is not None else get_geometry_backend(prefer_cpp=True)

    conn = duckdb.connect(str(safe_db_path))
    try:
        init_runtime_schema(conn)

        cal_rows = conn.execute(
            """
            SELECT
                calibrated_sensor_token, channel, modality,
                tx, ty, tz, qw, qx, qy, qz,
                fx, fy, cx, cy, intrinsic_json
            FROM calibrated_sensors;
            """
        ).fetchall()
        cal_transforms: dict[str, RigidTransform] = {}
        cal_intrinsics_meta: dict[
            str, tuple[str | None, float | None, float | None, float | None, float | None]
        ] = {}
        for (
            tok,
            _ch,
            _mod,
            tx,
            ty,
            tz,
            qw,
            qx,
            qy,
            qz,
            fx,
            fy,
            cx,
            cy,
            intr_json,
        ) in cal_rows:
            cal_transforms[str(tok)] = RigidTransform(
                translation=np.array([tx, ty, tz], dtype=np.float64),
                rotation_quat=np.array([qw, qx, qy, qz], dtype=np.float64),
            )
            cal_intrinsics_meta[str(tok)] = (intr_json, fx, fy, cx, cy)

        sample_rows = conn.execute(
            """
            SELECT sample_token, scene_token
            FROM samples
            WHERE dataset_version = ?
            ORDER BY scene_token, timestamp, sample_token;
            """,
            [version],
        ).fetchall()
        sample_tokens = [str(r[0]) for r in sample_rows]

        total_cam_frames = 0
        total_clusters = 0
        total_conflicts = 0
        count_unmatched_rad = 0
        count_unmatched_cam = 0
        count_matched = 0

        conn.begin()
        try:
            conn.execute("DELETE FROM projected_conflicts WHERE dataset_version = ?;", [version])
            conn.execute("DELETE FROM radar_clusters WHERE dataset_version = ?;", [version])

            for start in range(0, len(sample_tokens), max(1, chunk_samples)):
                batch_samples = sample_tokens[start : start + max(1, chunk_samples)]
                placeholders = ", ".join(["?"] * len(batch_samples))

                pose_rows = conn.execute(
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

                cam_rows = conn.execute(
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

                sweep_rows = conn.execute(
                    f"""
                    SELECT
                        sample_data_token, sample_token, channel,
                        ego_pose_token, calibrated_sensor_token
                    FROM radar_sweeps
                    WHERE dataset_version = ? AND sample_token IN ({placeholders})
                    ORDER BY sample_token, channel;
                    """,
                    [version, *batch_samples],
                ).fetchall()
                sweeps_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
                for r in sweep_rows:
                    sweeps_by_sample[str(r[1])].append(r)

                pt_rows = conn.execute(
                    f"""
                    SELECT
                        sample_data_token, point_idx, channel,
                        x, y, z, vx_comp, vy_comp, rcs, dyn_prop, invalid_state, ambig_state
                    FROM radar_points
                    WHERE dataset_version = ? AND sample_token IN ({placeholders})
                    ORDER BY sample_data_token, point_idx;
                    """,
                    [version, *batch_samples],
                ).fetchall()
                pts_by_sweep: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
                for r in pt_rows:
                    pts_by_sweep[str(r[0])].append(r)

                det_rows = conn.execute(
                    f"""
                    SELECT
                        sample_data_token, detection_id, class_name, score,
                        x1, y1, x2, y2, area_px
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

                batch_cluster_rows: list[dict[str, Any]] = []
                batch_conflict_rows: list[dict[str, Any]] = []

                for sample_tok in batch_samples:
                    sample_cams = cams_by_sample.get(sample_tok, [])
                    sample_sweeps = sweeps_by_sample.get(sample_tok, [])

                    # Pre-extract arrays per radar sweep in this sample.
                    sweep_arrays: list[dict[str, Any]] = []
                    for sw_tok, _s_tok, r_chan, r_ep_tok, r_cs_tok in sample_sweeps:
                        sw_pts = pts_by_sweep.get(str(sw_tok), [])
                        if not sw_pts:
                            continue
                        xyz = np.array([[p[3], p[4], p[5]] for p in sw_pts], dtype=np.float64)
                        vel = np.array([[p[6], p[7]] for p in sw_pts], dtype=np.float64)
                        sweep_arrays.append(
                            {
                                "sd_token": str(sw_tok),
                                "channel": str(r_chan),
                                "ego_pose": ego_transforms[str(r_ep_tok)],
                                "cal_sensor": cal_transforms[str(r_cs_tok)],
                                "xyz": xyz,
                                "vel": vel,
                                "point_idx": np.array([p[1] for p in sw_pts], dtype=np.int64),
                                "rcs": np.array([p[8] for p in sw_pts], dtype=np.float64),
                                "dyn_prop": np.array([p[9] for p in sw_pts], dtype=np.int64),
                                "invalid_state": np.array([p[10] for p in sw_pts], dtype=np.int64),
                                "ambig_state": np.array([p[11] for p in sw_pts], dtype=np.int64),
                            }
                        )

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
                        total_cam_frames += 1
                        cam_sd_str = str(cam_sd_tok)
                        cam_ego_pose = ego_transforms[str(cam_ep_tok)]
                        cam_cal = cal_transforms[str(cam_cs_tok)]
                        intr_json, fx, fy, cx, cy = cal_intrinsics_meta[str(cam_cs_tok)]
                        intrinsics = _build_intrinsics(
                            intr_json, fx, fy, cx, cy, int(width), int(height)
                        )

                        in_u: list[np.ndarray] = []
                        in_v: list[np.ndarray] = []
                        in_depth: list[np.ndarray] = []
                        in_ego_pts: list[np.ndarray] = []
                        in_ego_vel: list[np.ndarray] = []
                        in_rcs: list[np.ndarray] = []
                        in_dyn: list[np.ndarray] = []
                        in_inv: list[np.ndarray] = []
                        in_ambig: list[np.ndarray] = []
                        in_pt_idx: list[np.ndarray] = []
                        in_sw_toks: list[str] = []
                        in_sw_chans: list[str] = []

                        for sw in sweep_arrays:
                            proj = geom.project_radar_to_camera(
                                points_xyz=sw["xyz"],
                                vel_xy_comp=sw["vel"],
                                radar_to_ego=sw["cal_sensor"],
                                ego_radar_to_global=sw["ego_pose"],
                                ego_cam_to_global=cam_ego_pose,
                                cam_to_ego=cam_cal,
                                intrinsics=intrinsics,
                                min_depth=1.0,
                                border_margin=1.0,
                            )
                            ego_range = np.hypot(
                                proj.points_ego_cam[:, 0], proj.points_ego_cam[:, 1]
                            )
                            keep = proj.in_frustum & (ego_range <= max_range_m)
                            if not np.any(keep):
                                continue
                            in_u.append(proj.u[keep])
                            in_v.append(proj.v[keep])
                            in_depth.append(proj.depth[keep])
                            in_ego_pts.append(proj.points_ego_cam[keep])
                            in_ego_vel.append(proj.vel_ego_cam[keep])
                            in_rcs.append(sw["rcs"][keep])
                            in_dyn.append(sw["dyn_prop"][keep])
                            in_inv.append(sw["invalid_state"][keep])
                            in_ambig.append(sw["ambig_state"][keep])
                            in_pt_idx.append(sw["point_idx"][keep])
                            n_keep = int(np.sum(keep))
                            in_sw_toks.extend([sw["sd_token"]] * n_keep)
                            in_sw_chans.extend([sw["channel"]] * n_keep)

                        if in_u:
                            clusters: list[RadarCluster] = build_radar_clusters_for_frame(
                                camera_sd_token=cam_sd_str,
                                sample_token=str(sample_tok),
                                scene_token=str(scene_tok),
                                dataset_version=version,
                                camera_channel=str(cam_chan),
                                u=np.concatenate(in_u),
                                v=np.concatenate(in_v),
                                depth=np.concatenate(in_depth),
                                points_ego_cam=np.vstack(in_ego_pts),
                                vel_ego_cam=np.vstack(in_ego_vel),
                                rcs=np.concatenate(in_rcs),
                                dyn_prop=np.concatenate(in_dyn),
                                invalid_state=np.concatenate(in_inv),
                                ambig_state=np.concatenate(in_ambig),
                                radar_sd_tokens=in_sw_toks,
                                point_indices=np.concatenate(in_pt_idx),
                                radar_channels=in_sw_chans,
                                eps_xy=eps_xy,
                                eps_vel=eps_vel,
                                backend=geom,
                            )
                        else:
                            clusters = []

                        for cl in clusters:
                            batch_cluster_rows.append(cl.to_row())
                        total_clusters += len(clusters)

                        cam_dets = dets_by_cam.get(cam_sd_str, [])
                        cluster_uv = (
                            np.array([[c.u_center, c.v_center] for c in clusters], dtype=np.float64)
                            if clusters
                            else np.empty((0, 2), dtype=np.float64)
                        )
                        det_boxes = (
                            np.array([[d[4], d[5], d[6], d[7]] for d in cam_dets], dtype=np.float64)
                            if cam_dets
                            else np.empty((0, 4), dtype=np.float64)
                        )
                        match_res = geom.match_clusters_to_boxes_2d(
                            cluster_uv=cluster_uv,
                            boxes_xyxy=det_boxes,
                            margin_px=match_margin_px,
                        )

                        cf_idx = 0
                        for c_idx, cl in enumerate(clusters):
                            b_idx = int(match_res.cluster_matched_box_idx[c_idx])
                            dist_px = float(match_res.cluster_to_box_dist_px[c_idx])
                            nearest_dist = dist_px if np.isfinite(dist_px) else None

                            if b_idx >= 0:
                                det = cam_dets[b_idx]
                                det_id, cls_name, det_score = (
                                    str(det[1]),
                                    str(det[2]),
                                    float(det[3]),
                                )
                                bx1, by1, bx2, by2 = (
                                    float(det[4]),
                                    float(det[5]),
                                    float(det[6]),
                                    float(det[7]),
                                )
                                ux1 = min(bx1, cl.u_min)
                                uy1 = min(by1, cl.v_min)
                                ux2 = max(bx2, cl.u_max)
                                uy2 = max(by2, cl.v_max)
                                pad_w = 0.10 * (ux2 - ux1)
                                pad_h = 0.10 * (uy2 - uy1)
                                rx1, ry1, rx2, ry2 = _clip_roi(
                                    ux1 - pad_w,
                                    uy1 - pad_h,
                                    ux2 + pad_w,
                                    uy2 + pad_h,
                                    int(width),
                                    int(height),
                                )
                                ctype = "CROSS_MODAL_MATCH"
                                count_matched += 1
                            else:
                                det_id, cls_name, det_score = None, None, None
                                half = float(np.clip(1800.0 / max(cl.depth_m, 1.0), 48.0, 200.0))
                                rx1, ry1, rx2, ry2 = _clip_roi(
                                    min(cl.u_center - half, cl.u_min),
                                    min(cl.v_center - half, cl.v_min),
                                    max(cl.u_center + half, cl.u_max),
                                    max(cl.v_center + half, cl.v_max),
                                    int(width),
                                    int(height),
                                )
                                ctype = "UNMATCHED_RADAR_IN_FRUSTUM"
                                count_unmatched_rad += 1

                            batch_conflict_rows.append(
                                {
                                    "conflict_id": f"{cam_sd_str}:cf{cf_idx:03d}",
                                    "sample_data_token": cam_sd_str,
                                    "sample_token": str(sample_tok),
                                    "scene_token": str(scene_tok),
                                    "dataset_version": version,
                                    "camera_channel": str(cam_chan),
                                    "conflict_type": ctype,
                                    "cluster_id": cl.cluster_id,
                                    "detection_id": det_id,
                                    "class_name": cls_name,
                                    "det_score": det_score,
                                    "u": cl.u_center,
                                    "v": cl.v_center,
                                    "roi_x1": rx1,
                                    "roi_y1": ry1,
                                    "roi_x2": rx2,
                                    "roi_y2": ry2,
                                    "range_m": cl.range_m,
                                    "depth_m": cl.depth_m,
                                    "ego_x": cl.ego_x,
                                    "ego_y": cl.ego_y,
                                    "vx_comp_ego": cl.vx_comp_ego,
                                    "vy_comp_ego": cl.vy_comp_ego,
                                    "speed_comp_mps": cl.speed_comp_mps,
                                    "radial_vel_mps": cl.radial_vel_mps,
                                    "max_rcs": cl.max_rcs,
                                    "mean_rcs": cl.mean_rcs,
                                    "cluster_point_count": cl.cluster_point_count,
                                    "valid_point_count": cl.valid_point_count,
                                    "invalid_point_count": cl.invalid_point_count,
                                    "dominant_invalid_state": cl.dominant_invalid_state,
                                    "dominant_ambig_state": cl.dominant_ambig_state,
                                    "dominant_dyn_prop": cl.dominant_dyn_prop,
                                    "nearest_det_dist_px": nearest_dist,
                                }
                            )
                            cf_idx += 1
                            total_conflicts += 1

                        for b_idx, det in enumerate(cam_dets):
                            if int(match_res.box_matched_cluster_idx[b_idx]) != -1:
                                continue
                            area_px = float(det[8])
                            if area_px < min_box_area_px:
                                continue
                            bx1, by1, bx2, by2 = (
                                float(det[4]),
                                float(det[5]),
                                float(det[6]),
                                float(det[7]),
                            )
                            pad_w = 0.15 * (bx2 - bx1)
                            pad_h = 0.15 * (by2 - by1)
                            rx1, ry1, rx2, ry2 = _clip_roi(
                                bx1 - pad_w,
                                by1 - pad_h,
                                bx2 + pad_w,
                                by2 + pad_h,
                                int(width),
                                int(height),
                            )
                            batch_conflict_rows.append(
                                {
                                    "conflict_id": f"{cam_sd_str}:cf{cf_idx:03d}",
                                    "sample_data_token": cam_sd_str,
                                    "sample_token": str(sample_tok),
                                    "scene_token": str(scene_tok),
                                    "dataset_version": version,
                                    "camera_channel": str(cam_chan),
                                    "conflict_type": "UNMATCHED_CAMERA_DETECTION",
                                    "cluster_id": None,
                                    "detection_id": str(det[1]),
                                    "class_name": str(det[2]),
                                    "det_score": float(det[3]),
                                    "u": 0.5 * (bx1 + bx2),
                                    "v": 0.5 * (by1 + by2),
                                    "roi_x1": rx1,
                                    "roi_y1": ry1,
                                    "roi_x2": rx2,
                                    "roi_y2": ry2,
                                    "range_m": None,
                                    "depth_m": None,
                                    "ego_x": None,
                                    "ego_y": None,
                                    "vx_comp_ego": None,
                                    "vy_comp_ego": None,
                                    "speed_comp_mps": None,
                                    "radial_vel_mps": None,
                                    "max_rcs": None,
                                    "mean_rcs": None,
                                    "cluster_point_count": None,
                                    "valid_point_count": None,
                                    "invalid_point_count": None,
                                    "dominant_invalid_state": None,
                                    "dominant_ambig_state": None,
                                    "dominant_dyn_prop": None,
                                    "nearest_det_dist_px": None,
                                }
                            )
                            cf_idx += 1
                            total_conflicts += 1
                            count_unmatched_cam += 1

                _bulk_insert_arrow(
                    conn, "radar_clusters", batch_cluster_rows, _RADAR_CLUSTER_SCHEMA
                )
                _bulk_insert_arrow(
                    conn, "projected_conflicts", batch_conflict_rows, _PROJECTED_CONFLICT_SCHEMA
                )
                done_samples = min(len(sample_tokens), start + len(batch_samples))
                chunk_idx = (start // max(1, chunk_samples)) + 1
                if chunk_idx % 10 == 0 or done_samples == len(sample_tokens):
                    print(
                        f"[build-conflicts:runtime:{version}] "
                        f"samples={done_samples}/{len(sample_tokens)} "
                        f"clusters={total_clusters} conflicts={total_conflicts}",
                        file=sys.stderr,
                    )

            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return RuntimeConflictSummary(
        dataset_version=version,
        backend_name=geom.backend_name,
        samples_processed=len(sample_tokens),
        camera_frames_processed=total_cam_frames,
        radar_clusters=total_clusters,
        projected_conflicts=total_conflicts,
        unmatched_radar_in_frustum=count_unmatched_rad,
        unmatched_camera_detection=count_unmatched_cam,
        cross_modal_match=count_matched,
    )
