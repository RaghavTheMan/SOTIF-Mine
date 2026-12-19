"""Honest C++17 pybind11 vs NumPy geometry benchmark on real nuScenes v1.0-mini frames."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from sotif_mine.config import PROJECT_ROOT, resolve_version_paths
from sotif_mine.geometry import (
    CameraIntrinsics,
    CppGeometryBackend,
    NumPyGeometryBackend,
    RigidTransform,
    cpp_backend,
    is_cpp_extension_available,
)


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _cpu_model() -> str:
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.size == 0:
        return 0.0
    both_nan = np.isnan(a_arr) & np.isnan(b_arr)
    both_inf = np.isinf(a_arr) & np.isinf(b_arr) & (np.sign(a_arr) == np.sign(b_arr))
    finite_mask = ~(both_nan | both_inf)
    if not np.any(finite_mask):
        return 0.0
    diff = np.abs(a_arr[finite_mask] - b_arr[finite_mask])
    if np.any(np.isnan(diff)):
        return float("inf")
    return float(np.max(diff))


def _summarize_us(samples_ns: list[int]) -> dict[str, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1000.0
    return {
        "p50_us": round(float(np.percentile(arr, 50)), 3),
        "p95_us": round(float(np.percentile(arr, 95)), 3),
        "p99_us": round(float(np.percentile(arr, 99)), 3),
        "mean_us": round(float(np.mean(arr)), 3),
        "min_us": round(float(np.min(arr)), 3),
        "max_us": round(float(np.max(arr)), 3),
    }


def _load_real_frames(
    num_frames: int,
    *,
    version: str = "v1.0-mini",
    split: str | None = None,
) -> list[dict[str, Any]]:
    paths = resolve_version_paths(version)
    num_samples = max(1, (num_frames + 5) // 6)
    rt_conn = duckdb.connect(str(paths.runtime_db_path), read_only=True)
    ev_conn = duckdb.connect(str(paths.eval_db_path), read_only=True)
    try:
        split_tokens: list[str] | None = None
        if split is not None:
            splits_path = paths.eval_dir / "splits.json"
            if not splits_path.is_file():
                raise FileNotFoundError(f"Split requested ({split!r}) but missing {splits_path}")
            splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
            key = f"{split}_scene_tokens"
            if key not in splits_data:
                raise KeyError(f"Missing {key!r} in {splits_path}")
            split_tokens = [str(t) for t in splits_data[key]]

        if split_tokens:
            sp_ph = ", ".join(["?"] * len(split_tokens))
            sample_tokens = [
                str(r[0])
                for r in rt_conn.execute(
                    f"""
                    SELECT sample_token FROM samples
                    WHERE dataset_version = ? AND scene_token IN ({sp_ph})
                    ORDER BY scene_token, timestamp, sample_token
                    LIMIT ?;
                    """,
                    [version, *split_tokens, num_samples],
                ).fetchall()
            ]
        else:
            sample_tokens = [
                str(r[0])
                for r in rt_conn.execute(
                    """
                    SELECT sample_token FROM samples
                    WHERE dataset_version = ?
                    ORDER BY scene_token, timestamp, sample_token
                    LIMIT ?;
                    """,
                    [version, num_samples],
                ).fetchall()
            ]
        placeholders = ", ".join(["?"] * len(sample_tokens))

        cal_tfs: dict[str, RigidTransform] = {}
        cal_intr_json: dict[str, str] = {}
        for tok, tx, ty, tz, qw, qx, qy, qz, intr_json in rt_conn.execute(
            """
            SELECT calibrated_sensor_token, tx, ty, tz, qw, qx, qy, qz, intrinsic_json
            FROM calibrated_sensors;
            """
        ).fetchall():
            cal_tfs[str(tok)] = RigidTransform(
                np.array([tx, ty, tz], dtype=np.float64),
                np.array([qw, qx, qy, qz], dtype=np.float64),
            )
            if intr_json is not None:
                cal_intr_json[str(tok)] = str(intr_json)

        ego_tfs = {
            str(tok): RigidTransform(
                np.array([tx, ty, tz], dtype=np.float64),
                np.array([qw, qx, qy, qz], dtype=np.float64),
            )
            for tok, tx, ty, tz, qw, qx, qy, qz in rt_conn.execute(
                f"""
                SELECT ego_pose_token, tx, ty, tz, qw, qx, qy, qz
                FROM ego_poses
                WHERE dataset_version = ? AND sample_token IN ({placeholders});
                """,
                [version, *sample_tokens],
            ).fetchall()
        }

        cams_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, sample_token, channel,
                   ego_pose_token, calibrated_sensor_token, width, height
            FROM camera_frames
            WHERE dataset_version = ? AND sample_token IN ({placeholders})
            ORDER BY sample_token, channel;
            """,
            [version, *sample_tokens],
        ).fetchall():
            cams_by_sample[str(r[1])].append(r)

        sweeps_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, sample_token, channel,
                   ego_pose_token, calibrated_sensor_token
            FROM radar_sweeps
            WHERE dataset_version = ? AND sample_token IN ({placeholders})
            ORDER BY sample_token, channel;
            """,
            [version, *sample_tokens],
        ).fetchall():
            sweeps_by_sample[str(r[1])].append(r)

        pts_by_sweep: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, x, y, z, vx_comp, vy_comp
            FROM radar_points
            WHERE dataset_version = ? AND sample_token IN ({placeholders})
            ORDER BY sample_data_token, point_idx;
            """,
            [version, *sample_tokens],
        ).fetchall():
            pts_by_sweep[str(r[0])].append(r)

        dets_by_cam: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, x1, y1, x2, y2
            FROM detector_boxes_2d
            WHERE dataset_version = ?
              AND sample_token IN ({placeholders})
              AND class_name IS NOT NULL
              AND score >= 0.45
            ORDER BY sample_data_token, detection_id;
            """,
            [version, *sample_tokens],
        ).fetchall():
            dets_by_cam[str(r[0])].append(r)

        gts_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in ev_conn.execute(
            f"""
            SELECT sample_token, tx, ty, tz, size_w, size_l, size_h, qw, qx, qy, qz
            FROM gt_boxes_3d
            WHERE dataset_version = ? AND sample_token IN ({placeholders})
            ORDER BY sample_token, annotation_token;
            """,
            [version, *sample_tokens],
        ).fetchall():
            gts_by_sample[str(r[0])].append(r)
    finally:
        rt_conn.close()
        ev_conn.close()

    npy_ref = NumPyGeometryBackend()
    frames: list[dict[str, Any]] = []
    for sample_tok in sample_tokens:
        sweeps = []
        for sw_tok, _s_tok, _r_chan, r_ep, r_cs in sweeps_by_sample[sample_tok]:
            rows = pts_by_sweep.get(str(sw_tok), [])
            if not rows:
                continue
            sweeps.append(
                {
                    "ego_pose": ego_tfs[str(r_ep)],
                    "cal_sensor": cal_tfs[str(r_cs)],
                    "xyz": np.ascontiguousarray(
                        [[p[1], p[2], p[3]] for p in rows], dtype=np.float64
                    ),
                    "vel": np.ascontiguousarray([[p[4], p[5]] for p in rows], dtype=np.float64),
                }
            )

        gt_rows = gts_by_sample[sample_tok]
        if gt_rows:
            gt_centers = np.ascontiguousarray(
                [[g[1], g[2], g[3]] for g in gt_rows], dtype=np.float64
            )
            gt_sizes = np.ascontiguousarray(
                [[g[4], g[5], g[6]] for g in gt_rows], dtype=np.float64
            )
            gt_quats = np.ascontiguousarray(
                [[g[7], g[8], g[9], g[10]] for g in gt_rows], dtype=np.float64
            )
        else:
            gt_centers = np.empty((0, 3), dtype=np.float64)
            gt_sizes = np.empty((0, 3), dtype=np.float64)
            gt_quats = np.empty((0, 4), dtype=np.float64)

        for cam_sd, _s_tok, _cam_chan, cam_ep, cam_cs, width, height in cams_by_sample[sample_tok]:
            if len(frames) >= num_frames:
                return frames
            ego_cam = ego_tfs[str(cam_ep)]
            cam_cal = cal_tfs[str(cam_cs)]
            intr = CameraIntrinsics(json.loads(cal_intr_json[str(cam_cs)]), int(width), int(height))

            in_u, in_v, in_ego_xy, in_vel_xy = [], [], [], []
            for sw in sweeps:
                pr = npy_ref.project_radar_to_camera(
                    sw["xyz"], sw["vel"], sw["cal_sensor"], sw["ego_pose"], ego_cam, cam_cal, intr
                )
                ego_range = np.hypot(pr.points_ego_cam[:, 0], pr.points_ego_cam[:, 1])
                keep = pr.in_frustum & (ego_range <= 80.0)
                if np.any(keep):
                    in_u.append(pr.u[keep])
                    in_v.append(pr.v[keep])
                    in_ego_xy.append(pr.points_ego_cam[keep, :2])
                    in_vel_xy.append(pr.vel_ego_cam[keep])

            if in_u:
                u_cat = np.ascontiguousarray(np.concatenate(in_u), dtype=np.float64)
                v_cat = np.ascontiguousarray(np.concatenate(in_v), dtype=np.float64)
                ego_xy = np.ascontiguousarray(np.vstack(in_ego_xy), dtype=np.float64)
                vel_xy = np.ascontiguousarray(np.vstack(in_vel_xy), dtype=np.float64)
                labels = npy_ref.cluster_radar_points(ego_xy, vel_xy, eps_xy=2.0, eps_vel=2.0)
                uniq = np.unique(labels)
                cluster_uv = np.ascontiguousarray(
                    [
                        [float(np.mean(u_cat[labels == c])), float(np.mean(v_cat[labels == c]))]
                        for c in uniq
                    ],
                    dtype=np.float64,
                )
            else:
                ego_xy = np.empty((0, 2), dtype=np.float64)
                vel_xy = np.empty((0, 2), dtype=np.float64)
                cluster_uv = np.empty((0, 2), dtype=np.float64)

            det_rows = dets_by_cam.get(str(cam_sd), [])
            det_boxes = (
                np.ascontiguousarray([[d[1], d[2], d[3], d[4]] for d in det_rows], dtype=np.float64)
                if det_rows
                else np.empty((0, 4), dtype=np.float64)
            )
            gt_b, _gt_d, _gt_r, _gt_c, gt_v = npy_ref.project_boxes_3d_to_2d(
                gt_centers, gt_sizes, gt_quats, ego_cam, cam_cal, intr, min_depth=0.1
            )
            gt_valid_boxes = np.ascontiguousarray(gt_b[gt_v], dtype=np.float64)

            frames.append(
                {
                    "ego_cam": ego_cam,
                    "cam_cal": cam_cal,
                    "intrinsics": intr,
                    "sweeps": sweeps,
                    "ego_xy": ego_xy,
                    "vel_xy": vel_xy,
                    "cluster_uv": cluster_uv,
                    "det_boxes": det_boxes,
                    "gt_centers": gt_centers,
                    "gt_sizes": gt_sizes,
                    "gt_quats": gt_quats,
                    "gt_valid_boxes": gt_valid_boxes,
                }
            )
    return frames


def _max_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.size == 0:
        return 0.0
    finite_mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    if not np.any(finite_mask):
        return 0.0
    diff = np.abs(a_arr[finite_mask] - b_arr[finite_mask])
    denom = np.maximum(np.abs(b_arr[finite_mask]), 1.0)
    return float(np.max(diff / denom))


def _verify_parity(
    frames: list[dict[str, Any]], cpp: CppGeometryBackend, npy: NumPyGeometryBackend
) -> dict[str, Any]:
    max_err = {
        "u_depth_gt_min_px": 0.0,
        "v_depth_gt_min_px": 0.0,
        "u_in_frustum_px": 0.0,
        "v_in_frustum_px": 0.0,
        "depth_m": 0.0,
        "points_cam_m": 0.0,
        "points_ego_cam_m": 0.0,
        "vel_ego_cam_mps": 0.0,
        "box_2d_px": 0.0,
        "box_depth_m": 0.0,
        "box_range_m": 0.0,
        "box_center_ego_m": 0.0,
        "cluster_to_box_dist_px": 0.0,
        "iou_matrix": 0.0,
    }
    all_pts_u_err = 0.0
    all_pts_v_err = 0.0
    all_pts_uv_rel_err = 0.0
    exact_mismatches = 0

    for fr in frames:
        for sw in fr["sweeps"]:
            pc = cpp.project_radar_to_camera(
                sw["xyz"],
                sw["vel"],
                sw["cal_sensor"],
                sw["ego_pose"],
                fr["ego_cam"],
                fr["cam_cal"],
                fr["intrinsics"],
            )
            pn = npy.project_radar_to_camera(
                sw["xyz"],
                sw["vel"],
                sw["cal_sensor"],
                sw["ego_pose"],
                fr["ego_cam"],
                fr["cam_cal"],
                fr["intrinsics"],
            )
            d_gt_min = pn.depth > 1.0
            if np.any(d_gt_min):
                max_err["u_depth_gt_min_px"] = max(
                    max_err["u_depth_gt_min_px"], _max_abs_err(pc.u[d_gt_min], pn.u[d_gt_min])
                )
                max_err["v_depth_gt_min_px"] = max(
                    max_err["v_depth_gt_min_px"], _max_abs_err(pc.v[d_gt_min], pn.v[d_gt_min])
                )
            if np.any(pn.in_frustum):
                max_err["u_in_frustum_px"] = max(
                    max_err["u_in_frustum_px"],
                    _max_abs_err(pc.u[pn.in_frustum], pn.u[pn.in_frustum]),
                )
                max_err["v_in_frustum_px"] = max(
                    max_err["v_in_frustum_px"],
                    _max_abs_err(pc.v[pn.in_frustum], pn.v[pn.in_frustum]),
                )
            all_pts_u_err = max(all_pts_u_err, _max_abs_err(pc.u, pn.u))
            all_pts_v_err = max(all_pts_v_err, _max_abs_err(pc.v, pn.v))
            all_pts_uv_rel_err = max(
                all_pts_uv_rel_err,
                _max_rel_err(pc.u, pn.u),
                _max_rel_err(pc.v, pn.v),
            )
            max_err["depth_m"] = max(max_err["depth_m"], _max_abs_err(pc.depth, pn.depth))
            max_err["points_cam_m"] = max(
                max_err["points_cam_m"], _max_abs_err(pc.points_cam, pn.points_cam)
            )
            max_err["points_ego_cam_m"] = max(
                max_err["points_ego_cam_m"], _max_abs_err(pc.points_ego_cam, pn.points_ego_cam)
            )
            max_err["vel_ego_cam_mps"] = max(
                max_err["vel_ego_cam_mps"], _max_abs_err(pc.vel_ego_cam, pn.vel_ego_cam)
            )
            if not np.array_equal(pc.in_frustum, pn.in_frustum):
                exact_mismatches += 1

        lbl_c = cpp.cluster_radar_points(fr["ego_xy"], fr["vel_xy"], eps_xy=2.0, eps_vel=2.0)
        lbl_n = npy.cluster_radar_points(fr["ego_xy"], fr["vel_xy"], eps_xy=2.0, eps_vel=2.0)
        if not np.array_equal(lbl_c, lbl_n):
            exact_mismatches += 1

        mc = cpp.match_clusters_to_boxes_2d(fr["cluster_uv"], fr["det_boxes"], margin_px=20.0)
        mn = npy.match_clusters_to_boxes_2d(fr["cluster_uv"], fr["det_boxes"], margin_px=20.0)
        if not np.array_equal(mc.cluster_matched_box_idx, mn.cluster_matched_box_idx):
            exact_mismatches += 1
        if not np.array_equal(mc.box_matched_cluster_idx, mn.box_matched_cluster_idx):
            exact_mismatches += 1
        max_err["cluster_to_box_dist_px"] = max(
            max_err["cluster_to_box_dist_px"],
            _max_abs_err(mc.cluster_to_box_dist_px, mn.cluster_to_box_dist_px),
        )

        bc, dc, rc, cec, vc = cpp.project_boxes_3d_to_2d(
            fr["gt_centers"],
            fr["gt_sizes"],
            fr["gt_quats"],
            fr["ego_cam"],
            fr["cam_cal"],
            fr["intrinsics"],
            min_depth=0.1,
        )
        bn, dn, rn, cen, vn = npy.project_boxes_3d_to_2d(
            fr["gt_centers"],
            fr["gt_sizes"],
            fr["gt_quats"],
            fr["ego_cam"],
            fr["cam_cal"],
            fr["intrinsics"],
            min_depth=0.1,
        )
        if not np.array_equal(vc, vn):
            exact_mismatches += 1
        max_err["box_2d_px"] = max(max_err["box_2d_px"], _max_abs_err(bc, bn))
        max_err["box_depth_m"] = max(max_err["box_depth_m"], _max_abs_err(dc, dn))
        max_err["box_range_m"] = max(max_err["box_range_m"], _max_abs_err(rc, rn))
        max_err["box_center_ego_m"] = max(max_err["box_center_ego_m"], _max_abs_err(cec, cen))

        ic = cpp.compute_iou_matrix(fr["det_boxes"], fr["gt_valid_boxes"])
        in_ = npy.compute_iou_matrix(fr["det_boxes"], fr["gt_valid_boxes"])
        max_err["iou_matrix"] = max(max_err["iou_matrix"], _max_abs_err(ic, in_))

    passed = (
        exact_mismatches == 0
        and all(v <= 1e-6 for v in max_err.values())
        and all_pts_uv_rel_err <= 1e-7
    )
    return {
        "atol": 1e-6,
        "rtol": 0.0,
        "near_plane_uv_rtol_gate": 1e-7,
        "frames_verified": len(frames),
        "exact_bool_or_int_mismatches": exact_mismatches,
        "max_abs_err": max_err,
        "all_points_near_plane_uv": {
            "max_abs_err_u_px": all_pts_u_err,
            "max_abs_err_v_px": all_pts_v_err,
            "max_rel_err_uv": all_pts_uv_rel_err,
            "note": (
                "Includes out-of-frustum points with depth ~3-19 mm (u ~1e6-1.6e7 px) "
                "where float64 perspective division amplifies 1e-13 m rounding."
            ),
        },
        "passed": passed,
    }


def _run_stage_frame(stage: str, backend: Any, fr: dict[str, Any]) -> None:
    if stage == "project_radar_to_camera":
        for sw in fr["sweeps"]:
            backend.project_radar_to_camera(
                sw["xyz"],
                sw["vel"],
                sw["cal_sensor"],
                sw["ego_pose"],
                fr["ego_cam"],
                fr["cam_cal"],
                fr["intrinsics"],
            )
    elif stage == "cluster_radar_points":
        backend.cluster_radar_points(fr["ego_xy"], fr["vel_xy"], eps_xy=2.0, eps_vel=2.0)
    elif stage == "match_clusters_to_boxes_2d":
        backend.match_clusters_to_boxes_2d(fr["cluster_uv"], fr["det_boxes"], margin_px=20.0)
    elif stage == "combined_runtime_frame_pipeline":
        for sw in fr["sweeps"]:
            backend.project_radar_to_camera(
                sw["xyz"],
                sw["vel"],
                sw["cal_sensor"],
                sw["ego_pose"],
                fr["ego_cam"],
                fr["cam_cal"],
                fr["intrinsics"],
            )
        backend.cluster_radar_points(fr["ego_xy"], fr["vel_xy"], eps_xy=2.0, eps_vel=2.0)
        backend.match_clusters_to_boxes_2d(fr["cluster_uv"], fr["det_boxes"], margin_px=20.0)
    elif stage == "project_boxes_3d_to_2d":
        backend.project_boxes_3d_to_2d(
            fr["gt_centers"],
            fr["gt_sizes"],
            fr["gt_quats"],
            fr["ego_cam"],
            fr["cam_cal"],
            fr["intrinsics"],
            min_depth=0.1,
        )
    elif stage == "compute_iou_matrix":
        backend.compute_iou_matrix(fr["det_boxes"], fr["gt_valid_boxes"])
    else:
        raise ValueError(f"Unknown benchmark stage: {stage}")


def _bench_boundary_overhead(
    cpp: CppGeometryBackend, npy: NumPyGeometryBackend, iters: int = 5000
) -> dict[str, Any]:
    id_tf = RigidTransform(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    intr = CameraIntrinsics(
        np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]]), 1600, 900
    )
    pts1 = np.array([[1.0, 0.5, 20.0]], dtype=np.float64)
    vel1 = np.array([[0.5, -0.2]], dtype=np.float64)
    xy1 = np.array([[20.0, 1.0]], dtype=np.float64)
    uv1 = np.array([[800.0, 450.0]], dtype=np.float64)
    box1 = np.array([[750.0, 400.0, 850.0, 500.0]], dtype=np.float64)

    ops = {
        "project_radar_to_camera_n1": lambda b: b.project_radar_to_camera(
            pts1, vel1, id_tf, id_tf, id_tf, id_tf, intr
        ),
        "cluster_radar_points_n1": lambda b: b.cluster_radar_points(xy1, vel1),
        "match_clusters_to_boxes_2d_n1": lambda b: b.match_clusters_to_boxes_2d(uv1, box1),
    }

    out: dict[str, Any] = {}
    for name, fn in ops.items():
        for _ in range(200):
            fn(cpp)
            fn(npy)
        cpp_ns: list[int] = []
        np_ns: list[int] = []
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            fn(cpp)
            cpp_ns.append(time.perf_counter_ns() - t0)
            t1 = time.perf_counter_ns()
            fn(npy)
            np_ns.append(time.perf_counter_ns() - t1)
        c_stats = _summarize_us(cpp_ns)
        n_stats = _summarize_us(np_ns)
        out[name] = {
            "iterations": iters,
            "cpp": c_stats,
            "numpy": n_stats,
            "speedup_p50_x": round(n_stats["p50_us"] / max(c_stats["p50_us"], 1e-9), 3),
        }
    return out


def _bench_dense_scaling(
    cpp: CppGeometryBackend, npy: NumPyGeometryBackend
) -> dict[str, Any]:
    rng = np.random.default_rng(1234)
    id_tf = RigidTransform(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    intr = CameraIntrinsics(
        np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]]), 1600, 900
    )
    results: dict[str, Any] = {}
    for n_pts in (500, 2000):
        pts = np.ascontiguousarray(rng.uniform(-30.0, 30.0, size=(n_pts, 3)), dtype=np.float64)
        pts[:, 2] = np.abs(pts[:, 2]) + 2.0
        vel = np.ascontiguousarray(rng.uniform(-10.0, 10.0, size=(n_pts, 2)), dtype=np.float64)
        xy = np.ascontiguousarray(rng.uniform(0.0, 60.0, size=(n_pts, 2)), dtype=np.float64)
        iters = 40 if n_pts == 500 else 10

        for op_name, fn in (
            (
                f"project_radar_to_camera_n{n_pts}",
                lambda b, p=pts, v=vel: b.project_radar_to_camera(
                    p, v, id_tf, id_tf, id_tf, id_tf, intr
                ),
            ),
            (
                f"cluster_radar_points_n{n_pts}",
                lambda b, x=xy, v=vel: b.cluster_radar_points(x, v, eps_xy=2.0, eps_vel=2.0),
            ),
        ):
            for _ in range(3):
                fn(cpp)
                fn(npy)
            c_ns, n_ns = [], []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                fn(cpp)
                c_ns.append(time.perf_counter_ns() - t0)
                t1 = time.perf_counter_ns()
                fn(npy)
                n_ns.append(time.perf_counter_ns() - t1)
            c_stats = _summarize_us(c_ns)
            n_stats = _summarize_us(n_ns)
            results[op_name] = {
                "n_points": n_pts,
                "iterations": iters,
                "cpp": c_stats,
                "numpy": n_stats,
                "speedup_p50_x": round(n_stats["p50_us"] / max(c_stats["p50_us"], 1e-9), 3),
                "speedup_mean_x": round(n_stats["mean_us"] / max(c_stats["mean_us"], 1e-9), 3),
            }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark CppGeometryBackend vs NumPyGeometryBackend."
    )
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--num-frames", type=int, default=240)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "geom_benchmark" / "results.json",
    )
    args = parser.parse_args()

    if not is_cpp_extension_available():
        print(
            "ERROR: Compiled '_sotif_geom_cpp' extension is not available on this platform.\n"
            "On native Windows without MSVC/CMake, run this benchmark inside WSL2 Ubuntu-24.04.",
            file=sys.stderr,
        )
        return 1

    cpp = CppGeometryBackend()
    npy = NumPyGeometryBackend()
    frames = _load_real_frames(args.num_frames, version=args.version, split=args.split)
    if len(frames) < 100:
        print(
            f"ERROR: Expected >= 100 real {args.version} frames, got {len(frames)}.",
            file=sys.stderr,
        )
        return 1

    parity = _verify_parity(frames, cpp, npy)
    if not parity["passed"]:
        print(
            f"ERROR: Numerical parity gate failed: {json.dumps(parity, indent=2)}",
            file=sys.stderr,
        )
        return 2

    stages = [
        "project_radar_to_camera",
        "cluster_radar_points",
        "match_clusters_to_boxes_2d",
        "combined_runtime_frame_pipeline",
        "project_boxes_3d_to_2d",
        "compute_iou_matrix",
    ]

    # Full warmup pass over all frames on both backends.
    for stage in stages:
        for fr in frames:
            _run_stage_frame(stage, cpp, fr)
            _run_stage_frame(stage, npy, fr)

    stage_results: dict[str, Any] = {}
    for stage in stages:
        cpp_frame_ns: list[int] = []
        np_frame_ns: list[int] = []
        cpp_batch_ms: list[float] = []
        np_batch_ms: list[float] = []

        for rep in range(args.repeats):
            order = ("cpp", "numpy") if rep % 2 == 0 else ("numpy", "cpp")
            for name in order:
                backend = cpp if name == "cpp" else npy
                t_batch_0 = time.perf_counter_ns()
                per_frame: list[int] = []
                for fr in frames:
                    t0 = time.perf_counter_ns()
                    _run_stage_frame(stage, backend, fr)
                    per_frame.append(time.perf_counter_ns() - t0)
                batch_ms = (time.perf_counter_ns() - t_batch_0) / 1e6
                if name == "cpp":
                    cpp_frame_ns.extend(per_frame)
                    cpp_batch_ms.append(batch_ms)
                else:
                    np_frame_ns.extend(per_frame)
                    np_batch_ms.append(batch_ms)

        c_lat = _summarize_us(cpp_frame_ns)
        n_lat = _summarize_us(np_frame_ns)
        c_mean_ms = float(statistics.mean(cpp_batch_ms))
        n_mean_ms = float(statistics.mean(np_batch_ms))
        c_med_ms = float(statistics.median(cpp_batch_ms))
        n_med_ms = float(statistics.median(np_batch_ms))

        stage_results[stage] = {
            "single_frame": {
                "cpp": c_lat,
                "numpy": n_lat,
                "speedup_p50_x": round(n_lat["p50_us"] / max(c_lat["p50_us"], 1e-9), 3),
                "speedup_p95_x": round(n_lat["p95_us"] / max(c_lat["p95_us"], 1e-9), 3),
                "speedup_mean_x": round(n_lat["mean_us"] / max(c_lat["mean_us"], 1e-9), 3),
            },
            "batch": {
                "frames_per_batch": len(frames),
                "repeats": args.repeats,
                "cpp": {
                    "mean_total_ms": round(c_mean_ms, 3),
                    "median_total_ms": round(c_med_ms, 3),
                    "throughput_fps": round(len(frames) / (c_mean_ms / 1000.0), 2),
                },
                "numpy": {
                    "mean_total_ms": round(n_mean_ms, 3),
                    "median_total_ms": round(n_med_ms, 3),
                    "throughput_fps": round(len(frames) / (n_mean_ms / 1000.0), 2),
                },
                "speedup_mean_x": round(n_mean_ms / max(c_mean_ms, 1e-9), 3),
                "speedup_median_x": round(n_med_ms / max(c_med_ms, 1e-9), 3),
            },
        }

    boundary_overhead = _bench_boundary_overhead(cpp, npy, iters=5000)
    dense_scaling = _bench_dense_scaling(cpp, npy)

    try:
        import pybind11

        pybind11_ver = pybind11.__version__
    except ImportError:
        pybind11_ver = "unknown"

    build_info = getattr(cpp_backend._cpp_ext, "BUILD_INFO", "unknown")
    total_sweeps = sum(len(f["sweeps"]) for f in frames)
    total_pts = sum(int(sw["xyz"].shape[0]) for f in frames for sw in f["sweeps"])
    total_infrustum_pts = sum(int(f["ego_xy"].shape[0]) for f in frames)
    total_clusters = sum(int(f["cluster_uv"].shape[0]) for f in frames)
    total_dets = sum(int(f["det_boxes"].shape[0]) for f in frames)
    total_gts = sum(int(f["gt_centers"].shape[0]) for f in frames)

    payload = {
        "benchmark": "sotif_mine_m7_geometry_cpp_vs_numpy",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "environment": {
            "platform": platform.platform(),
            "in_wsl2": "microsoft" in platform.release().lower() or "WSL_DISTRO_NAME" in os.environ,
            "cpu_model": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "duckdb_version": duckdb.__version__,
            "pybind11_version": pybind11_ver,
            "cpp_build_info": str(build_info),
        },
        "dataset": {
            "version": args.version,
            "split": args.split,
            "camera_frames": len(frames),
            "radar_sweeps_projected": total_sweeps,
            "raw_radar_points_projected": total_pts,
            "in_frustum_radar_points_clustered": total_infrustum_pts,
            "mean_in_frustum_points_per_frame": round(total_infrustum_pts / len(frames), 2),
            "clusters_matched": total_clusters,
            "mean_clusters_per_frame": round(total_clusters / len(frames), 2),
            "detector_boxes_2d": total_dets,
            "gt_boxes_3d": total_gts,
        },
        "parity": parity,
        "stages": stage_results,
        "pybind11_boundary_overhead_n1": boundary_overhead,
        "dense_4d_radar_scaling_synthetic": dense_scaling,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote honest benchmark report to {args.output}")
    print(f"Parity passed={parity['passed']} (max_err={max(parity['max_abs_err'].values()):.3e})")
    for st in stages:
        sf = stage_results[st]["single_frame"]
        bt = stage_results[st]["batch"]
        print(
            f"  {st:32s} | "
            f"p50 cpp={sf['cpp']['p50_us']:7.2f}us vs "
            f"np={sf['numpy']['p50_us']:7.2f}us ({sf['speedup_p50_x']:.2f}x) | "
            f"batch {bt['cpp']['mean_total_ms']:6.2f}ms vs "
            f"{bt['numpy']['mean_total_ms']:6.2f}ms ({bt['speedup_mean_x']:.2f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
