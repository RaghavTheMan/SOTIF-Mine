"""Parity and fallback tests for the C++17 pybind11 GeometryBackend."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from collections import defaultdict
from typing import Any

import duckdb
import numpy as np
import pytest

from sotif_mine.config import EVAL_DB_PATH, RUNTIME_DB_PATH
from sotif_mine.geometry import (
    CameraIntrinsics,
    CppGeometryBackend,
    GeometryBackend,
    NumPyGeometryBackend,
    RigidTransform,
    build_radar_clusters_for_frame,
    cpp_backend,
    get_geometry_backend,
    is_cpp_extension_available,
)


def _require_cpp_or_skip() -> None:
    if not is_cpp_extension_available():
        if os.environ.get("SOTIF_REQUIRE_CPP") == "1":
            pytest.fail(
                "SOTIF_REQUIRE_CPP=1 is set, but compiled _sotif_geom_cpp is not importable."
            )
        pytest.skip("Compiled _sotif_geom_cpp extension not present on this platform.")


def test_automatic_numpy_fallback_when_cpp_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify automatic NumPy fallback when the compiled C++ extension is absent."""
    monkeypatch.setattr(cpp_backend, "_cpp_ext", None)
    assert is_cpp_extension_available() is False
    with pytest.raises(ImportError):
        CppGeometryBackend()

    preferred = get_geometry_backend(prefer_cpp=True)
    assert isinstance(preferred, NumPyGeometryBackend)
    assert preferred.backend_name == "numpy"

    explicit_np = get_geometry_backend(prefer_cpp=False)
    assert isinstance(explicit_np, NumPyGeometryBackend)
    assert explicit_np.backend_name == "numpy"


def test_platform_default_backend_selection() -> None:
    """Verify unpatched backend selection matches platform availability expectations."""
    backend = get_geometry_backend(prefer_cpp=True)
    assert isinstance(backend, GeometryBackend)

    if os.environ.get("SOTIF_REQUIRE_CPP") == "1":
        assert is_cpp_extension_available() is True
        assert isinstance(backend, CppGeometryBackend)
        assert backend.backend_name == "cpp"
    elif sys.platform == "win32" and not is_cpp_extension_available():
        assert isinstance(backend, NumPyGeometryBackend)
        assert backend.backend_name == "numpy"


def test_cpp_backend_edge_cases_and_errors() -> None:
    """Verify edge cases, NaN/Inf handling, tie-breaking, and error parity on C++ backend."""
    _require_cpp_or_skip()
    cpp = CppGeometryBackend()
    npy = NumPyGeometryBackend()

    # Quaternions: identity, unnormalized, random
    rng = np.random.default_rng(42)
    quats = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([2.5, -1.0, 0.5, 3.0]),
        rng.normal(size=4),
        rng.normal(size=4),
    ]
    for q in quats:
        np.testing.assert_allclose(
            cpp.quaternion_to_rotation_matrix(q),
            npy.quaternion_to_rotation_matrix(q),
            atol=1e-12,
        )

    with pytest.raises(ValueError):
        cpp.quaternion_to_rotation_matrix(np.zeros(4))

    # Empty inputs for all 5 array methods
    id_tf = RigidTransform(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    intr = CameraIntrinsics(
        np.array([[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]), 1600, 900
    )

    p_cpp = cpp.project_radar_to_camera(
        np.empty((0, 3)), np.empty((0, 2)), id_tf, id_tf, id_tf, id_tf, intr
    )
    assert p_cpp.u.shape == (0,) and p_cpp.u.dtype == np.float64
    assert p_cpp.in_frustum.shape == (0,) and p_cpp.in_frustum.dtype == bool
    assert p_cpp.points_cam.shape == (0, 3)
    assert p_cpp.points_ego_cam.shape == (0, 3)
    assert p_cpp.vel_ego_cam.shape == (0, 2)

    b_cpp, d_cpp, r_cpp, c_cpp, v_cpp = cpp.project_boxes_3d_to_2d(
        np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 4)), id_tf, id_tf, intr
    )
    assert b_cpp.shape == (0, 4) and d_cpp.shape == (0,) and r_cpp.shape == (0,)
    assert c_cpp.shape == (0, 3) and v_cpp.shape == (0,) and v_cpp.dtype == bool

    lbl_cpp = cpp.cluster_radar_points(np.empty((0, 2)), np.empty((0, 2)))
    assert lbl_cpp.shape == (0,) and lbl_cpp.dtype == np.int32

    m_cpp = cpp.match_clusters_to_boxes_2d(np.empty((0, 2)), np.array([[0.0, 0.0, 10.0, 10.0]]))
    assert m_cpp.cluster_matched_box_idx.shape == (0,)
    assert m_cpp.box_matched_cluster_idx.tolist() == [-1]
    assert m_cpp.cluster_to_box_dist_px.shape == (0,)

    m_cpp_nb = cpp.match_clusters_to_boxes_2d(np.array([[5.0, 5.0]]), np.empty((0, 4)))
    assert m_cpp_nb.cluster_matched_box_idx.tolist() == [-1]
    assert m_cpp_nb.box_matched_cluster_idx.shape == (0,)
    assert np.isposinf(m_cpp_nb.cluster_to_box_dist_px[0])

    assert cpp.compute_iou_matrix(np.empty((0, 4)), np.empty((0, 4))).shape == (0, 0)

    # Mismatched count errors
    with pytest.raises(ValueError):
        cpp.project_radar_to_camera(
            np.zeros((2, 3)), np.zeros((3, 2)), id_tf, id_tf, id_tf, id_tf, intr
        )
    with pytest.raises(ValueError):
        cpp.cluster_radar_points(np.zeros((2, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        cpp.project_boxes_3d_to_2d(
            np.zeros((2, 3)), np.zeros((1, 3)), np.zeros((2, 4)), id_tf, id_tf, intr
        )

    # Behind-camera depth <= 1e-9 yields NaN u, v identically
    pts_behind = np.array([[1.0, 2.0, 0.0], [1.0, 2.0, -5.0], [0.0, 0.0, 10.0]])
    vel_behind = np.array([[1.0, -1.0], [0.5, 0.5], [0.0, 2.0]])
    pr_c = cpp.project_radar_to_camera(pts_behind, vel_behind, id_tf, id_tf, id_tf, id_tf, intr)
    pr_n = npy.project_radar_to_camera(pts_behind, vel_behind, id_tf, id_tf, id_tf, id_tf, intr)
    np.testing.assert_allclose(pr_c.u, pr_n.u, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(pr_c.v, pr_n.v, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(pr_c.depth, pr_n.depth, atol=1e-12)
    assert np.array_equal(pr_c.in_frustum, pr_n.in_frustum)

    # Tie-breaking on (center_dist, box_area, box_idx) and many-to-one matching
    boxes = np.array(
        [
            [0.0, 0.0, 100.0, 100.0],  # center (50, 50), area 10000
            [20.0, 20.0, 80.0, 80.0],  # center (50, 50), area 3600 (wins tie!)
            [20.0, 20.0, 80.0, 80.0],  # identical box, higher idx
        ]
    )
    uv = np.array([[50.0, 50.0], [50.0, 50.0], [500.0, 500.0]])
    mc = cpp.match_clusters_to_boxes_2d(uv, boxes, margin_px=20.0)
    mn = npy.match_clusters_to_boxes_2d(uv, boxes, margin_px=20.0)
    assert np.array_equal(mc.cluster_matched_box_idx, mn.cluster_matched_box_idx)
    assert mc.cluster_matched_box_idx.tolist() == [1, 1, -1]
    assert np.array_equal(mc.box_matched_cluster_idx, mn.box_matched_cluster_idx)
    np.testing.assert_allclose(mc.cluster_to_box_dist_px, mn.cluster_to_box_dist_px, atol=1e-12)

    # Degenerate zero-area boxes in compute_iou_matrix
    deg_a = np.array([[10.0, 10.0, 10.0, 20.0], [0.0, 0.0, 10.0, 10.0]])
    deg_b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
    np.testing.assert_allclose(
        cpp.compute_iou_matrix(deg_a, deg_b),
        npy.compute_iou_matrix(deg_a, deg_b),
        atol=1e-12,
    )


def test_cpp_parity_100plus_real_v1_0_mini_frames() -> None:
    """Verify atol=1e-6 parity across 150 real v1.0-mini frames for all geometry methods."""
    _require_cpp_or_skip()
    assert RUNTIME_DB_PATH.is_file(), "sotif_runtime.duckdb must exist"
    assert EVAL_DB_PATH.is_file(), "sotif_eval.duckdb must exist"

    cpp = CppGeometryBackend()
    npy = NumPyGeometryBackend()

    rt_conn = duckdb.connect(str(RUNTIME_DB_PATH), read_only=True)
    ev_conn = duckdb.connect(str(EVAL_DB_PATH), read_only=True)
    try:
        sample_tokens = [
            str(r[0])
            for r in rt_conn.execute(
                """
                SELECT sample_token FROM samples
                WHERE dataset_version = 'v1.0-mini'
                ORDER BY scene_token, timestamp, sample_token
                LIMIT 25;
                """
            ).fetchall()
        ]
        assert len(sample_tokens) == 25
        placeholders = ", ".join(["?"] * len(sample_tokens))

        cal_rows = rt_conn.execute(
            """
            SELECT calibrated_sensor_token, tx, ty, tz, qw, qx, qy, qz, intrinsic_json
            FROM calibrated_sensors;
            """
        ).fetchall()
        cal_tfs: dict[str, RigidTransform] = {}
        cal_intr_json: dict[str, str | None] = {}
        for tok, tx, ty, tz, qw, qx, qy, qz, intr_json in cal_rows:
            cal_tfs[str(tok)] = RigidTransform(
                np.array([tx, ty, tz], dtype=np.float64),
                np.array([qw, qx, qy, qz], dtype=np.float64),
            )
            cal_intr_json[str(tok)] = intr_json

        ego_rows = rt_conn.execute(
            f"""
            SELECT ego_pose_token, tx, ty, tz, qw, qx, qy, qz
            FROM ego_poses
            WHERE dataset_version = 'v1.0-mini' AND sample_token IN ({placeholders});
            """,
            sample_tokens,
        ).fetchall()
        ego_tfs = {
            str(tok): RigidTransform(
                np.array([tx, ty, tz], dtype=np.float64),
                np.array([qw, qx, qy, qz], dtype=np.float64),
            )
            for tok, tx, ty, tz, qw, qx, qy, qz in ego_rows
        }

        cams_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, sample_token, scene_token, channel,
                   ego_pose_token, calibrated_sensor_token, width, height
            FROM camera_frames
            WHERE dataset_version = 'v1.0-mini' AND sample_token IN ({placeholders})
            ORDER BY sample_token, channel;
            """,
            sample_tokens,
        ).fetchall():
            cams_by_sample[str(r[1])].append(r)

        sweeps_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, sample_token, channel,
                   ego_pose_token, calibrated_sensor_token
            FROM radar_sweeps
            WHERE dataset_version = 'v1.0-mini' AND sample_token IN ({placeholders})
            ORDER BY sample_token, channel;
            """,
            sample_tokens,
        ).fetchall():
            sweeps_by_sample[str(r[1])].append(r)

        pts_by_sweep: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, point_idx, x, y, z, vx_comp, vy_comp,
                   rcs, dyn_prop, invalid_state, ambig_state
            FROM radar_points
            WHERE dataset_version = 'v1.0-mini' AND sample_token IN ({placeholders})
            ORDER BY sample_data_token, point_idx;
            """,
            sample_tokens,
        ).fetchall():
            pts_by_sweep[str(r[0])].append(r)

        dets_by_cam: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in rt_conn.execute(
            f"""
            SELECT sample_data_token, x1, y1, x2, y2
            FROM detector_boxes_2d
            WHERE dataset_version = 'v1.0-mini'
              AND sample_token IN ({placeholders})
              AND class_name IS NOT NULL
              AND score >= 0.45
            ORDER BY sample_data_token, detection_id;
            """,
            sample_tokens,
        ).fetchall():
            dets_by_cam[str(r[0])].append(r)

        gts_by_sample: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
        for r in ev_conn.execute(
            f"""
            SELECT sample_token, tx, ty, tz, size_w, size_l, size_h, qw, qx, qy, qz
            FROM gt_boxes_3d
            WHERE dataset_version = 'v1.0-mini' AND sample_token IN ({placeholders})
            ORDER BY sample_token, annotation_token;
            """,
            sample_tokens,
        ).fetchall():
            gts_by_sample[str(r[0])].append(r)
    finally:
        rt_conn.close()
        ev_conn.close()

    frames_checked = 0
    total_sweeps_projected = 0
    total_radar_points = 0
    total_clusters = 0
    total_gt_boxes = 0

    for sample_tok in sample_tokens:
        sample_sweeps = []
        for sw_tok, _s_tok, r_chan, r_ep, r_cs in sweeps_by_sample[sample_tok]:
            rows = pts_by_sweep.get(str(sw_tok), [])
            if not rows:
                continue
            sample_sweeps.append(
                {
                    "sd_token": str(sw_tok),
                    "channel": str(r_chan),
                    "ego_pose": ego_tfs[str(r_ep)],
                    "cal_sensor": cal_tfs[str(r_cs)],
                    "xyz": np.array([[p[2], p[3], p[4]] for p in rows], dtype=np.float64),
                    "vel": np.array([[p[5], p[6]] for p in rows], dtype=np.float64),
                    "point_idx": np.array([p[1] for p in rows], dtype=np.int64),
                    "rcs": np.array([p[7] for p in rows], dtype=np.float64),
                    "dyn_prop": np.array([p[8] for p in rows], dtype=np.int64),
                    "invalid_state": np.array([p[9] for p in rows], dtype=np.int64),
                    "ambig_state": np.array([p[10] for p in rows], dtype=np.int64),
                }
            )

        gt_rows = gts_by_sample[sample_tok]
        if gt_rows:
            gt_centers = np.array([[g[1], g[2], g[3]] for g in gt_rows], dtype=np.float64)
            gt_sizes = np.array([[g[4], g[5], g[6]] for g in gt_rows], dtype=np.float64)
            gt_quats = np.array([[g[7], g[8], g[9], g[10]] for g in gt_rows], dtype=np.float64)
        else:
            gt_centers = np.empty((0, 3), dtype=np.float64)
            gt_sizes = np.empty((0, 3), dtype=np.float64)
            gt_quats = np.empty((0, 4), dtype=np.float64)

        for cam_sd, _s_tok, scene_tok, cam_chan, cam_ep, cam_cs, width, height in cams_by_sample[
            sample_tok
        ]:
            cam_sd_str = str(cam_sd)
            ego_cam = ego_tfs[str(cam_ep)]
            cam_cal = cal_tfs[str(cam_cs)]
            intr_raw = cal_intr_json[str(cam_cs)]
            assert intr_raw is not None
            intr = CameraIntrinsics(json.loads(intr_raw), int(width), int(height))

            in_u, in_v, in_depth, in_ego_pts, in_ego_vel = [], [], [], [], []
            in_rcs, in_dyn, in_inv, in_ambig, in_idx = [], [], [], [], []
            in_sw_toks: list[str] = []
            in_sw_chans: list[str] = []

            for sw in sample_sweeps:
                pc = cpp.project_radar_to_camera(
                    sw["xyz"], sw["vel"], sw["cal_sensor"], sw["ego_pose"], ego_cam, cam_cal, intr
                )
                pn = npy.project_radar_to_camera(
                    sw["xyz"], sw["vel"], sw["cal_sensor"], sw["ego_pose"], ego_cam, cam_cal, intr
                )
                np.testing.assert_allclose(pc.u, pn.u, atol=1e-6, equal_nan=True)
                np.testing.assert_allclose(pc.v, pn.v, atol=1e-6, equal_nan=True)
                d_gt_min = pn.depth > 1.0
                if np.any(d_gt_min):
                    np.testing.assert_allclose(
                        pc.u[d_gt_min], pn.u[d_gt_min], rtol=0.0, atol=1e-6
                    )
                    np.testing.assert_allclose(
                        pc.v[d_gt_min], pn.v[d_gt_min], rtol=0.0, atol=1e-6
                    )
                np.testing.assert_allclose(pc.depth, pn.depth, rtol=0.0, atol=1e-6)
                assert np.array_equal(pc.in_frustum, pn.in_frustum)
                np.testing.assert_allclose(pc.points_cam, pn.points_cam, rtol=0.0, atol=1e-6)
                np.testing.assert_allclose(
                    pc.points_ego_cam, pn.points_ego_cam, rtol=0.0, atol=1e-6
                )
                np.testing.assert_allclose(pc.vel_ego_cam, pn.vel_ego_cam, rtol=0.0, atol=1e-6)

                total_sweeps_projected += 1
                total_radar_points += int(sw["xyz"].shape[0])

                ego_range = np.hypot(pn.points_ego_cam[:, 0], pn.points_ego_cam[:, 1])
                keep = pn.in_frustum & (ego_range <= 80.0)
                if not np.any(keep):
                    continue
                in_u.append(pn.u[keep])
                in_v.append(pn.v[keep])
                in_depth.append(pn.depth[keep])
                in_ego_pts.append(pn.points_ego_cam[keep])
                in_ego_vel.append(pn.vel_ego_cam[keep])
                in_rcs.append(sw["rcs"][keep])
                in_dyn.append(sw["dyn_prop"][keep])
                in_inv.append(sw["invalid_state"][keep])
                in_ambig.append(sw["ambig_state"][keep])
                in_idx.append(sw["point_idx"][keep])
                n_keep = int(np.sum(keep))
                in_sw_toks.extend([sw["sd_token"]] * n_keep)
                in_sw_chans.extend([sw["channel"]] * n_keep)

            if in_u:
                u_all = np.concatenate(in_u)
                v_all = np.concatenate(in_v)
                d_all = np.concatenate(in_depth)
                ep_all = np.vstack(in_ego_pts)
                ev_all = np.vstack(in_ego_vel)
                lbl_c = cpp.cluster_radar_points(ep_all[:, :2], ev_all, eps_xy=2.0, eps_vel=2.0)
                lbl_n = npy.cluster_radar_points(ep_all[:, :2], ev_all, eps_xy=2.0, eps_vel=2.0)
                assert np.array_equal(lbl_c, lbl_n)

                cl_c = build_radar_clusters_for_frame(
                    cam_sd_str,
                    sample_tok,
                    str(scene_tok),
                    "v1.0-mini",
                    str(cam_chan),
                    u_all,
                    v_all,
                    d_all,
                    ep_all,
                    ev_all,
                    np.concatenate(in_rcs),
                    np.concatenate(in_dyn),
                    np.concatenate(in_inv),
                    np.concatenate(in_ambig),
                    in_sw_toks,
                    np.concatenate(in_idx),
                    in_sw_chans,
                    backend=cpp,
                )
                cl_n = build_radar_clusters_for_frame(
                    cam_sd_str,
                    sample_tok,
                    str(scene_tok),
                    "v1.0-mini",
                    str(cam_chan),
                    u_all,
                    v_all,
                    d_all,
                    ep_all,
                    ev_all,
                    np.concatenate(in_rcs),
                    np.concatenate(in_dyn),
                    np.concatenate(in_inv),
                    np.concatenate(in_ambig),
                    in_sw_toks,
                    np.concatenate(in_idx),
                    in_sw_chans,
                    backend=npy,
                )
                assert len(cl_c) == len(cl_n)
                for a, b in zip(cl_c, cl_n, strict=True):
                    for fld in dataclasses.fields(a):
                        va = getattr(a, fld.name)
                        vb = getattr(b, fld.name)
                        if isinstance(va, float):
                            assert np.isclose(va, vb, atol=1e-6, rtol=0.0)
                        else:
                            assert va == vb
                total_clusters += len(cl_n)
                cluster_uv = np.array([[c.u_center, c.v_center] for c in cl_n], dtype=np.float64)
            else:
                cluster_uv = np.empty((0, 2), dtype=np.float64)

            det_rows = dets_by_cam.get(cam_sd_str, [])
            det_boxes = (
                np.array([[d[1], d[2], d[3], d[4]] for d in det_rows], dtype=np.float64)
                if det_rows
                else np.empty((0, 4), dtype=np.float64)
            )
            mc = cpp.match_clusters_to_boxes_2d(cluster_uv, det_boxes, margin_px=20.0)
            mn = npy.match_clusters_to_boxes_2d(cluster_uv, det_boxes, margin_px=20.0)
            assert np.array_equal(mc.cluster_matched_box_idx, mn.cluster_matched_box_idx)
            assert np.array_equal(mc.box_matched_cluster_idx, mn.box_matched_cluster_idx)
            np.testing.assert_allclose(
                mc.cluster_to_box_dist_px, mn.cluster_to_box_dist_px, rtol=0.0, atol=1e-6
            )

            bc, dc, rc, cec, vc = cpp.project_boxes_3d_to_2d(
                gt_centers, gt_sizes, gt_quats, ego_cam, cam_cal, intr, min_depth=0.1
            )
            bn, dn, rn, cen, vn = npy.project_boxes_3d_to_2d(
                gt_centers, gt_sizes, gt_quats, ego_cam, cam_cal, intr, min_depth=0.1
            )
            assert np.array_equal(vc, vn)
            np.testing.assert_allclose(bc, bn, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(dc, dn, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(rc, rn, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(cec, cen, rtol=0.0, atol=1e-6)
            total_gt_boxes += int(gt_centers.shape[0])

            gt_valid_boxes = bn[vn]
            iou_c = cpp.compute_iou_matrix(det_boxes, gt_valid_boxes)
            iou_n = npy.compute_iou_matrix(det_boxes, gt_valid_boxes)
            np.testing.assert_allclose(iou_c, iou_n, rtol=0.0, atol=1e-6)

            frames_checked += 1

    assert frames_checked >= 150
    assert total_sweeps_projected >= 700
    assert total_radar_points >= 30000
    assert total_clusters >= 500
    assert total_gt_boxes >= 1000
