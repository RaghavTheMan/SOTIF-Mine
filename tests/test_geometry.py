"""Unit and integration tests for Milestone 2 deterministic geometry and clustering."""

from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sotif_mine.config import PROJECT_ROOT, RUNTIME_DB_PATH
from sotif_mine.geometry import (
    CameraIntrinsics,
    CppGeometryBackend,
    NumPyGeometryBackend,
    RigidTransform,
    build_radar_clusters_for_frame,
    get_geometry_backend,
    is_cpp_extension_available,
)


def _wxyz_to_scipy_rot(quat_wxyz: np.ndarray) -> Rotation:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return Rotation.from_quat([x, y, z, w])


def test_quaternion_to_rotation_matrix_analytical() -> None:
    """Verify identity, 90-deg axes, normalization, orthogonality, and +1 determinant."""
    backend = NumPyGeometryBackend()

    r_id = backend.quaternion_to_rotation_matrix(np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(r_id, np.eye(3), atol=1e-12)

    # 90-deg yaw (+z): [1, 0, 0] -> [0, 1, 0]
    c45 = math.cos(math.pi / 4.0)
    s45 = math.sin(math.pi / 4.0)
    r_yaw90 = backend.quaternion_to_rotation_matrix(np.array([2.0 * c45, 0.0, 0.0, 2.0 * s45]))
    np.testing.assert_allclose(r_yaw90 @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)

    # 90-deg pitch (+y): [1, 0, 0] -> [0, 0, -1]
    r_pitch90 = backend.quaternion_to_rotation_matrix(np.array([c45, 0.0, s45, 0.0]))
    np.testing.assert_allclose(r_pitch90 @ np.array([1.0, 0.0, 0.0]), [0.0, 0.0, -1.0], atol=1e-12)

    # 90-deg roll (+x): [0, 1, 0] -> [0, 0, 1]
    r_roll90 = backend.quaternion_to_rotation_matrix(np.array([c45, s45, 0.0, 0.0]))
    np.testing.assert_allclose(r_roll90 @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-12)

    for mat in (r_id, r_yaw90, r_pitch90, r_roll90):
        np.testing.assert_allclose(mat.T @ mat, np.eye(3), atol=1e-12)
        assert float(np.linalg.det(mat)) == pytest.approx(1.0, abs=1e-12)


def test_project_radar_ego_motion_timestamp_compensation() -> None:
    """Verify moving ego between t_r and t_c shifts projected camera coordinates accurately."""
    backend = NumPyGeometryBackend()
    # Identity sensor extrinsics: camera looks along +Z_cam = +X_ego? Let's use cam +Z = +X_ego:
    # cam_x = -y_ego, cam_y = -z_ego, cam_z = +x_ego => R_c2e columns are cam axes in ego:
    # cam_x=[0,-1,0], cam_y=[0,0,-1], cam_z=[1,0,0]
    r_c2e = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    q_c2e_xyzw = Rotation.from_matrix(r_c2e).as_quat()
    q_c2e_wxyz = np.array([q_c2e_xyzw[3], q_c2e_xyzw[0], q_c2e_xyzw[1], q_c2e_xyzw[2]])

    radar_to_ego = RigidTransform(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    ego_radar = RigidTransform(np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
    # Ego drove +2.0 m forward along +X between t_r and t_c.
    ego_cam = RigidTransform(np.array([2.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
    cam_to_ego = RigidTransform(np.zeros(3), q_c2e_wxyz)
    intrinsics = CameraIntrinsics(
        k_matrix=np.array([[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]),
        width=1600,
        height=900,
    )

    # Radar point at t_r is at x=22.0, y=0.0, z=0.0 -> at t_c, ego is 2 m closer (ego_x = 20.0).
    proj = backend.project_radar_to_camera(
        points_xyz=np.array([[22.0, 0.0, 0.0]]),
        vel_xy_comp=np.array([[1.5, -0.5]]),
        radar_to_ego=radar_to_ego,
        ego_radar_to_global=ego_radar,
        ego_cam_to_global=ego_cam,
        cam_to_ego=cam_to_ego,
        intrinsics=intrinsics,
    )
    assert proj.depth[0] == pytest.approx(20.0, abs=1e-9)
    assert proj.points_ego_cam[0, 0] == pytest.approx(20.0, abs=1e-9)
    assert proj.u[0] == pytest.approx(800.0, abs=1e-9)
    assert proj.v[0] == pytest.approx(450.0, abs=1e-9)
    assert bool(proj.in_frustum[0]) is True


def test_project_boxes_3d_to_2d_clipping_and_orientation() -> None:
    """Verify in-front, behind-camera, near-plane straddling, and width/length orientation."""
    backend = NumPyGeometryBackend()
    r_c2e = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    q_c2e_xyzw = Rotation.from_matrix(r_c2e).as_quat()
    q_c2e_wxyz = np.array([q_c2e_xyzw[3], q_c2e_xyzw[0], q_c2e_xyzw[1], q_c2e_xyzw[2]])

    ego_cam = RigidTransform(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    cam_to_ego = RigidTransform(np.zeros(3), q_c2e_wxyz)
    intrinsics = CameraIntrinsics(
        k_matrix=np.array([[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]),
        width=1600,
        height=900,
    )

    # Box 0: in front at x=20m, w=2, l=4, h=2, yaw=0 -> spans u around +-1m at z=18..22
    # Box 1: completely behind camera at x=-10m -> valid=False
    # Box 2: straddling camera near plane at x=1.0m, length=4.0m (x=-1..+3m) -> clipped cleanly
    centers = np.array([[20.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sizes = np.array([[2.0, 4.0, 2.0], [2.0, 4.0, 2.0], [2.0, 4.0, 2.0]])
    quats = np.array([[1.0, 0.0, 0.0, 0.0]] * 3)

    boxes, depths, ranges, _ego_c, valid = backend.project_boxes_3d_to_2d(
        centers, sizes, quats, ego_cam, cam_to_ego, intrinsics, min_depth=0.5
    )
    assert valid.tolist() == [True, False, True]
    assert depths[0] == pytest.approx(20.0, abs=1e-9)
    assert ranges[0] == pytest.approx(20.0, abs=1e-9)

    # At x=18 (front face of Box 0), y=+-1 -> u = 800 -+ 1000/18 = [744.44, 855.56]
    assert boxes[0, 0] == pytest.approx(800.0 - 1000.0 / 18.0, abs=1e-6)
    assert boxes[0, 2] == pytest.approx(800.0 + 1000.0 / 18.0, abs=1e-6)
    # Straddling box clipped at z=0.5 must stay well-ordered and within image bounds.
    assert boxes[2, 0] < boxes[2, 2]
    assert boxes[2, 1] < boxes[2, 3]
    assert boxes[2, 0] >= 0.0 and boxes[2, 2] <= 1600.0


def test_cluster_radar_points_and_valid_centroid_priority() -> None:
    """Verify spatial+velocity clustering, determinism, and valid-point centroid priority."""
    backend = NumPyGeometryBackend()
    ego_xy = np.array(
        [
            [20.0, 0.0],
            [20.8, 0.5],
            [20.4, 0.2],  # same spatial cluster as 0,1, different velocity!
            [40.0, -5.0],
        ]
    )
    vel_xy = np.array(
        [
            [5.0, 0.0],
            [5.2, 0.1],
            [-3.0, 0.0],  # velocity diff > 2.0 splits it
            [0.0, 0.0],
        ]
    )
    labels = backend.cluster_radar_points(ego_xy, vel_xy, eps_xy=2.0, eps_vel=2.0)
    assert labels.tolist() == [0, 0, 1, 2]

    # Build clusters where point 1 has invalid_state=7 while point 0 is valid (invalid_state=0).
    clusters = build_radar_clusters_for_frame(
        camera_sd_token="cam_tok",
        sample_token="samp_tok",
        scene_token="scene_tok",
        dataset_version="test",
        camera_channel="CAM_FRONT",
        u=np.array([800.0, 900.0, 810.0, 400.0]),
        v=np.array([450.0, 460.0, 455.0, 440.0]),
        depth=np.array([20.0, 20.8, 20.4, 40.0]),
        points_ego_cam=np.column_stack((ego_xy, np.zeros(4))),
        vel_ego_cam=vel_xy,
        rcs=np.array([10.0, 14.0, 5.0, 2.0]),
        dyn_prop=np.array([0, 0, 1, 1]),
        invalid_state=np.array([0, 7, 0, 4]),
        ambig_state=np.array([3, 3, 3, 1]),
        radar_sd_tokens=["r0", "r0", "r0", "r1"],
        point_indices=np.array([0, 1, 2, 0]),
        radar_channels=["RADAR_FRONT", "RADAR_FRONT", "RADAR_FRONT", "RADAR_FRONT_LEFT"],
        eps_xy=2.0,
        eps_vel=2.0,
        backend=backend,
    )
    assert len(clusters) == 3
    # Sorted by depth_m ascending -> cluster at depth=20.0 comes first
    c0 = clusters[0]
    assert c0.cluster_point_count == 2
    assert c0.valid_point_count == 1
    assert c0.invalid_point_count == 1
    # Valid point (u=800) prioritized over invalid_state=7 point (u=900) for centroid
    assert c0.u_center == pytest.approx(800.0)
    assert c0.max_rcs == pytest.approx(14.0)
    assert c0.mean_rcs == pytest.approx(12.0)


def test_match_clusters_to_boxes_many_to_one_and_margin() -> None:
    """Verify inside-box, margin_px, outside-margin, and many-to-one cluster matching."""
    backend = NumPyGeometryBackend()
    boxes = np.array(
        [
            [100.0, 100.0, 250.0, 200.0],  # large box 0
            [500.0, 100.0, 560.0, 160.0],  # small box 1
        ]
    )
    cluster_uv = np.array(
        [
            [120.0, 150.0],  # inside box 0
            [265.0, 150.0],  # 15 px from box 0 (within margin 20) -> also matches box 0
            [590.0, 130.0],  # 30 px from box 1 (outside margin 20) -> unmatched
        ]
    )
    res = backend.match_clusters_to_boxes_2d(cluster_uv, boxes, margin_px=20.0)
    assert res.cluster_matched_box_idx.tolist() == [0, 0, -1]
    assert res.box_matched_cluster_idx[0] == 0  # closer to center of box 0
    assert res.box_matched_cluster_idx[1] == -1
    assert res.cluster_to_box_dist_px[0] == pytest.approx(0.0)
    assert res.cluster_to_box_dist_px[1] == pytest.approx(15.0)
    assert res.cluster_to_box_dist_px[2] == pytest.approx(30.0)


def test_real_v1_0_mini_projection_parity_with_scipy_all_channels() -> None:
    """Cross-check NumPy projection on real v1.0-mini across all 5 radar x 6 camera channels."""
    assert RUNTIME_DB_PATH.is_file(), "sotif_runtime.duckdb must exist"
    backend = NumPyGeometryBackend()
    conn = duckdb.connect(str(RUNTIME_DB_PATH), read_only=True)
    try:
        sample_tok = conn.execute(
            """
            SELECT sample_token FROM samples
            WHERE dataset_version='v1.0-mini' ORDER BY timestamp LIMIT 1;
            """
        ).fetchone()[0]
        cams = conn.execute(
            """
            SELECT cf.channel, cf.width, cf.height,
                   ep.tx, ep.ty, ep.tz, ep.qw, ep.qx, ep.qy, ep.qz,
                   cs.tx, cs.ty, cs.tz, cs.qw, cs.qx, cs.qy, cs.qz, cs.intrinsic_json
            FROM camera_frames cf
            JOIN ego_poses ep ON cf.ego_pose_token = ep.ego_pose_token
            JOIN calibrated_sensors cs ON cf.calibrated_sensor_token = cs.calibrated_sensor_token
            WHERE cf.sample_token = ?
            ORDER BY cf.channel;
            """,
            [sample_tok],
        ).fetchall()
        radars = conn.execute(
            """
            SELECT rs.sample_data_token, rs.channel,
                   ep.tx, ep.ty, ep.tz, ep.qw, ep.qx, ep.qy, ep.qz,
                   cs.tx, cs.ty, cs.tz, cs.qw, cs.qx, cs.qy, cs.qz
            FROM radar_sweeps rs
            JOIN ego_poses ep ON rs.ego_pose_token = ep.ego_pose_token
            JOIN calibrated_sensors cs ON rs.calibrated_sensor_token = cs.calibrated_sensor_token
            WHERE rs.sample_token = ? AND rs.num_points > 0
            ORDER BY rs.channel;
            """,
            [sample_tok],
        ).fetchall()
        assert len(cams) == 6
        assert len(radars) == 5

        for cam in cams:
            intr = CameraIntrinsics(json.loads(cam[17]), cam[1], cam[2])
            ego_cam = RigidTransform(np.array(cam[3:6]), np.array(cam[6:10]))
            cam_cal = RigidTransform(np.array(cam[10:13]), np.array(cam[13:17]))

            for rad in radars:
                pts_rows = conn.execute(
                    """
                    SELECT x, y, z, vx_comp, vy_comp
                    FROM radar_points WHERE sample_data_token = ? ORDER BY point_idx;
                    """,
                    [rad[0]],
                ).fetchall()
                pts = np.array([[r[0], r[1], r[2]] for r in pts_rows], dtype=np.float64)
                vel = np.array([[r[3], r[4]] for r in pts_rows], dtype=np.float64)
                ego_rad = RigidTransform(np.array(rad[2:5]), np.array(rad[5:9]))
                rad_cal = RigidTransform(np.array(rad[9:12]), np.array(rad[12:16]))

                out = backend.project_radar_to_camera(
                    pts, vel, rad_cal, ego_rad, ego_cam, cam_cal, intr
                )

                # Independent SciPy Rotation reference chain
                p = _wxyz_to_scipy_rot(rad_cal.rotation_quat).apply(pts) + rad_cal.translation
                p = _wxyz_to_scipy_rot(ego_rad.rotation_quat).apply(p) + ego_rad.translation
                p = _wxyz_to_scipy_rot(ego_cam.rotation_quat).inv().apply(p - ego_cam.translation)
                p = _wxyz_to_scipy_rot(cam_cal.rotation_quat).inv().apply(p - cam_cal.translation)
                ref_depth = p[:, 2]
                uv = (intr.k_matrix @ p.T).T
                mask = ref_depth > 1.0
                np.testing.assert_allclose(out.depth, ref_depth, atol=1e-9)
                if np.any(mask):
                    np.testing.assert_allclose(
                        out.u[mask], uv[mask, 0] / ref_depth[mask], atol=1e-6
                    )
                    np.testing.assert_allclose(
                        out.v[mask], uv[mask, 1] / ref_depth[mask], atol=1e-6
                    )
                ref_frustum = (
                    (ref_depth > 1.0)
                    & (uv[:, 0] / np.where(mask, ref_depth, 1.0) > 1.0)
                    & (uv[:, 0] / np.where(mask, ref_depth, 1.0) < cam[1] - 1.0)
                    & (uv[:, 1] / np.where(mask, ref_depth, 1.0) > 1.0)
                    & (uv[:, 1] / np.where(mask, ref_depth, 1.0) < cam[2] - 1.0)
                )
                assert np.array_equal(out.in_frustum, ref_frustum)
    finally:
        conn.close()


def test_geometry_backend_fallback_and_runtime_isolation() -> None:
    """Verify backend selection/fallback and zero eval leakage in runtime geometry code."""
    backend = get_geometry_backend(prefer_cpp=True)
    if is_cpp_extension_available():
        assert isinstance(backend, CppGeometryBackend)
        assert backend.backend_name == "cpp"
        numpy_backend = get_geometry_backend(prefer_cpp=False)
        assert isinstance(numpy_backend, NumPyGeometryBackend)
        assert numpy_backend.backend_name == "numpy"
    else:
        assert isinstance(backend, NumPyGeometryBackend)
        assert backend.backend_name == "numpy"

    pkg_root = PROJECT_ROOT / "src" / "sotif_mine"
    for sub in ("geometry", "perception"):
        for py_file in Path(pkg_root / sub).rglob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            assert "eval_db_path" not in src
            assert "sotif_eval.duckdb" not in src
            assert "sotif_mine.eval" not in src
