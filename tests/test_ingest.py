"""Unit and integration tests for Milestone 1 streaming extraction & dual-DB ingestion."""

from __future__ import annotations

import io
import math
import struct
import tarfile
from pathlib import Path

import duckdb
import httpx
import numpy as np
import pytest
from PIL import Image

from sotif_mine.config import DATA_EXTRACTED_DIR, EVAL_DB_PATH, RUNTIME_DB_PATH
from sotif_mine.ingest.downloader import DownloadAuthRequiredError, download_archive
from sotif_mine.ingest.extractor import extract_selective, should_extract_member
from sotif_mine.ingest.kinematics import compute_channel_kinematics, quaternion_to_yaw
from sotif_mine.ingest.pixel_stats import compute_camera_pixel_stats
from sotif_mine.ingest.radar_adapter import (
    RADAR_18_FIELDS,
    NuScenesRadarAdapter,
)
from sotif_mine.taxonomy import CANONICAL_CLASSES, map_nuscenes_category

_ALL_23_CATEGORIES = (
    "human.pedestrian.adult",
    "human.pedestrian.child",
    "human.pedestrian.wheelchair",
    "human.pedestrian.stroller",
    "human.pedestrian.personal_mobility",
    "human.pedestrian.police_officer",
    "human.pedestrian.construction_worker",
    "animal",
    "vehicle.car",
    "vehicle.motorcycle",
    "vehicle.bicycle",
    "vehicle.bus.bendy",
    "vehicle.bus.rigid",
    "vehicle.truck",
    "vehicle.construction",
    "vehicle.emergency.ambulance",
    "vehicle.emergency.police",
    "vehicle.trailer",
    "movable_object.barrier",
    "movable_object.trafficcone",
    "movable_object.pushable_pullable",
    "movable_object.debris",
    "static_object.bicycle_rack",
)


def test_should_extract_member_filters_strictly() -> None:
    """Verify selective extractor accepts only metadata JSONs and camera/radar keyframes."""
    assert should_extract_member("./v1.0-mini/scene.json", "v1.0-mini")
    assert should_extract_member("v1.0-mini/sample_data.json", "v1.0-mini")
    assert should_extract_member("samples/CAM_FRONT/frame.jpg", "v1.0-mini")
    assert should_extract_member("samples/RADAR_FRONT/sweep.pcd", "v1.0-mini")

    assert not should_extract_member("sweeps/CAM_FRONT/frame.jpg", "v1.0-mini")
    assert not should_extract_member("sweeps/RADAR_FRONT/sweep.pcd", "v1.0-mini")
    assert not should_extract_member("samples/LIDAR_TOP/scan.pcd.bin", "v1.0-mini")
    assert not should_extract_member("maps/abc.png", "v1.0-mini")
    assert not should_extract_member("../escape/scene.json", "v1.0-mini")
    assert not should_extract_member("/abs/v1.0-mini/scene.json", "v1.0-mini")


def test_extract_selective_synthetic_archive(tmp_path: Path) -> None:
    """Verify streaming tar extraction ignores sweeps, LiDAR, and maps."""
    tgz_path = tmp_path / "mini.tgz"
    members = {
        "v1.0-mini/scene.json": b"[]",
        "samples/CAM_FRONT/a.jpg": b"cam",
        "samples/RADAR_FRONT/a.pcd": b"rad",
        "sweeps/CAM_FRONT/skip.jpg": b"skip1",
        "samples/LIDAR_TOP/skip.pcd.bin": b"skip2",
        "maps/skip.png": b"skip3",
    }
    with tarfile.open(tgz_path, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    out_dir = tmp_path / "extracted"
    summary = extract_selective(tgz_path, out_dir, "v1.0-mini")
    assert summary.meta_files == 1
    assert summary.camera_files == 1
    assert summary.radar_files == 1
    assert summary.skipped_files == 3
    assert (out_dir / "v1.0-mini" / "scene.json").is_file()
    assert (out_dir / "samples" / "CAM_FRONT" / "a.jpg").is_file()
    assert (out_dir / "samples" / "RADAR_FRONT" / "a.pcd").is_file()
    assert not (out_dir / "sweeps").exists()
    assert not (out_dir / "samples" / "LIDAR_TOP").exists()
    assert not (out_dir / "maps").exists()


def test_downloader_aborts_immediately_on_403(tmp_path: Path) -> None:
    """Verify HTTP 403 raises DownloadAuthRequiredError on the first attempt with zero retries."""
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(403, text="Forbidden")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        with pytest.raises(DownloadAuthRequiredError):
            download_archive(
                "https://example.com/v1.0-mini.tgz",
                tmp_path / "v1.0-mini.tgz",
                client=client,
            )
    assert calls == 1


def test_nuscenes_radar_adapter_preserves_all_18_fields_and_invalid_points(tmp_path: Path) -> None:
    """Verify binary PCD parsing preserves all 18 fields without filtering invalid_state != 0."""
    pcd_path = tmp_path / "synthetic.pcd"
    sizes = [4, 4, 4, 1, 2, 4, 4, 4, 4, 4, 1, 1, 1, 1, 1, 1, 1, 1]
    types = [
        "F", "F", "F", "I", "I", "F", "F", "F", "F",
        "F", "I", "I", "I", "I", "I", "I", "I", "I",
    ]
    header = "\n".join(
        [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS " + " ".join(RADAR_18_FIELDS),
            "SIZE " + " ".join(str(s) for s in sizes),
            "TYPE " + " ".join(types),
            "COUNT " + " ".join(["1"] * 18),
            "WIDTH 2",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            "POINTS 2",
            "DATA binary",
        ]
    ) + "\n"

    # Point 0: valid moving car; Point 1: invalid_state=7, ambig_state=1 (must be preserved!)
    fmt = "<fffbhfffffbbbbbbbb"
    p0 = struct.pack(
        fmt, 12.5, -1.5, 0.2, 1, 42, 14.0, -2.0, 0.5, -1.8, 0.4, 1, 3, 2, 2, 0, 0, 1, 1
    )
    p1 = struct.pack(
        fmt, 25.0, 3.0, 0.1, 3, 99, -3.5, 0.0, 0.0, 0.0, 0.0, 0, 1, 4, 5, 7, 2, 3, 4
    )
    pcd_path.write_bytes(header.encode("ascii") + p0 + p1)

    adapter = NuScenesRadarAdapter()
    batch = adapter.read_points(pcd_path)
    assert batch.num_points == 2
    assert batch.is_4d is False
    assert batch.elevation_deg is None
    assert set(batch.fields.keys()) == set(RADAR_18_FIELDS)
    assert batch.fields["x"].tolist() == pytest.approx([12.5, 25.0])
    assert batch.fields["rcs"].tolist() == pytest.approx([14.0, -3.5])
    assert batch.fields["invalid_state"].tolist() == [0, 7]
    assert batch.fields["ambig_state"].tolist() == [3, 1]
    assert batch.fields["id"].tolist() == [42, 99]

    # nuScenes NaN empty-pointcloud sentinel (POINTS 1 with NaN in first point -> 0 points)
    nan_header = header.replace("WIDTH 2", "WIDTH 1").replace("POINTS 2", "POINTS 1")
    nan_pt = struct.pack(
        fmt,
        float("nan"), float("nan"), float("nan"), 0, 0, float("nan"),
        0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0,
    )
    nan_pcd = tmp_path / "empty_nan.pcd"
    nan_pcd.write_bytes(nan_header.encode("ascii") + nan_pt)
    empty_batch = adapter.read_points(nan_pcd)
    assert empty_batch.num_points == 0
    assert empty_batch.elevation_deg is None
    assert all(len(v) == 0 for v in empty_batch.fields.values())


def test_ego_kinematics_straight_and_wraparound() -> None:
    """Verify speed, yaw unwrapping across +-pi, yaw rate, and acceleration."""
    # Straight 10 m/s along +x over 3 frames separated by 0.5s
    straight = [
        {
            "ego_pose_token": "p0",
            "timestamp": 0,
            "tx": 0.0,
            "ty": 0.0,
            "qw": 1.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
        },
        {
            "ego_pose_token": "p1",
            "timestamp": 500_000,
            "tx": 5.0,
            "ty": 0.0,
            "qw": 1.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
        },
        {
            "ego_pose_token": "p2",
            "timestamp": 1_000_000,
            "tx": 10.0,
            "ty": 0.0,
            "qw": 1.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
        },
    ]
    res = compute_channel_kinematics(straight)
    assert res["p1"][0] == pytest.approx(10.0, abs=1e-6)
    assert res["p1"][1] == pytest.approx(0.0, abs=1e-6)
    assert res["p1"][2] == pytest.approx(0.0, abs=1e-6)
    assert res["p1"][3] == pytest.approx(0.0, abs=1e-6)

    # Yaw crossing +pi -> -pi (small positive rotation +0.2 rad over 1s)
    yaw0 = math.pi - 0.1
    yaw1 = -math.pi + 0.1
    wrap = [
        {
            "ego_pose_token": "w0",
            "timestamp": 0,
            "tx": 0.0,
            "ty": 0.0,
            "qw": math.cos(yaw0 / 2.0),
            "qx": 0.0,
            "qy": 0.0,
            "qz": math.sin(yaw0 / 2.0),
        },
        {
            "ego_pose_token": "w1",
            "timestamp": 1_000_000,
            "tx": 0.0,
            "ty": 0.0,
            "qw": math.cos(yaw1 / 2.0),
            "qx": 0.0,
            "qy": 0.0,
            "qz": math.sin(yaw1 / 2.0),
        },
    ]
    wres = compute_channel_kinematics(wrap)
    yaw_q = quaternion_to_yaw(wrap[0]["qw"], 0.0, 0.0, wrap[0]["qz"])
    assert yaw_q == pytest.approx(yaw0, abs=1e-6)
    assert wres["w0"][2] == pytest.approx(0.2, abs=1e-6)
    assert wres["w1"][2] == pytest.approx(0.2, abs=1e-6)

    # Single frame edge case
    single = compute_channel_kinematics([straight[0]])
    assert single["p0"] == pytest.approx((0.0, 0.0, 0.0, 0.0))


def test_camera_pixel_stats_dark_glare_and_sharp(tmp_path: Path) -> None:
    """Verify luma, glare ratio, dark pixel ratio, and Laplacian variance."""
    dark_img = tmp_path / "dark.png"
    Image.fromarray(np.full((32, 32), 10, dtype=np.uint8), mode="L").save(dark_img)
    dark_stats = compute_camera_pixel_stats(dark_img)
    assert dark_stats.mean_luma == pytest.approx(10.0)
    assert dark_stats.dark_pixel_ratio == pytest.approx(1.0)
    assert dark_stats.glare_ratio == pytest.approx(0.0)
    assert dark_stats.blur_laplacian == pytest.approx(0.0)

    glare_arr = np.full((32, 32), 128, dtype=np.uint8)
    glare_arr[:16, :] = 250
    glare_img = tmp_path / "glare.png"
    Image.fromarray(glare_arr, mode="L").save(glare_img)
    glare_stats = compute_camera_pixel_stats(glare_img)
    assert glare_stats.glare_ratio == pytest.approx(0.5)
    assert glare_stats.blur_laplacian > 0.0


def test_canonical_taxonomy_covers_all_23_nuscenes_categories() -> None:
    """Verify strict 6-class alignment and exclusion masking for unmapped categories."""
    mapped = {}
    excluded = set()
    for cat in _ALL_23_CATEGORIES:
        cls_name, is_excl = map_nuscenes_category(cat)
        if is_excl:
            assert cls_name is None
            excluded.add(cat)
        else:
            assert cls_name in CANONICAL_CLASSES
            mapped[cat] = cls_name

    assert len(mapped) == 14
    assert len(excluded) == 9
    assert "movable_object.barrier" in excluded
    assert "movable_object.trafficcone" in excluded
    assert "static_object.bicycle_rack" in excluded
    assert mapped["vehicle.emergency.police"] == "car"
    assert mapped["vehicle.emergency.ambulance"] == "truck"


def test_real_v1_0_mini_ingested_stores_and_binary_pcd_parity() -> None:
    """Verify real v1.0-mini extraction, dual-DB counts, and 18-field binary PCD accuracy."""
    mini_root = DATA_EXTRACTED_DIR / "v1.0-mini"
    assert mini_root.is_dir(), "v1.0-mini must be extracted before running M1 integration tests"
    assert RUNTIME_DB_PATH.is_file(), "sotif_runtime.duckdb must exist"
    assert EVAL_DB_PATH.is_file(), "sotif_eval.duckdb must exist"

    assert not (mini_root / "sweeps").exists()
    assert not (mini_root / "samples" / "LIDAR_TOP").exists()

    rt_conn = duckdb.connect(str(RUNTIME_DB_PATH), read_only=True)
    try:
        assert rt_conn.execute(
            "SELECT COUNT(*) FROM scenes_runtime WHERE dataset_version='v1.0-mini';"
        ).fetchone()[0] == 10
        assert rt_conn.execute(
            "SELECT COUNT(*) FROM samples WHERE dataset_version='v1.0-mini';"
        ).fetchone()[0] == 404
        assert rt_conn.execute(
            "SELECT COUNT(*) FROM camera_frames WHERE dataset_version='v1.0-mini';"
        ).fetchone()[0] == 2424
        assert rt_conn.execute(
            "SELECT COUNT(*) FROM radar_sweeps WHERE dataset_version='v1.0-mini';"
        ).fetchone()[0] == 2020
        pts_total, non_null_elev, invalid_pts = rt_conn.execute(
            """
            SELECT
                COUNT(*),
                COUNT(elevation_deg),
                SUM(CASE WHEN invalid_state != 0 THEN 1 ELSE 0 END)
            FROM radar_points
            WHERE dataset_version='v1.0-mini';
            """
        ).fetchone()
        assert pts_total > 100_000
        assert non_null_elev == 0
        assert invalid_pts > 0

        # Spot-check 5 real sweeps (one per radar channel) directly against raw file bytes.
        sample_sweeps = rt_conn.execute(
            """
            SELECT DISTINCT ON (channel) sample_data_token, filename, num_points
            FROM radar_sweeps
            WHERE dataset_version='v1.0-mini' AND num_points > 0
            ORDER BY channel, timestamp;
            """
        ).fetchall()
        assert len(sample_sweeps) == 5

        adapter = NuScenesRadarAdapter()
        for sd_token, rel_filename, expected_n in sample_sweeps:
            batch = adapter.read_points(mini_root / rel_filename)
            assert batch.num_points == expected_n
            db_rows = rt_conn.execute(
                f"""
                SELECT {", ".join(RADAR_18_FIELDS)}
                FROM radar_points
                WHERE sample_data_token = ?
                ORDER BY point_idx;
                """,
                [sd_token],
            ).fetchall()
            assert len(db_rows) == expected_n
            for idx, fname in enumerate(RADAR_18_FIELDS):
                db_col = np.array([r[idx] for r in db_rows])
                np.testing.assert_allclose(db_col, batch.fields[fname], rtol=0.0, atol=1e-6)
    finally:
        rt_conn.close()

    ev_conn = duckdb.connect(str(EVAL_DB_PATH), read_only=True)
    try:
        ev_scenes, non_empty_desc = ev_conn.execute(
            """
            SELECT COUNT(*), SUM(CASE WHEN length(trim(description)) > 0 THEN 1 ELSE 0 END)
            FROM eval_scenes
            WHERE dataset_version='v1.0-mini';
            """
        ).fetchone()
        assert ev_scenes == 10
        assert non_empty_desc == 10

        gt_total, excl_count, mapped_count = ev_conn.execute(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN is_exclusion_mask THEN 1 ELSE 0 END),
                SUM(CASE WHEN canonical_class IS NOT NULL THEN 1 ELSE 0 END)
            FROM gt_boxes_3d
            WHERE dataset_version='v1.0-mini';
            """
        ).fetchone()
        assert gt_total == 18538
        assert excl_count > 0
        assert mapped_count > 0
        assert excl_count + mapped_count == gt_total
    finally:
        ev_conn.close()
