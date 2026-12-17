"""Unit and integration tests for Milestone 2 taxonomy, detector, and eval oracle."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
from scipy.spatial.transform import Rotation

from sotif_mine.config import EVAL_DB_PATH, RUNTIME_DB_PATH
from sotif_mine.eval.oracle import build_eval_oracle
from sotif_mine.geometry.conflicts import build_runtime_conflicts
from sotif_mine.ingest.schema import init_eval_schema, init_runtime_schema
from sotif_mine.taxonomy import CANONICAL_CLASSES, map_coco_label


def test_map_coco_label_strict_6_classes() -> None:
    """Verify strict 6-class COCO alignment and rejection of unmapped COCO labels."""
    assert map_coco_label("person") == "pedestrian"
    assert map_coco_label("Person") == "pedestrian"
    assert map_coco_label("bicycle") == "bicycle"
    assert map_coco_label("motorcycle") == "motorcycle"
    assert map_coco_label("car") == "car"
    assert map_coco_label("bus") == "bus"
    assert map_coco_label("truck") == "truck"

    for unmapped in ("traffic light", "stop sign", "bench", "dog", "chair", "train"):
        assert map_coco_label(unmapped) is None


def test_synthetic_oracle_covers_all_labels_and_exclusion_masks(tmp_path: Path) -> None:
    """Verify all oracle branches including barrier/cone exclusion and occlusion guards."""
    rt_path = tmp_path / "rt.duckdb"
    ev_path = tmp_path / "ev.duckdb"

    # Camera looks along +X_ego: cam_x = -y_ego, cam_y = -z_ego, cam_z = +x_ego
    r_c2e = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    q_c2e_xyzw = Rotation.from_matrix(r_c2e).as_quat()
    q_c2e = [
        float(q_c2e_xyzw[3]),
        float(q_c2e_xyzw[0]),
        float(q_c2e_xyzw[1]),
        float(q_c2e_xyzw[2]),
    ]
    intr = [[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]

    rt_conn = duckdb.connect(str(rt_path))
    ev_conn = duckdb.connect(str(ev_path))
    try:
        init_runtime_schema(rt_conn)
        init_eval_schema(ev_conn)

        rt_conn.execute(
            """
            INSERT INTO scenes_runtime VALUES
            ('sc1', 'syn', 'scene-syn', 'lg1', 'boston', '2026-01-01', 1, 's1', 's1');
            INSERT INTO samples VALUES
            ('s1', 'sc1', 'syn', 1000000, NULL, NULL);
            INSERT INTO ego_poses VALUES
            ('ep1', 's1', 'sc1', 'syn', 'CAM_FRONT', 1000000, 0,0,0, 1,0,0,0, 0,0,0,0);
            """
        )
        rt_conn.execute(
            """
            INSERT INTO calibrated_sensors VALUES
            ('cs_cam', 'syn', 'sen_cam', 'CAM_FRONT', 'camera',
             0, 0, 0, ?, ?, ?, ?, 1000, 1000, 800, 450, ?),
            ('cs_rad', 'syn', 'sen_rad', 'RADAR_FRONT', 'radar',
             0, 0, 0, 1, 0, 0, 0, NULL, NULL, NULL, NULL, NULL);
            """,
            [q_c2e[0], q_c2e[1], q_c2e[2], q_c2e[3], json.dumps(intr)],
        )
        rt_conn.execute(
            """
            INSERT INTO camera_frames VALUES
            ('cam1', 's1', 'sc1', 'syn', 'CAM_FRONT', 'ep1', 'cs_cam',
             1000000, 'f.jpg', 1600, 900, 100, 0, 0, 50);
            INSERT INTO radar_sweeps VALUES
            ('rad1', 's1', 'sc1', 'syn', 'RADAR_FRONT', 'ep1', 'cs_rad',
             1000000, 'r.pcd', 6, false);
            """
        )

        # 6 radar points at distinct BEV locations & velocities (6 clusters):
        # p0: (20, 3)  -> u=650 -> visible undetected car GT -> CAMERA_MISS_RADAR_CATCH
        # p1: (20, 6)  -> u=500 -> barrier exclusion GT -> EXCLUDED_UNMAPPED_OBJECT
        # p2: (20, -6) -> u=1100 -> occluded car GT (vis=1) -> AMBIGUOUS_HEAVY_OCCLUSION
        # p3: (30, 8)  -> u=533 -> no GT within 50m -> RADAR_GHOST_CLUTTER
        # p4: (60, -8) -> u=933 -> no GT, range > 50m -> AMBIGUOUS_HEAVY_OCCLUSION
        # p5: (25, 0)  -> u=800 -> matches d0 -> CROSS_MODAL_MATCH -> CONSISTENT_AGREEMENT
        pts = [
            (20.0, 3.0, 0.0, 10.0, 1.0, 0.0),
            (20.0, 6.0, 0.0, 5.0, 0.0, 0.0),
            (20.0, -6.0, 0.0, 8.0, 4.0, 0.0),
            (30.0, 8.0, 0.0, -4.0, -2.0, 0.0),
            (60.0, -8.0, 0.0, 3.0, 0.0, 0.0),
            (25.0, 0.0, 0.0, 12.0, 6.0, 0.0),
        ]
        for idx, (x, y, z, rcs, vx, vy) in enumerate(pts):
            rt_conn.execute(
                """
                INSERT INTO radar_points VALUES
                ('rad1', ?, 's1', 'sc1', 'syn', 'RADAR_FRONT',
                 ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 1, 3, 1, 1, 0, 0, 1, 1, NULL);
                """,
                [idx, x, y, z, idx, rcs, vx, vy, vx, vy],
            )

        # d0: matches p5 at (x=25, y=0) -> u=800, v=450
        # d1: visible pedestrian GT at (x=22, y=-10) with NO radar -> RADAR_MISS_CAMERA_CATCH
        dets = [
            ("cam1:d000", "car", 0.92, 760.0, 410.0, 840.0, 490.0),
            ("cam1:d001", "pedestrian", 0.88, 1230.0, 405.0, 1280.0, 495.0),
        ]
        for det_id, cls_name, sc, x1, y1, x2, y2 in dets:
            w, h = x2 - x1, y2 - y1
            rt_conn.execute(
                """
                INSERT INTO detector_boxes_2d VALUES
                (?, 'cam1', 's1', 'sc1', 'syn', 'CAM_FRONT', 'mock',
                 2, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [det_id, cls_name, cls_name, sc, x1, y1, x2, y2, w, h, w * h],
            )

        gts = [
            ("gt_miss", "vehicle.car", "car", False, 4, 15, 1, 20.0, 3.0, 0.0, 1.8, 4.2, 1.5),
            (
                "gt_bar", "movable_object.barrier", None, True, 4, 10, 1,
                20.0, 6.0, 0.0, 1.0, 2.0, 1.0,
            ),
            ("gt_occ", "vehicle.car", "car", False, 1, 5, 1, 20.0, -6.0, 0.0, 1.8, 4.2, 1.5),
            ("gt_agree", "vehicle.car", "car", False, 4, 20, 1, 25.0, 0.0, 0.0, 1.8, 4.2, 1.5),
            (
                "gt_rad_miss", "human.pedestrian.adult", "pedestrian", False, 4, 12, 0,
                22.0, -10.0, 0.0, 0.7, 0.7, 1.7,
            ),
        ]
        for ann_tok, cat, can_cls, is_excl, vis, nl, nr, tx, ty, tz, sw, sl, sh in gts:
            ev_conn.execute(
                """
                INSERT INTO gt_boxes_3d VALUES
                (?, 's1', 'sc1', 'syn', 'inst1', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1,0,0,0, '[]');
                """,
                [ann_tok, cat, can_cls, is_excl, vis, nl, nr, tx, ty, tz, sw, sl, sh],
            )
    finally:
        rt_conn.close()
        ev_conn.close()

    rt_summary = build_runtime_conflicts(rt_path, version="syn", max_range_m=80.0)
    assert rt_summary.radar_clusters == 6
    assert rt_summary.cross_modal_match == 1
    assert rt_summary.unmatched_radar_in_frustum == 5
    assert rt_summary.unmatched_camera_detection == 1

    ev_summary = build_eval_oracle(rt_path, ev_path, version="syn")
    assert ev_summary.eval_conflict_oracle == 7
    assert ev_summary.label_counts == {
        "AMBIGUOUS_HEAVY_OCCLUSION": 2,
        "CAMERA_MISS_RADAR_CATCH": 1,
        "CONSISTENT_AGREEMENT": 1,
        "EXCLUDED_UNMAPPED_OBJECT": 1,
        "RADAR_GHOST_CLUTTER": 1,
        "RADAR_MISS_CAMERA_CATCH": 1,
    }

    ev_check = duckdb.connect(str(ev_path), read_only=True)
    try:
        rows = ev_check.execute(
            """
            SELECT oracle_label, matched_annotation_token, is_exclusion_mask
            FROM eval_conflict_oracle;
            """
        ).fetchall()
        by_ann = {r[1]: r[0] for r in rows if r[1] is not None}
        assert by_ann["gt_miss"] == "CAMERA_MISS_RADAR_CATCH"
        assert by_ann["gt_bar"] == "EXCLUDED_UNMAPPED_OBJECT"
        assert by_ann["gt_occ"] == "AMBIGUOUS_HEAVY_OCCLUSION"
        assert by_ann["gt_agree"] == "CONSISTENT_AGREEMENT"
        assert by_ann["gt_rad_miss"] == "RADAR_MISS_CAMERA_CATCH"
    finally:
        ev_check.close()


def test_real_v1_0_mini_detections_conflicts_and_oracle_invariants() -> None:
    """Verify real v1.0-mini detector boxes, projected conflicts, and oracle invariants."""
    assert RUNTIME_DB_PATH.is_file()
    assert EVAL_DB_PATH.is_file()

    rt_conn = duckdb.connect(str(RUNTIME_DB_PATH), read_only=True)
    try:
        det_total, bad_boxes, bad_classes = rt_conn.execute(
            f"""
            SELECT
                COUNT(*),
                SUM(CASE WHEN x1 >= x2 OR y1 >= y2 THEN 1 ELSE 0 END),
                SUM(
                    CASE
                        WHEN class_name IS NOT NULL AND class_name NOT IN {CANONICAL_CLASSES!r}
                        THEN 1 ELSE 0
                    END
                )
            FROM detector_boxes_2d
            WHERE dataset_version = 'v1.0-mini';
            """
        ).fetchone()
        assert det_total > 1000
        assert bad_boxes == 0
        assert bad_classes == 0

        cl_total = rt_conn.execute(
            "SELECT COUNT(*) FROM radar_clusters WHERE dataset_version='v1.0-mini';"
        ).fetchone()[0]
        assert cl_total > 1000

        cf_counts = dict(
            rt_conn.execute(
                """
                SELECT conflict_type, COUNT(*)
                FROM projected_conflicts
                WHERE dataset_version='v1.0-mini'
                GROUP BY conflict_type;
                """
            ).fetchall()
        )
        assert set(cf_counts.keys()) == {
            "CROSS_MODAL_MATCH",
            "UNMATCHED_RADAR_IN_FRUSTUM",
            "UNMATCHED_CAMERA_DETECTION",
        }
        assert all(v > 0 for v in cf_counts.values())
    finally:
        rt_conn.close()

    ev_conn = duckdb.connect(str(EVAL_DB_PATH), read_only=True)
    try:
        proj_total = ev_conn.execute(
            "SELECT COUNT(*) FROM gt_boxes_2d_proj WHERE dataset_version='v1.0-mini';"
        ).fetchone()[0]
        assert proj_total > 1000

        oracle_counts = dict(
            ev_conn.execute(
                """
                SELECT oracle_label, COUNT(*)
                FROM eval_conflict_oracle
                WHERE dataset_version='v1.0-mini'
                GROUP BY oracle_label;
                """
            ).fetchall()
        )
        for required_lbl in (
            "CAMERA_MISS_RADAR_CATCH",
            "RADAR_GHOST_CLUTTER",
            "RADAR_MISS_CAMERA_CATCH",
            "CONSISTENT_AGREEMENT",
            "AMBIGUOUS_HEAVY_OCCLUSION",
            "EXCLUDED_UNMAPPED_OBJECT",
        ):
            assert oracle_counts.get(required_lbl, 0) > 0, f"Missing oracle label {required_lbl}"

        # Hard invariant checks: no exclusion-mask GT in CAMERA_MISS or RADAR_GHOST_CLUTTER
        viol_excl = ev_conn.execute(
            """
            SELECT COUNT(*)
            FROM eval_conflict_oracle
            WHERE dataset_version='v1.0-mini'
              AND is_exclusion_mask = true
              AND oracle_label IN ('CAMERA_MISS_RADAR_CATCH', 'RADAR_GHOST_CLUTTER');
            """
        ).fetchone()[0]
        assert viol_excl == 0

        # No occluded/sparse GT in CAMERA_MISS_RADAR_CATCH
        viol_occ = ev_conn.execute(
            """
            SELECT COUNT(*)
            FROM eval_conflict_oracle
            WHERE dataset_version='v1.0-mini'
              AND oracle_label = 'CAMERA_MISS_RADAR_CATCH'
              AND (gt_visibility_level < 2 OR gt_num_lidar_pts < 1);
            """
        ).fetchone()[0]
        assert viol_occ == 0
    finally:
        ev_conn.close()
