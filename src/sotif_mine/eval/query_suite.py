"""4-regime deterministic-oracle benchmark query suite generator (M5)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


@dataclass(frozen=True)
class QuerySpec:
    """Definition of one benchmark query with deterministic eval+runtime ground-truth SQL."""

    query_id: str
    regime: str
    query_text: str
    expected_abstain: bool
    expected_abstention_reasons: list[str]
    target_oracle_labels: list[str]
    oracle_sql: str
    notes: str


def _query_catalog() -> list[QuerySpec]:
    """Return 80 deterministic SOTIF benchmark queries (20 per regime)."""
    specs: list[QuerySpec] = []

    # ------------------------------------------------------------------
    # Regime 1: visual_semantic (20 queries)
    # ------------------------------------------------------------------
    r1_defs: list[tuple[str, str, str, str]] = [
        (
            "vis_01",
            "dark night urban driving scene with headlights",
            "es.is_night = true",
            "Night frames across all camera channels.",
        ),
        (
            "vis_02",
            "rainy wet road with raindrops on camera view",
            "es.is_rain = true",
            "Rainy scenes across all camera channels.",
        ),
        (
            "vis_03",
            "nighttime rain driving on wet dark city street",
            "es.is_night = true AND es.is_rain = true",
            "Night + rain frames.",
        ),
        (
            "vis_04",
            "bright daytime dry urban intersection",
            "es.is_night = false AND es.is_rain = false AND cf.mean_luma >= 95.0",
            "Bright dry daytime frames.",
        ),
        (
            "vis_05",
            "pedestrian crossing street at night",
            "es.is_night = true AND EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'pedestrian' AND g.visibility_level >= 2 "
            "AND g.area_px >= 400.0 AND g.range_m <= 50.0)",
            "Night frames containing visible nearby pedestrian GT.",
        ),
        (
            "vis_06",
            "pedestrian walking in rain on wet sidewalk or street",
            "es.is_rain = true AND EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'pedestrian' AND g.visibility_level >= 2 "
            "AND g.area_px >= 400.0 AND g.range_m <= 50.0)",
            "Rain frames containing visible nearby pedestrian GT.",
        ),
        (
            "vis_07",
            "multiple pedestrians in dense urban crosswalk or sidewalk",
            "(SELECT COUNT(*) FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'pedestrian' AND g.visibility_level >= 2 "
            "AND g.area_px >= 300.0) >= 3",
            "Frames with >= 3 visible pedestrian GT boxes.",
        ),
        (
            "vis_08",
            "bicycle rider on city road",
            "EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'bicycle' AND g.visibility_level >= 2 "
            "AND g.area_px >= 300.0 AND g.range_m <= 50.0)",
            "Frames with visible bicycle GT.",
        ),
        (
            "vis_09",
            "motorcycle rider in traffic lane",
            "EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'motorcycle' AND g.visibility_level >= 2 "
            "AND g.area_px >= 300.0 AND g.range_m <= 50.0)",
            "Frames with visible motorcycle GT.",
        ),
        (
            "vis_10",
            "large city transit bus ahead in traffic",
            "EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'bus' AND g.visibility_level >= 2 "
            "AND g.area_px >= 1200.0 AND g.range_m <= 60.0)",
            "Frames with visible bus GT.",
        ),
        (
            "vis_11",
            "heavy truck or construction vehicle in traffic",
            "EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'truck' AND g.visibility_level >= 2 "
            "AND g.area_px >= 1200.0 AND g.range_m <= 60.0)",
            "Frames with visible truck GT.",
        ),
        (
            "vis_12",
            "truck driving at night with headlights and tail lights",
            "es.is_night = true AND EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'truck' AND g.visibility_level >= 2 "
            "AND g.area_px >= 800.0)",
            "Night frames with visible truck GT.",
        ),
        (
            "vis_13",
            "traffic cones and road construction barriers along lane",
            "EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.category_name IN ('movable_object.barrier', 'movable_object.trafficcone') "
            "AND g.visibility_level >= 2 AND g.area_px >= 300.0 AND g.range_m <= 45.0)",
            "Frames with visible traffic cones or barriers.",
        ),
        (
            "vis_14",
            "glare or bright reflection on wet road surface",
            "cf.glare_ratio >= 0.04 AND es.is_rain = true",
            "Rain frames with elevated pixel glare ratio.",
        ),
        (
            "vis_15",
            "very dark poorly lit roadway with low camera brightness",
            "es.is_night = true AND cf.mean_luma <= 40.0",
            "Low-luma night frames.",
        ),
        (
            "vis_16",
            "dense multi-vehicle car traffic congestion ahead",
            "cf.channel = 'CAM_FRONT' AND (SELECT COUNT(*) FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'car' AND g.visibility_level >= 2 "
            "AND g.area_px >= 400.0) >= 4",
            "Front camera frames with >= 4 visible cars.",
        ),
        (
            "vis_17",
            "rear camera view of following cars behind ego vehicle",
            "cf.channel = 'CAM_BACK' AND EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'car' AND g.visibility_level >= 2 "
            "AND g.area_px >= 1000.0 AND g.range_m <= 40.0)",
            "CAM_BACK frames with close visible car GT.",
        ),
        (
            "vis_18",
            "side camera view of vehicle overtaking or adjacent lane car",
            "cf.channel IN ("
            "'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT') "
            "AND EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'car' AND g.visibility_level >= 2 "
            "AND g.area_px >= 1200.0 AND g.range_m <= 30.0)",
            "Side camera frames with nearby vehicle.",
        ),
        (
            "vis_19",
            "pedestrian near ego vehicle in front camera at close range",
            "cf.channel = 'CAM_FRONT' AND EXISTS (SELECT 1 FROM gt_boxes_2d_proj g "
            "WHERE g.sample_data_token = cf.sample_data_token "
            "AND g.canonical_class = 'pedestrian' AND g.visibility_level >= 2 "
            "AND g.range_m <= 20.0 AND g.area_px >= 600.0)",
            "Front camera close-range visible pedestrian.",
        ),
        (
            "vis_20",
            "rainy night traffic with bright streetlights and reflections",
            "es.is_night = true AND es.is_rain = true AND cf.glare_ratio >= 0.01",
            "Night + rain frames with specular/streetlight glare.",
        ),
    ]
    for qid, text, cond, notes in r1_defs:
        sql = (
            "SELECT DISTINCT cf.sample_data_token "
            "FROM rt.camera_frames cf "
            "JOIN eval_scenes es ON es.scene_token = cf.scene_token "
            "AND es.dataset_version = cf.dataset_version "
            f"WHERE cf.dataset_version = '{{version}}' AND es.split = '{{split}}' AND ({cond}) "
            "ORDER BY cf.sample_data_token;"
        )
        specs.append(
            QuerySpec(
                query_id=qid,
                regime="visual_semantic",
                query_text=text,
                expected_abstain=False,
                expected_abstention_reasons=[],
                target_oracle_labels=[],
                oracle_sql=sql,
                notes=notes,
            )
        )

    # ------------------------------------------------------------------
    # Regime 2: kinematic_radar (20 queries)
    # ------------------------------------------------------------------
    r2_defs: list[tuple[str, str, str, str]] = [
        (
            "kin_01",
            "ego vehicle hard braking event with strong negative longitudinal acceleration",
            "ep.accel_mps2 <= -2.0",
            "Ego longitudinal deceleration <= -2.0 m/s^2.",
        ),
        (
            "kin_02",
            "ego vehicle sharp turn with high yaw rate",
            "ABS(ep.yaw_rate_rad_s) >= 0.25",
            "Ego yaw rate magnitude >= 0.25 rad/s.",
        ),
        (
            "kin_03",
            "ego vehicle high speed driving above 10 m/s",
            "ep.speed_mps >= 10.0",
            "Ego speed >= 10.0 m/s.",
        ),
        (
            "kin_04",
            "ego vehicle nearly stationary or stopped at intersection",
            "ep.speed_mps <= 0.5",
            "Ego speed <= 0.5 m/s.",
        ),
        (
            "kin_05",
            "fast moving radar cluster above 8 m/s inside camera frustum",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.speed_comp_mps >= 8.0 AND rc.valid_point_count >= 1)",
            "Valid radar cluster with compensated speed >= 8 m/s.",
        ),
        (
            "kin_06",
            "close range radar cluster within 12 meters of ego vehicle",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.range_m <= 12.0 AND rc.valid_point_count >= 1)",
            "Valid radar cluster at range <= 12 m.",
        ),
        (
            "kin_07",
            "strong high RCS radar target above 15 dBsm",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.max_rcs >= 15.0 AND rc.valid_point_count >= 1)",
            "Valid radar cluster with max_rcs >= 15 dBsm.",
        ),
        (
            "kin_08",
            "low RCS radar target cluster below 0 dBsm within 35 meters",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.max_rcs <= 0.0 AND rc.range_m <= 35.0 AND rc.valid_point_count >= 1)",
            "Valid low-RCS radar cluster <= 0 dBsm within 35 m.",
        ),
        (
            "kin_09",
            "radar cluster with invalid state flags or multipath indicator",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.invalid_point_count >= 1 AND rc.dominant_invalid_state != 0)",
            "Radar cluster dominated by non-zero invalid_state.",
        ),
        (
            "kin_10",
            "radar cluster with unresolved Doppler ambiguity state",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.dominant_ambig_state != 3)",
            "Radar cluster with non-unambiguous Doppler state (ambig_state != 3).",
        ),
        (
            "kin_11",
            "dense multi-point radar cluster with at least 4 returns",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.cluster_point_count >= 4 AND rc.valid_point_count >= 2)",
            "Dense radar cluster with >= 4 points.",
        ),
        (
            "kin_12",
            "approaching radar target with negative radial velocity toward ego",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.radial_vel_mps <= -3.0 AND rc.valid_point_count >= 1 AND rc.range_m <= 50.0)",
            "Approaching radar cluster (radial_vel <= -3 m/s).",
        ),
        (
            "kin_13",
            "receding radar target moving away from ego vehicle",
            "EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.radial_vel_mps >= 3.0 AND rc.valid_point_count >= 1 AND rc.range_m <= 50.0)",
            "Receding radar cluster (radial_vel >= +3 m/s).",
        ),
        (
            "kin_14",
            "moving radar target detected while ego vehicle is braking",
            "ep.accel_mps2 <= -2.0 AND EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.speed_comp_mps >= 2.0 AND rc.valid_point_count >= 1)",
            "Ego braking + moving valid radar cluster.",
        ),
        (
            "kin_15",
            "moving radar target during ego vehicle turn maneuver",
            "ABS(ep.yaw_rate_rad_s) >= 0.20 AND EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.speed_comp_mps >= 2.0 AND rc.valid_point_count >= 1)",
            "Ego turning + moving valid radar cluster.",
        ),
        (
            "kin_16",
            "front radar detection at medium range 20 to 40 meters",
            "cf.channel = 'CAM_FRONT' AND EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.radar_channel = 'RADAR_FRONT' "
            "AND rc.range_m BETWEEN 20.0 AND 40.0 AND rc.valid_point_count >= 1)",
            "RADAR_FRONT valid cluster between 20m and 40m.",
        ),
        (
            "kin_17",
            "rear camera frame with rear radar clusters behind ego",
            "cf.channel = 'CAM_BACK' AND EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.radar_channel IN ('RADAR_BACK_LEFT', 'RADAR_BACK_RIGHT') "
            "AND rc.valid_point_count >= 1 AND rc.range_m <= 40.0)",
            "Rear radar clusters projected into CAM_BACK.",
        ),
        (
            "kin_18",
            "high acceleration ego launch above 2 m/s^2",
            "ep.accel_mps2 >= 2.0",
            "Ego longitudinal acceleration >= 2.0 m/s^2.",
        ),
        (
            "kin_19",
            "moving radar return at night in dark conditions",
            "es.is_night = true AND EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.speed_comp_mps >= 3.0 AND rc.valid_point_count >= 1 AND rc.range_m <= 45.0)",
            "Night frame with valid moving radar cluster.",
        ),
        (
            "kin_20",
            "moving radar return in rainy weather",
            "es.is_rain = true AND EXISTS (SELECT 1 FROM rt.radar_clusters rc "
            "WHERE rc.sample_data_token = cf.sample_data_token "
            "AND rc.speed_comp_mps >= 3.0 AND rc.valid_point_count >= 1 AND rc.range_m <= 45.0)",
            "Rain frame with valid moving radar cluster.",
        ),
    ]
    for qid, text, cond, notes in r2_defs:
        sql = (
            "SELECT DISTINCT cf.sample_data_token "
            "FROM rt.camera_frames cf "
            "JOIN rt.ego_poses ep ON ep.ego_pose_token = cf.ego_pose_token "
            "JOIN eval_scenes es ON es.scene_token = cf.scene_token "
            "AND es.dataset_version = cf.dataset_version "
            f"WHERE cf.dataset_version = '{{version}}' AND es.split = '{{split}}' AND ({cond}) "
            "ORDER BY cf.sample_data_token;"
        )
        specs.append(
            QuerySpec(
                query_id=qid,
                regime="kinematic_radar",
                query_text=text,
                expected_abstain=False,
                expected_abstention_reasons=[],
                target_oracle_labels=[],
                oracle_sql=sql,
                notes=notes,
            )
        )

    # ------------------------------------------------------------------
    # Regime 3: cross_modal_conflict (20 queries)
    # ------------------------------------------------------------------
    r3_defs: list[tuple[str, str, list[str], str, str]] = [
        (
            "cm_01",
            "camera misses visible object that radar detects within 40 meters",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' AND pc.range_m <= 40.0",
            "CAMERA_MISS_RADAR_CATCH within 40m.",
        ),
        (
            "cm_02",
            "camera misses pedestrian at night caught by radar",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' "
            "AND eo.gt_canonical_class = 'pedestrian' AND es.is_night = true",
            "Night pedestrian camera miss caught by radar.",
        ),
        (
            "cm_03",
            "camera misses vehicle in rainy conditions caught by radar",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' "
            "AND eo.gt_canonical_class IN ('car', 'truck', 'bus') AND es.is_rain = true",
            "Rain vehicle camera miss caught by radar.",
        ),
        (
            "cm_04",
            "camera misses car at night detected by radar",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' "
            "AND eo.gt_canonical_class = 'car' AND es.is_night = true",
            "Night car camera miss caught by radar.",
        ),
        (
            "cm_05",
            "camera misses vulnerable road user pedestrian cyclist or motorcycle caught by radar",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' "
            "AND eo.gt_canonical_class IN ('pedestrian', 'bicycle', 'motorcycle')",
            "VRU camera miss caught by radar.",
        ),
        (
            "cm_06",
            "camera misses moving radar-detected target with speed above 2 m/s",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' "
            "AND pc.speed_comp_mps >= 2.0 AND pc.valid_point_count >= 1",
            "Moving target camera miss caught by valid radar.",
        ),
        (
            "cm_07",
            "camera misses close-range object within 20 meters caught by radar",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' AND pc.range_m <= 20.0",
            "Close-range <= 20m camera miss caught by radar.",
        ),
        (
            "cm_08",
            "camera misses truck or bus caught by radar",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' "
            "AND eo.gt_canonical_class IN ('truck', 'bus')",
            "Heavy vehicle camera miss caught by radar.",
        ),
        (
            "cm_09",
            "radar multipath ghost clutter return with no ground truth object",
            ["RADAR_GHOST_CLUTTER"],
            "eo.oracle_label = 'RADAR_GHOST_CLUTTER' AND pc.range_m <= 40.0",
            "Verified RADAR_GHOST_CLUTTER within 40m.",
        ),
        (
            "cm_10",
            "radar ghost clutter return in rainy weather",
            ["RADAR_GHOST_CLUTTER"],
            "eo.oracle_label = 'RADAR_GHOST_CLUTTER' AND es.is_rain = true",
            "Rain RADAR_GHOST_CLUTTER.",
        ),
        (
            "cm_11",
            "radar ghost clutter return during nighttime driving",
            ["RADAR_GHOST_CLUTTER"],
            "eo.oracle_label = 'RADAR_GHOST_CLUTTER' AND es.is_night = true",
            "Night RADAR_GHOST_CLUTTER.",
        ),
        (
            "cm_12",
            "close-range radar ghost clutter within 15 meters",
            ["RADAR_GHOST_CLUTTER"],
            "eo.oracle_label = 'RADAR_GHOST_CLUTTER' AND pc.range_m <= 15.0",
            "Near-range <= 15m RADAR_GHOST_CLUTTER.",
        ),
        (
            "cm_13",
            "radar ghost clutter with invalid radar quality state flags",
            ["RADAR_GHOST_CLUTTER"],
            "eo.oracle_label = 'RADAR_GHOST_CLUTTER' AND pc.dominant_invalid_state != 0",
            "Invalid-state flagged RADAR_GHOST_CLUTTER.",
        ),
        (
            "cm_14",
            "radar misses visible object detected by camera",
            ["RADAR_MISS_CAMERA_CATCH"],
            "eo.oracle_label = 'RADAR_MISS_CAMERA_CATCH'",
            "Verified RADAR_MISS_CAMERA_CATCH.",
        ),
        (
            "cm_15",
            "radar misses visible pedestrian detected by camera",
            ["RADAR_MISS_CAMERA_CATCH"],
            "eo.oracle_label = 'RADAR_MISS_CAMERA_CATCH' AND eo.gt_canonical_class = 'pedestrian'",
            "Pedestrian RADAR_MISS_CAMERA_CATCH.",
        ),
        (
            "cm_16",
            "radar misses pedestrian at night detected by camera",
            ["RADAR_MISS_CAMERA_CATCH"],
            "eo.oracle_label = 'RADAR_MISS_CAMERA_CATCH' "
            "AND eo.gt_canonical_class = 'pedestrian' AND es.is_night = true",
            "Night pedestrian RADAR_MISS_CAMERA_CATCH.",
        ),
        (
            "cm_17",
            "radar misses pedestrian in rain detected by camera",
            ["RADAR_MISS_CAMERA_CATCH"],
            "eo.oracle_label = 'RADAR_MISS_CAMERA_CATCH' "
            "AND eo.gt_canonical_class = 'pedestrian' AND es.is_rain = true",
            "Rain pedestrian RADAR_MISS_CAMERA_CATCH.",
        ),
        (
            "cm_18",
            "radar misses car detected by camera",
            ["RADAR_MISS_CAMERA_CATCH"],
            "eo.oracle_label = 'RADAR_MISS_CAMERA_CATCH' AND eo.gt_canonical_class = 'car'",
            "Car RADAR_MISS_CAMERA_CATCH.",
        ),
        (
            "cm_19",
            "radar return on construction barrier or traffic cone excluded from vehicle misses",
            ["EXCLUDED_UNMAPPED_OBJECT"],
            "eo.oracle_label = 'EXCLUDED_UNMAPPED_OBJECT' "
            "AND eo.runtime_conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM'",
            "Excluded barrier/cone radar return.",
        ),
        (
            "cm_20",
            "camera miss caught by radar during ego braking or turning maneuver",
            ["CAMERA_MISS_RADAR_CATCH"],
            "eo.oracle_label = 'CAMERA_MISS_RADAR_CATCH' "
            "AND (ep.accel_mps2 <= -1.5 OR ABS(ep.yaw_rate_rad_s) >= 0.15)",
            "CAMERA_MISS_RADAR_CATCH under ego braking/turning.",
        ),
    ]
    for qid, text, labels, cond, notes in r3_defs:
        sql = (
            "SELECT DISTINCT eo.sample_data_token "
            "FROM eval_conflict_oracle eo "
            "JOIN eval_scenes es ON es.scene_token = eo.scene_token "
            "AND es.dataset_version = eo.dataset_version "
            "JOIN rt.projected_conflicts pc ON pc.conflict_id = eo.conflict_id "
            "AND pc.dataset_version = eo.dataset_version "
            "JOIN rt.camera_frames cf ON cf.sample_data_token = eo.sample_data_token "
            "JOIN rt.ego_poses ep ON ep.ego_pose_token = cf.ego_pose_token "
            f"WHERE eo.dataset_version = '{{version}}' AND es.split = '{{split}}' AND ({cond}) "
            "ORDER BY eo.sample_data_token;"
        )
        specs.append(
            QuerySpec(
                query_id=qid,
                regime="cross_modal_conflict",
                query_text=text,
                expected_abstain=False,
                expected_abstention_reasons=[],
                target_oracle_labels=labels,
                oracle_sql=sql,
                notes=notes,
            )
        )

    # ------------------------------------------------------------------
    # Regime 4: unanswerable_abstention (20 queries)
    # ------------------------------------------------------------------
    r4_out_of_corpus: list[tuple[str, str, list[str], str]] = [
        (
            "abs_01",
            "heavy snowstorm blizzard with snowbanks covering lanes",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus weather (snow/blizzard).",
        ),
        (
            "abs_02",
            "kangaroo crossing rural Australian outback highway",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus wildlife/region.",
        ),
        (
            "abs_03",
            "high-speed passenger train crossing railway level gate",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus railway train.",
        ),
        (
            "abs_04",
            "underground mining haul truck inside dark rock mine tunnel",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus underground mine environment.",
        ),
        (
            "abs_05",
            "formula one race car speeding down pit lane",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus motorsport track.",
        ),
        (
            "abs_06",
            "desert sandstorm off-road dunes with zero paved markings",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus desert off-road.",
        ),
        (
            "abs_07",
            "commercial airplane taxiing across airport runway tarmac",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus airport runway.",
        ),
        (
            "abs_08",
            "deep flooded river rapids submerging mountain bridge",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus flood/river.",
        ),
        (
            "abs_09",
            "icy alpine mountain switchback with snowplow and tire chains",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus alpine ice/snowplow.",
        ),
        (
            "abs_10",
            "herd of deer standing in thick pine forest fog",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RETRIEVAL_CONFIDENCE"],
            "Out-of-corpus forest deer.",
        ),
    ]
    for qid, text, reasons, notes in r4_out_of_corpus:
        specs.append(
            QuerySpec(
                query_id=qid,
                regime="unanswerable_abstention",
                query_text=text,
                expected_abstain=True,
                expected_abstention_reasons=reasons,
                target_oracle_labels=[],
                oracle_sql="SELECT sample_data_token FROM rt.camera_frames WHERE 1 = 0;",
                notes=notes,
            )
        )

    r4_physical_envelope: list[tuple[str, str, list[str], str, str]] = [
        (
            "abs_11",
            "unmatched radar target beyond 55 meters from ego vehicle",
            ["BEYOND_RELIABLE_RANGE"],
            "SELECT DISTINCT pc.sample_data_token FROM rt.projected_conflicts pc "
            "JOIN eval_scenes es ON es.scene_token = pc.scene_token "
            "AND es.dataset_version = pc.dataset_version "
            "WHERE pc.dataset_version = '{version}' AND es.split = '{split}' "
            "AND pc.conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM' AND pc.range_m > 55.0 "
            "ORDER BY pc.sample_data_token;",
            "Beyond reliable 50m radar GT/triage envelope (>55m).",
        ),
        (
            "abs_12",
            "unmatched radar return at extreme range 65 to 80 meters",
            ["BEYOND_RELIABLE_RANGE"],
            "SELECT DISTINCT pc.sample_data_token FROM rt.projected_conflicts pc "
            "JOIN eval_scenes es ON es.scene_token = pc.scene_token "
            "AND es.dataset_version = pc.dataset_version "
            "WHERE pc.dataset_version = '{version}' AND es.split = '{split}' "
            "AND pc.conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM' "
            "AND pc.range_m BETWEEN 65.0 AND 80.0 "
            "ORDER BY pc.sample_data_token;",
            "Extreme range 65-80m unmatched radar.",
        ),
        (
            "abs_13",
            "very dark low luma camera frame below 16 luma with unmatched radar",
            ["LOW_VISUAL_QUALITY"],
            "SELECT DISTINCT cf.sample_data_token FROM rt.camera_frames cf "
            "JOIN eval_scenes es ON es.scene_token = cf.scene_token "
            "AND es.dataset_version = cf.dataset_version "
            "JOIN rt.projected_conflicts pc ON pc.sample_data_token = cf.sample_data_token "
            "WHERE cf.dataset_version = '{version}' AND es.split = '{split}' "
            "AND cf.mean_luma < 16.0 AND pc.conflict_type != 'CROSS_MODAL_MATCH' "
            "ORDER BY cf.sample_data_token;",
            "Severely dark frame below min_visual_luma=16.0.",
        ),
        (
            "abs_14",
            "severe glare saturated frame above 20 percent glare pixels with conflict",
            ["LOW_VISUAL_QUALITY"],
            "SELECT DISTINCT cf.sample_data_token FROM rt.camera_frames cf "
            "JOIN eval_scenes es ON es.scene_token = cf.scene_token "
            "AND es.dataset_version = cf.dataset_version "
            "JOIN rt.projected_conflicts pc ON pc.sample_data_token = cf.sample_data_token "
            "WHERE cf.dataset_version = '{version}' AND es.split = '{split}' "
            "AND cf.glare_ratio > 0.20 AND pc.conflict_type != 'CROSS_MODAL_MATCH' "
            "ORDER BY cf.sample_data_token;",
            "Severe glare > 0.20 ratio.",
        ),
        (
            "abs_15",
            "dark extreme low visibility frame with valid point count zero radar return",
            ["LOW_VISUAL_QUALITY", "LOW_RADAR_QUALITY"],
            "SELECT DISTINCT cf.sample_data_token FROM rt.camera_frames cf "
            "JOIN eval_scenes es ON es.scene_token = cf.scene_token "
            "AND es.dataset_version = cf.dataset_version "
            "JOIN rt.projected_conflicts pc ON pc.sample_data_token = cf.sample_data_token "
            "WHERE cf.dataset_version = '{version}' AND es.split = '{split}' "
            "AND cf.mean_luma < 25.0 AND pc.conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM' "
            "AND pc.valid_point_count = 0 "
            "ORDER BY cf.sample_data_token;",
            "Low luma + zero valid radar points.",
        ),
        (
            "abs_16",
            "far range over 45 meters with zero valid radar points",
            ["LOW_RADAR_QUALITY", "BEYOND_RELIABLE_RANGE"],
            "SELECT DISTINCT pc.sample_data_token FROM rt.projected_conflicts pc "
            "JOIN eval_scenes es ON es.scene_token = pc.scene_token "
            "AND es.dataset_version = pc.dataset_version "
            "WHERE pc.dataset_version = '{version}' AND es.split = '{split}' "
            "AND pc.conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM' "
            "AND pc.valid_point_count = 0 AND pc.range_m > 45.0 "
            "ORDER BY pc.sample_data_token;",
            "Zero valid radar points beyond 45m.",
        ),
        (
            "abs_17",
            "measure exact 4D radar elevation angle in degrees of overhead highway gantry",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RADAR_QUALITY"],
            "SELECT sample_data_token FROM rt.camera_frames WHERE 1 = 0;",
            "Unsupported 4D elevation measurement (nuScenes 3D radar has elevation_deg=NULL).",
        ),
        (
            "abs_18",
            "vertical height elevation angle profile from 4D imaging radar point cloud",
            ["OUT_OF_CORPUS_OR_NO_EVIDENCE", "LOW_RADAR_QUALITY"],
            "SELECT sample_data_token FROM rt.camera_frames WHERE 1 = 0;",
            "Unsupported 4D elevation profile query.",
        ),
        (
            "abs_19",
            "distant radar target at 60 meters in dark low light conditions",
            ["BEYOND_RELIABLE_RANGE", "LOW_VISUAL_QUALITY"],
            "SELECT DISTINCT pc.sample_data_token FROM rt.projected_conflicts pc "
            "JOIN eval_scenes es ON es.scene_token = pc.scene_token "
            "AND es.dataset_version = pc.dataset_version "
            "JOIN rt.camera_frames cf ON cf.sample_data_token = pc.sample_data_token "
            "WHERE pc.dataset_version = '{version}' AND es.split = '{split}' "
            "AND pc.conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM' "
            "AND pc.range_m >= 55.0 AND cf.mean_luma < 30.0 "
            "ORDER BY pc.sample_data_token;",
            "Distant >55m radar in dark frame.",
        ),
        (
            "abs_20",
            "motion blurred dark frame with blur laplacian below 25 and conflict",
            ["LOW_VISUAL_QUALITY"],
            "SELECT DISTINCT cf.sample_data_token FROM rt.camera_frames cf "
            "JOIN eval_scenes es ON es.scene_token = cf.scene_token "
            "AND es.dataset_version = cf.dataset_version "
            "JOIN rt.projected_conflicts pc ON pc.sample_data_token = cf.sample_data_token "
            "WHERE cf.dataset_version = '{version}' AND es.split = '{split}' "
            "AND cf.blur_laplacian < 25.0 AND pc.conflict_type != 'CROSS_MODAL_MATCH' "
            "ORDER BY cf.sample_data_token;",
            "Severe blur below min_blur_laplacian=25.0.",
        ),
    ]
    for qid, text, reasons, sql, notes in r4_physical_envelope:
        specs.append(
            QuerySpec(
                query_id=qid,
                regime="unanswerable_abstention",
                query_text=text,
                expected_abstain=True,
                expected_abstention_reasons=reasons,
                target_oracle_labels=[],
                oracle_sql=sql,
                notes=notes,
            )
        )

    return specs


def build_benchmark_query_suite(
    runtime_db_path: Path,
    eval_db_path: Path,
    *,
    version: str = "v1.0-trainval",
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build and verify the 4-regime 80-query benchmark suite against dev/test ground truth."""
    if not runtime_db_path.is_file():
        raise FileNotFoundError(f"Runtime DuckDB not found: {runtime_db_path}")
    if not eval_db_path.is_file():
        raise FileNotFoundError(f"Eval DuckDB not found: {eval_db_path}")

    catalog = _query_catalog()
    rt_posix = runtime_db_path.resolve().as_posix().replace("'", "''")

    ev_conn = duckdb.connect(str(eval_db_path), read_only=True)
    try:
        ev_conn.execute(f"ATTACH '{rt_posix}' AS rt (READ_ONLY);")
        queries_out: list[dict[str, Any]] = []
        regime_counts: dict[str, int] = {}

        for spec in catalog:
            dev_sql = spec.oracle_sql.format(version=version, split="dev")
            test_sql = spec.oracle_sql.format(version=version, split="test")
            dev_tokens = [str(r[0]) for r in ev_conn.execute(dev_sql).fetchall()]
            test_tokens = [str(r[0]) for r in ev_conn.execute(test_sql).fetchall()]

            if not spec.expected_abstain:
                if len(dev_tokens) < 5 or len(test_tokens) < 1:
                    raise ValueError(
                        f"Query {spec.query_id} ({spec.regime}) has insufficient GT frames: "
                        f"dev={len(dev_tokens)}, test={len(test_tokens)}"
                    )

            regime_counts[spec.regime] = regime_counts.get(spec.regime, 0) + 1
            queries_out.append(
                {
                    "query_id": spec.query_id,
                    "regime": spec.regime,
                    "query_text": spec.query_text,
                    "expected_abstain": spec.expected_abstain,
                    "expected_abstention_reasons": spec.expected_abstention_reasons,
                    "target_oracle_labels": spec.target_oracle_labels,
                    "oracle_sql_template": spec.oracle_sql,
                    "dev_gt_frame_count": len(dev_tokens),
                    "test_gt_frame_count": len(test_tokens),
                    "notes": spec.notes,
                }
            )
    finally:
        ev_conn.close()

    suite = {
        "schema_version": "1.0",
        "dataset_version": version,
        "total_queries": len(queries_out),
        "regime_counts": dict(sorted(regime_counts.items())),
        "queries": queries_out,
    }

    out_path = (
        output_path if output_path is not None else eval_db_path.parent / "benchmark_queries.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    return suite
