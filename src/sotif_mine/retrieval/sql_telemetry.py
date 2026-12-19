"""Telemetry-only DuckDB SQL retriever (observable signals only, zero eval leakage)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb

from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.retrieval.types import RetrievalHit, TelemetryFilter

# Deterministic SQL salience expression over observable `projected_conflicts` columns.
_CONFLICT_SALIENCE_SQL = """
CASE
    WHEN pc.conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM' THEN
        GREATEST(0.0, 1.0 - GREATEST(0.0, COALESCE(pc.range_m, 80.0) - 5.0) / 75.0)
        + 0.35 * LEAST(
            1.0,
            COALESCE(pc.valid_point_count, 0) * 1.0
            / GREATEST(1, COALESCE(pc.cluster_point_count, 1))
          )
        + CASE WHEN pc.dominant_invalid_state = 0 THEN 0.15 ELSE 0.0 END
        + 0.30 * LEAST(1.0, ABS(COALESCE(pc.speed_comp_mps, 0.0)) / 5.0)
        + 0.20 * LEAST(1.0, GREATEST(0.0, (COALESCE(pc.max_rcs, -10.0) + 10.0) / 35.0))
        + 0.10 * LEAST(1.0, GREATEST(0, COALESCE(pc.cluster_point_count, 1) - 1) / 3.0)
    WHEN pc.conflict_type = 'UNMATCHED_CAMERA_DETECTION' THEN
        0.85
        + 0.65 * LEAST(1.0, GREATEST(0.0, COALESCE(pc.det_score, 0.0)))
        + 0.25 * LEAST(
            1.0,
            SQRT(
                GREATEST(0.0, pc.roi_x2 - pc.roi_x1) * GREATEST(0.0, pc.roi_y2 - pc.roi_y1)
            ) / 250.0
          )
        + CASE WHEN pc.class_name IN ('pedestrian', 'bicycle', 'motorcycle') THEN 0.25 ELSE 0.0 END
    ELSE 0.0
END
""".strip()


def _in_clause(col: str, values: Sequence[Any], params: list[Any]) -> str:
    placeholders = ", ".join(["?"] * len(values))
    params.extend(values)
    return f"{col} IN ({placeholders})"


def _build_frame_where(
    tf: TelemetryFilter,
    params: list[Any],
) -> list[str]:
    clauses: list[str] = []
    if tf.dataset_version is not None:
        clauses.append("cf.dataset_version = ?")
        params.append(tf.dataset_version)
    if tf.allowed_scene_tokens is not None:
        if not tf.allowed_scene_tokens:
            clauses.append("1 = 0")
        else:
            clauses.append(_in_clause("cf.scene_token", tf.allowed_scene_tokens, params))
    if tf.channels:
        clauses.append(_in_clause("cf.channel", tf.channels, params))

    if tf.min_mean_luma is not None:
        clauses.append("cf.mean_luma >= ?")
        params.append(tf.min_mean_luma)
    if tf.max_mean_luma is not None:
        clauses.append("cf.mean_luma <= ?")
        params.append(tf.max_mean_luma)
    if tf.min_dark_pixel_ratio is not None:
        clauses.append("cf.dark_pixel_ratio >= ?")
        params.append(tf.min_dark_pixel_ratio)
    if tf.max_dark_pixel_ratio is not None:
        clauses.append("cf.dark_pixel_ratio <= ?")
        params.append(tf.max_dark_pixel_ratio)
    if tf.min_glare_ratio is not None:
        clauses.append("cf.glare_ratio >= ?")
        params.append(tf.min_glare_ratio)
    if tf.max_glare_ratio is not None:
        clauses.append("cf.glare_ratio <= ?")
        params.append(tf.max_glare_ratio)
    if tf.min_blur_laplacian is not None:
        clauses.append("cf.blur_laplacian >= ?")
        params.append(tf.min_blur_laplacian)
    if tf.max_blur_laplacian is not None:
        clauses.append("cf.blur_laplacian <= ?")
        params.append(tf.max_blur_laplacian)

    if tf.min_ego_speed_mps is not None:
        clauses.append("ep.speed_mps >= ?")
        params.append(tf.min_ego_speed_mps)
    if tf.max_ego_speed_mps is not None:
        clauses.append("ep.speed_mps <= ?")
        params.append(tf.max_ego_speed_mps)
    if tf.min_abs_yaw_rate_rad_s is not None:
        clauses.append("ABS(ep.yaw_rate_rad_s) >= ?")
        params.append(tf.min_abs_yaw_rate_rad_s)
    if tf.min_ego_accel_mps2 is not None:
        clauses.append("ep.accel_mps2 >= ?")
        params.append(tf.min_ego_accel_mps2)
    if tf.max_ego_accel_mps2 is not None:
        clauses.append("ep.accel_mps2 <= ?")
        params.append(tf.max_ego_accel_mps2)

    if tf.frame_detected_classes:
        placeholders = ", ".join(["?"] * len(tf.frame_detected_classes))
        clauses.append(
            f"""EXISTS (
                SELECT 1 FROM detector_boxes_2d d
                WHERE d.sample_data_token = cf.sample_data_token
                  AND d.class_name IN ({placeholders})
                  AND d.score >= ?
            )"""
        )
        params.extend(tf.frame_detected_classes)
        params.append(tf.min_frame_det_score)

    return clauses


def _build_conflict_where(
    tf: TelemetryFilter,
    params: list[Any],
) -> list[str]:
    clauses: list[str] = []
    if tf.conflict_types:
        clauses.append(_in_clause("pc.conflict_type", tf.conflict_types, params))
    if tf.class_names:
        clauses.append(_in_clause("pc.class_name", tf.class_names, params))
    if tf.min_range_m is not None:
        clauses.append("pc.range_m >= ?")
        params.append(tf.min_range_m)
    if tf.max_range_m is not None:
        clauses.append("pc.range_m <= ?")
        params.append(tf.max_range_m)
    if tf.min_speed_comp_mps is not None:
        clauses.append("pc.speed_comp_mps >= ?")
        params.append(tf.min_speed_comp_mps)
    if tf.max_speed_comp_mps is not None:
        clauses.append("pc.speed_comp_mps <= ?")
        params.append(tf.max_speed_comp_mps)
    if tf.min_radial_vel_mps is not None:
        clauses.append("pc.radial_vel_mps >= ?")
        params.append(tf.min_radial_vel_mps)
    if tf.max_radial_vel_mps is not None:
        clauses.append("pc.radial_vel_mps <= ?")
        params.append(tf.max_radial_vel_mps)
    if tf.min_rcs is not None:
        clauses.append("pc.max_rcs >= ?")
        params.append(tf.min_rcs)
    if tf.max_rcs is not None:
        clauses.append("pc.max_rcs <= ?")
        params.append(tf.max_rcs)
    if tf.min_det_score is not None:
        clauses.append("pc.det_score >= ?")
        params.append(tf.min_det_score)
    if tf.max_det_score is not None:
        clauses.append("pc.det_score <= ?")
        params.append(tf.max_det_score)
    if tf.min_cluster_point_count is not None:
        clauses.append("pc.cluster_point_count >= ?")
        params.append(tf.min_cluster_point_count)
    if tf.max_valid_point_count is not None:
        clauses.append("pc.valid_point_count <= ?")
        params.append(tf.max_valid_point_count)
    if tf.require_valid_radar is True:
        clauses.append("pc.valid_point_count > 0 AND pc.dominant_invalid_state = 0")
    elif tf.require_valid_radar is False:
        clauses.append("(pc.invalid_point_count > 0 OR pc.dominant_invalid_state != 0)")
    if tf.ambig_states:
        clauses.append(_in_clause("pc.dominant_ambig_state", tf.ambig_states, params))
    if tf.dyn_props:
        clauses.append(_in_clause("pc.dominant_dyn_prop", tf.dyn_props, params))
    if tf.min_nearest_det_dist_px is not None:
        clauses.append("pc.nearest_det_dist_px >= ?")
        params.append(tf.min_nearest_det_dist_px)
    return clauses


def _order_expressions(sort_by: str) -> tuple[str, str]:
    """Return `(conflict_partition_order, final_order_by)` SQL snippets."""
    partition_map = {
        "closest_range": "COALESCE(range_m, 1e9) ASC, salience_score DESC",
        "highest_speed": "ABS(COALESCE(speed_comp_mps, 0.0)) DESC, salience_score DESC",
        "highest_rcs": "COALESCE(max_rcs, -1e9) DESC, salience_score DESC",
        "lowest_rcs": "COALESCE(max_rcs, 1e9) ASC, salience_score DESC",
    }
    final_map = {
        "salience": "COALESCE(conflict_salience, 0.0) DESC, matched_conflict_count DESC",
        "closest_range": "COALESCE(range_m, 1e9) ASC, COALESCE(conflict_salience, 0.0) DESC",
        "highest_speed": (
            "ABS(COALESCE(speed_comp_mps, 0.0)) DESC, COALESCE(conflict_salience, 0.0) DESC"
        ),
        "highest_rcs": "COALESCE(max_rcs, -1e9) DESC, COALESCE(conflict_salience, 0.0) DESC",
        "lowest_rcs": "COALESCE(max_rcs, 1e9) ASC, COALESCE(conflict_salience, 0.0) DESC",
        "darkest": "mean_luma ASC, dark_pixel_ratio DESC",
        "highest_glare": "glare_ratio DESC, mean_luma DESC",
        "highest_ego_speed": "ego_speed_mps DESC, COALESCE(conflict_salience, 0.0) DESC",
        "hardest_braking": "ego_accel_mps2 ASC, ego_speed_mps DESC",
    }
    part_expr = partition_map.get(sort_by, "salience_score DESC")
    final_expr = final_map.get(sort_by, final_map["salience"])
    return part_expr, final_expr


def _compute_sql_score(sort_by: str, row: dict[str, Any]) -> float:
    if sort_by == "closest_range":
        r = row.get("range_m")
        return round(1.0 / (1.0 + max(0.0, float(r))) if r is not None else 0.0, 6)
    if sort_by == "highest_speed":
        s = row.get("speed_comp_mps")
        return round(abs(float(s)) if s is not None else 0.0, 6)
    if sort_by == "highest_rcs":
        rcs = row.get("max_rcs")
        return round(float(rcs) if rcs is not None else -100.0, 6)
    if sort_by == "lowest_rcs":
        rcs = row.get("max_rcs")
        return round(-float(rcs) if rcs is not None else -100.0, 6)
    if sort_by == "darkest":
        return round(255.0 - float(row.get("mean_luma", 255.0)), 6)
    if sort_by == "highest_glare":
        return round(float(row.get("glare_ratio", 0.0)), 6)
    if sort_by == "highest_ego_speed":
        return round(float(row.get("ego_speed_mps", 0.0)), 6)
    if sort_by == "hardest_braking":
        return round(-float(row.get("ego_accel_mps2", 0.0)), 6)
    return round(float(row.get("conflict_salience") or 0.0), 6)


_ROW_COLUMNS = (
    "sample_data_token",
    "sample_token",
    "scene_token",
    "dataset_version",
    "channel",
    "timestamp",
    "filename",
    "mean_luma",
    "glare_ratio",
    "dark_pixel_ratio",
    "blur_laplacian",
    "ego_speed_mps",
    "ego_yaw_rate_rad_s",
    "ego_accel_mps2",
    "conflict_id",
    "conflict_type",
    "class_name",
    "det_score",
    "u",
    "v",
    "roi_x1",
    "roi_y1",
    "roi_x2",
    "roi_y2",
    "range_m",
    "depth_m",
    "ego_x",
    "ego_y",
    "vx_comp_ego",
    "vy_comp_ego",
    "speed_comp_mps",
    "radial_vel_mps",
    "max_rcs",
    "mean_rcs",
    "cluster_point_count",
    "valid_point_count",
    "invalid_point_count",
    "dominant_invalid_state",
    "dominant_ambig_state",
    "dominant_dyn_prop",
    "nearest_det_dist_px",
    "conflict_salience",
    "matched_conflict_count",
)


def _row_to_telemetry(row_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        "timestamp": row_dict["timestamp"],
        "mean_luma": row_dict["mean_luma"],
        "glare_ratio": row_dict["glare_ratio"],
        "dark_pixel_ratio": row_dict["dark_pixel_ratio"],
        "blur_laplacian": row_dict["blur_laplacian"],
        "ego_speed_mps": row_dict["ego_speed_mps"],
        "ego_yaw_rate_rad_s": row_dict["ego_yaw_rate_rad_s"],
        "ego_accel_mps2": row_dict["ego_accel_mps2"],
        "class_name": row_dict["class_name"],
        "det_score": row_dict["det_score"],
        "u": row_dict["u"],
        "v": row_dict["v"],
        "roi_x1": row_dict["roi_x1"],
        "roi_y1": row_dict["roi_y1"],
        "roi_x2": row_dict["roi_x2"],
        "roi_y2": row_dict["roi_y2"],
        "range_m": row_dict["range_m"],
        "depth_m": row_dict["depth_m"],
        "ego_x": row_dict["ego_x"],
        "ego_y": row_dict["ego_y"],
        "vx_comp_ego": row_dict["vx_comp_ego"],
        "vy_comp_ego": row_dict["vy_comp_ego"],
        "speed_comp_mps": row_dict["speed_comp_mps"],
        "radial_vel_mps": row_dict["radial_vel_mps"],
        "max_rcs": row_dict["max_rcs"],
        "mean_rcs": row_dict["mean_rcs"],
        "cluster_point_count": row_dict["cluster_point_count"],
        "valid_point_count": row_dict["valid_point_count"],
        "invalid_point_count": row_dict["invalid_point_count"],
        "dominant_invalid_state": row_dict["dominant_invalid_state"],
        "dominant_ambig_state": row_dict["dominant_ambig_state"],
        "dominant_dyn_prop": row_dict["dominant_dyn_prop"],
        "nearest_det_dist_px": row_dict["nearest_det_dist_px"],
        "conflict_salience": row_dict["conflict_salience"],
    }


class SqlTelemetryRetriever:
    """Parameterized DuckDB SQL retriever over observable runtime telemetry."""

    def __init__(self, runtime_db_path: Path) -> None:
        self.runtime_db_path = assert_runtime_path_allowed(runtime_db_path)

    def search(
        self,
        query_filter: TelemetryFilter | None = None,
        top_k: int = 20,
    ) -> list[RetrievalHit]:
        """Rank camera frames matching observable telemetry filters."""
        if top_k <= 0:
            return []
        tf = query_filter if query_filter is not None else TelemetryFilter()

        params: list[Any] = []
        frame_clauses = _build_frame_where(tf, params)
        conflict_clauses = _build_conflict_where(tf, params)
        part_order, final_order = _order_expressions(tf.sort_by)

        if tf.has_conflict_constraints():
            all_where = frame_clauses + conflict_clauses
            where_sql = f"WHERE {' AND '.join(all_where)}" if all_where else ""
            sql = f"""
            WITH ranked_matches AS (
                SELECT
                    cf.sample_data_token,
                    cf.sample_token,
                    cf.scene_token,
                    cf.dataset_version,
                    cf.channel,
                    cf.timestamp,
                    cf.filename,
                    cf.mean_luma,
                    cf.glare_ratio,
                    cf.dark_pixel_ratio,
                    cf.blur_laplacian,
                    ep.speed_mps AS ego_speed_mps,
                    ep.yaw_rate_rad_s AS ego_yaw_rate_rad_s,
                    ep.accel_mps2 AS ego_accel_mps2,
                    pc.conflict_id,
                    pc.conflict_type,
                    pc.class_name,
                    pc.det_score,
                    pc.u,
                    pc.v,
                    pc.roi_x1,
                    pc.roi_y1,
                    pc.roi_x2,
                    pc.roi_y2,
                    pc.range_m,
                    pc.depth_m,
                    pc.ego_x,
                    pc.ego_y,
                    pc.vx_comp_ego,
                    pc.vy_comp_ego,
                    pc.speed_comp_mps,
                    pc.radial_vel_mps,
                    pc.max_rcs,
                    pc.mean_rcs,
                    pc.cluster_point_count,
                    pc.valid_point_count,
                    pc.invalid_point_count,
                    pc.dominant_invalid_state,
                    pc.dominant_ambig_state,
                    pc.dominant_dyn_prop,
                    pc.nearest_det_dist_px,
                    ({_CONFLICT_SALIENCE_SQL}) AS salience_score,
                    COUNT(*) OVER (PARTITION BY cf.sample_data_token) AS matched_conflict_count
                FROM camera_frames cf
                JOIN ego_poses ep ON cf.ego_pose_token = ep.ego_pose_token
                JOIN projected_conflicts pc ON pc.sample_data_token = cf.sample_data_token
                {where_sql}
            ),
            per_frame AS (
                SELECT
                    *,
                    salience_score AS conflict_salience,
                    ROW_NUMBER() OVER (
                        PARTITION BY sample_data_token
                        ORDER BY {part_order}, conflict_id ASC
                    ) AS rn
                FROM ranked_matches
            )
            SELECT {", ".join(_ROW_COLUMNS)}
            FROM per_frame
            WHERE rn = 1
            ORDER BY {final_order}, sample_data_token ASC
            LIMIT ?;
            """
        else:
            where_sql = f"WHERE {' AND '.join(frame_clauses)}" if frame_clauses else ""
            cte_params: list[Any] = []
            cte_clauses: list[str] = ["pc.conflict_type != 'CROSS_MODAL_MATCH'"]
            if tf.dataset_version is not None:
                cte_clauses.append("pc.dataset_version = ?")
                cte_params.append(tf.dataset_version)
            if tf.allowed_scene_tokens is not None:
                if not tf.allowed_scene_tokens:
                    cte_clauses.append("1 = 0")
                else:
                    cte_clauses.append(
                        _in_clause("pc.scene_token", tf.allowed_scene_tokens, cte_params)
                    )
            cte_where_sql = " AND ".join(cte_clauses)
            # CTE params precede frame_clauses params in query text.
            params = [*cte_params, *params]
            sql = f"""
            WITH top_non_match AS (
                SELECT
                    pc.sample_data_token,
                    pc.conflict_id,
                    pc.conflict_type,
                    pc.class_name,
                    pc.det_score,
                    pc.u,
                    pc.v,
                    pc.roi_x1,
                    pc.roi_y1,
                    pc.roi_x2,
                    pc.roi_y2,
                    pc.range_m,
                    pc.depth_m,
                    pc.ego_x,
                    pc.ego_y,
                    pc.vx_comp_ego,
                    pc.vy_comp_ego,
                    pc.speed_comp_mps,
                    pc.radial_vel_mps,
                    pc.max_rcs,
                    pc.mean_rcs,
                    pc.cluster_point_count,
                    pc.valid_point_count,
                    pc.invalid_point_count,
                    pc.dominant_invalid_state,
                    pc.dominant_ambig_state,
                    pc.dominant_dyn_prop,
                    pc.nearest_det_dist_px,
                    ({_CONFLICT_SALIENCE_SQL}) AS conflict_salience,
                    COUNT(*) OVER (PARTITION BY pc.sample_data_token) AS matched_conflict_count,
                    ROW_NUMBER() OVER (
                        PARTITION BY pc.sample_data_token
                        ORDER BY ({_CONFLICT_SALIENCE_SQL}) DESC, pc.conflict_id ASC
                    ) AS rn
                FROM projected_conflicts pc
                WHERE {cte_where_sql}
            ),
            joined AS (
                SELECT
                    cf.sample_data_token,
                    cf.sample_token,
                    cf.scene_token,
                    cf.dataset_version,
                    cf.channel,
                    cf.timestamp,
                    cf.filename,
                    cf.mean_luma,
                    cf.glare_ratio,
                    cf.dark_pixel_ratio,
                    cf.blur_laplacian,
                    ep.speed_mps AS ego_speed_mps,
                    ep.yaw_rate_rad_s AS ego_yaw_rate_rad_s,
                    ep.accel_mps2 AS ego_accel_mps2,
                    tnm.conflict_id,
                    tnm.conflict_type,
                    tnm.class_name,
                    tnm.det_score,
                    tnm.u,
                    tnm.v,
                    tnm.roi_x1,
                    tnm.roi_y1,
                    tnm.roi_x2,
                    tnm.roi_y2,
                    tnm.range_m,
                    tnm.depth_m,
                    tnm.ego_x,
                    tnm.ego_y,
                    tnm.vx_comp_ego,
                    tnm.vy_comp_ego,
                    tnm.speed_comp_mps,
                    tnm.radial_vel_mps,
                    tnm.max_rcs,
                    tnm.mean_rcs,
                    tnm.cluster_point_count,
                    tnm.valid_point_count,
                    tnm.invalid_point_count,
                    tnm.dominant_invalid_state,
                    tnm.dominant_ambig_state,
                    tnm.dominant_dyn_prop,
                    tnm.nearest_det_dist_px,
                    tnm.conflict_salience,
                    COALESCE(tnm.matched_conflict_count, 0) AS matched_conflict_count
                FROM camera_frames cf
                JOIN ego_poses ep ON cf.ego_pose_token = ep.ego_pose_token
                LEFT JOIN top_non_match tnm
                  ON tnm.sample_data_token = cf.sample_data_token AND tnm.rn = 1
                {where_sql}
            )
            SELECT {", ".join(_ROW_COLUMNS)}
            FROM joined
            ORDER BY {final_order}, sample_data_token ASC
            LIMIT ?;
            """

        params.append(top_k)
        conn = duckdb.connect(str(self.runtime_db_path), read_only=True)
        try:
            raw_rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()

        hits: list[RetrievalHit] = []
        for idx, raw in enumerate(raw_rows, start=1):
            row_dict = dict(zip(_ROW_COLUMNS, raw, strict=True))
            score = _compute_sql_score(tf.sort_by, row_dict)
            hits.append(
                RetrievalHit(
                    rank=idx,
                    sample_data_token=str(row_dict["sample_data_token"]),
                    sample_token=str(row_dict["sample_token"]),
                    scene_token=str(row_dict["scene_token"]),
                    dataset_version=str(row_dict["dataset_version"]),
                    channel=str(row_dict["channel"]),
                    filename=str(row_dict["filename"]),
                    score=score,
                    retrieval_mode="sql_telemetry",
                    top_conflict_id=(
                        str(row_dict["conflict_id"])
                        if row_dict["conflict_id"] is not None
                        else None
                    ),
                    top_conflict_type=(
                        str(row_dict["conflict_type"])
                        if row_dict["conflict_type"] is not None
                        else None
                    ),
                    source_ranks={"sql_telemetry": idx},
                    source_scores={"sql_telemetry": score},
                    matched_conflict_count=int(row_dict["matched_conflict_count"] or 0),
                    telemetry=_row_to_telemetry(row_dict),
                )
            )
        return hits

    def fetch_frame_metadata(
        self,
        sample_data_tokens: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        """Fetch observable frame, ego, and top non-match conflict telemetry by token."""
        tokens = list(dict.fromkeys(str(t) for t in sample_data_tokens if t))
        if not tokens:
            return {}
        placeholders = ", ".join(["?"] * len(tokens))
        sql = f"""
        WITH top_non_match AS (
            SELECT
                pc.sample_data_token,
                pc.conflict_id,
                pc.conflict_type,
                pc.class_name,
                pc.det_score,
                pc.u,
                pc.v,
                pc.roi_x1,
                pc.roi_y1,
                pc.roi_x2,
                pc.roi_y2,
                pc.range_m,
                pc.depth_m,
                pc.ego_x,
                pc.ego_y,
                pc.vx_comp_ego,
                pc.vy_comp_ego,
                pc.speed_comp_mps,
                pc.radial_vel_mps,
                pc.max_rcs,
                pc.mean_rcs,
                pc.cluster_point_count,
                pc.valid_point_count,
                pc.invalid_point_count,
                pc.dominant_invalid_state,
                pc.dominant_ambig_state,
                pc.dominant_dyn_prop,
                pc.nearest_det_dist_px,
                ({_CONFLICT_SALIENCE_SQL}) AS conflict_salience,
                COUNT(*) OVER (PARTITION BY pc.sample_data_token) AS matched_conflict_count,
                ROW_NUMBER() OVER (
                    PARTITION BY pc.sample_data_token
                    ORDER BY ({_CONFLICT_SALIENCE_SQL}) DESC, pc.conflict_id ASC
                ) AS rn
            FROM projected_conflicts pc
            WHERE pc.sample_data_token IN ({placeholders})
              AND pc.conflict_type != 'CROSS_MODAL_MATCH'
        )
        SELECT
            cf.sample_data_token,
            cf.sample_token,
            cf.scene_token,
            cf.dataset_version,
            cf.channel,
            cf.timestamp,
            cf.filename,
            cf.mean_luma,
            cf.glare_ratio,
            cf.dark_pixel_ratio,
            cf.blur_laplacian,
            ep.speed_mps AS ego_speed_mps,
            ep.yaw_rate_rad_s AS ego_yaw_rate_rad_s,
            ep.accel_mps2 AS ego_accel_mps2,
            tnm.conflict_id,
            tnm.conflict_type,
            tnm.class_name,
            tnm.det_score,
            tnm.u,
            tnm.v,
            tnm.roi_x1,
            tnm.roi_y1,
            tnm.roi_x2,
            tnm.roi_y2,
            tnm.range_m,
            tnm.depth_m,
            tnm.ego_x,
            tnm.ego_y,
            tnm.vx_comp_ego,
            tnm.vy_comp_ego,
            tnm.speed_comp_mps,
            tnm.radial_vel_mps,
            tnm.max_rcs,
            tnm.mean_rcs,
            tnm.cluster_point_count,
            tnm.valid_point_count,
            tnm.invalid_point_count,
            tnm.dominant_invalid_state,
            tnm.dominant_ambig_state,
            tnm.dominant_dyn_prop,
            tnm.nearest_det_dist_px,
            tnm.conflict_salience,
            COALESCE(tnm.matched_conflict_count, 0) AS matched_conflict_count
        FROM camera_frames cf
        JOIN ego_poses ep ON cf.ego_pose_token = ep.ego_pose_token
        LEFT JOIN top_non_match tnm
          ON tnm.sample_data_token = cf.sample_data_token AND tnm.rn = 1
        WHERE cf.sample_data_token IN ({placeholders});
        """
        conn = duckdb.connect(str(self.runtime_db_path), read_only=True)
        try:
            raw_rows = conn.execute(sql, [*tokens, *tokens]).fetchall()
        finally:
            conn.close()

        meta: dict[str, dict[str, Any]] = {}
        for raw in raw_rows:
            row_dict = dict(zip(_ROW_COLUMNS, raw, strict=True))
            meta[str(row_dict["sample_data_token"])] = {
                "sample_token": str(row_dict["sample_token"]),
                "scene_token": str(row_dict["scene_token"]),
                "dataset_version": str(row_dict["dataset_version"]),
                "channel": str(row_dict["channel"]),
                "filename": str(row_dict["filename"]),
                "top_conflict_id": (
                    str(row_dict["conflict_id"])
                    if row_dict["conflict_id"] is not None
                    else None
                ),
                "top_conflict_type": (
                    str(row_dict["conflict_type"])
                    if row_dict["conflict_type"] is not None
                    else None
                ),
                "matched_conflict_count": int(row_dict["matched_conflict_count"] or 0),
                "telemetry": _row_to_telemetry(row_dict),
            }
        return meta
