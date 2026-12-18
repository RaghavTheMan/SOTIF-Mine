"""Streaming isolated dual-DB ingestion for runtime and evaluation DuckDB stores."""

from __future__ import annotations

import gc
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import psutil
import pyarrow as pa

from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.ingest.kinematics import compute_channel_kinematics
from sotif_mine.ingest.pixel_stats import CameraPixelStats, compute_camera_pixel_stats
from sotif_mine.ingest.radar_adapter import RADAR_18_FIELDS, NuScenesRadarAdapter, RadarAdapter
from sotif_mine.ingest.schema import init_eval_schema, init_runtime_schema
from sotif_mine.taxonomy import map_nuscenes_category

_RADAR_PA_TYPES: dict[str, pa.DataType] = {
    "x": pa.float32(),
    "y": pa.float32(),
    "z": pa.float32(),
    "dyn_prop": pa.int8(),
    "id": pa.int16(),
    "rcs": pa.float32(),
    "vx": pa.float32(),
    "vy": pa.float32(),
    "vx_comp": pa.float32(),
    "vy_comp": pa.float32(),
    "is_quality_valid": pa.int8(),
    "ambig_state": pa.int8(),
    "x_rms": pa.int8(),
    "y_rms": pa.int8(),
    "invalid_state": pa.int8(),
    "pdh0": pa.int8(),
    "vx_rms": pa.int8(),
    "vy_rms": pa.int8(),
}


@dataclass(frozen=True)
class RuntimeIngestCounts:
    """Row counts written to the runtime DuckDB store."""

    scenes_runtime: int
    samples: int
    calibrated_sensors: int
    ego_poses: int
    camera_frames: int
    radar_sweeps: int
    radar_points: int
    peak_rss_mb: float


@dataclass(frozen=True)
class EvalIngestCounts:
    """Row counts written to the isolated evaluation DuckDB store."""

    eval_scenes: int
    gt_boxes_3d: int
    peak_rss_mb: float


@dataclass(frozen=True)
class IngestSummary:
    """Combined summary returned by full dual-DB ingestion."""

    dataset_version: str
    runtime: RuntimeIngestCounts
    eval: EvalIngestCounts
    peak_rss_mb: float


def _sample_rss_mb(current_peak: float) -> float:
    mem = psutil.Process().memory_info()
    rss_mb = mem.rss / (1024.0 * 1024.0)
    peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)
    return max(current_peak, rss_mb, peak_wset_mb)


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sql_literal_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _new_helper_conn() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    conn.execute("SET memory_limit='3GB';")
    conn.execute("SET threads=4;")
    return conn


def _bulk_insert_arrow(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    arrow_table: pa.Table,
) -> None:
    if arrow_table.num_rows == 0:
        return
    view_name = f"__batch_{table_name}"
    conn.register(view_name, arrow_table)
    try:
        cols = ", ".join(arrow_table.column_names)
        conn.execute(f"INSERT INTO {table_name} ({cols}) SELECT {cols} FROM {view_name};")
    finally:
        conn.unregister(view_name)


def _delete_version_rows(
    conn: duckdb.DuckDBPyConnection,
    tables: tuple[str, ...],
    version: str,
) -> None:
    for tbl in tables:
        conn.execute(f"DELETE FROM {tbl} WHERE dataset_version = ?;", [version])


def _load_keyframe_sample_data(
    meta_dir: Path,
    extracted_root: Path,
) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Stream-filter `sample_data.json` via DuckDB to keyframes with existing files."""
    sd_path = _sql_literal_path(meta_dir / "sample_data.json")
    helper = _new_helper_conn()
    try:
        rows = helper.execute(
            f"""
            SELECT
                token,
                sample_token,
                ego_pose_token,
                calibrated_sensor_token,
                CAST(timestamp AS BIGINT) AS timestamp,
                filename
            FROM read_json_auto('{sd_path}', maximum_object_size=67108864)
            WHERE is_key_frame = true
              AND (filename LIKE 'samples/CAM_%' OR filename LIKE 'samples/RADAR_%');
            """
        ).fetchall()
    finally:
        helper.close()

    records: list[dict[str, Any]] = []
    present_samples: set[str] = set()
    pose_tokens: set[str] = set()
    for token, sample_token, ego_pose_token, cal_token, timestamp, filename in rows:
        rel_path = str(filename).replace("\\", "/")
        if not (extracted_root / rel_path).is_file():
            continue
        records.append(
            {
                "sample_data_token": str(token),
                "sample_token": str(sample_token),
                "ego_pose_token": str(ego_pose_token),
                "calibrated_sensor_token": str(cal_token),
                "timestamp": int(timestamp),
                "filename": rel_path,
            }
        )
        present_samples.add(str(sample_token))
        pose_tokens.add(str(ego_pose_token))
    return records, present_samples, pose_tokens


def _load_filtered_ego_poses(
    meta_dir: Path,
    pose_tokens: set[str],
) -> dict[str, dict[str, Any]]:
    """Stream-filter `ego_pose.json` via DuckDB semi-join on referenced keyframe tokens."""
    if not pose_tokens:
        return {}
    ep_path = _sql_literal_path(meta_dir / "ego_pose.json")
    token_tbl = pa.table({"token": pa.array(sorted(pose_tokens), type=pa.string())})
    helper = _new_helper_conn()
    try:
        helper.register("__wanted_poses", token_tbl)
        rows = helper.execute(
            f"""
            SELECT
                ep.token,
                CAST(ep.timestamp AS BIGINT) AS timestamp,
                CAST(ep.translation[1] AS DOUBLE) AS tx,
                CAST(ep.translation[2] AS DOUBLE) AS ty,
                CAST(ep.translation[3] AS DOUBLE) AS tz,
                CAST(ep.rotation[1] AS DOUBLE) AS qw,
                CAST(ep.rotation[2] AS DOUBLE) AS qx,
                CAST(ep.rotation[3] AS DOUBLE) AS qy,
                CAST(ep.rotation[4] AS DOUBLE) AS qz
            FROM read_json_auto('{ep_path}', maximum_object_size=67108864) ep
            INNER JOIN __wanted_poses w ON ep.token = w.token;
            """
        ).fetchall()
    finally:
        helper.close()

    return {
        str(tok): {
            "ego_pose_token": str(tok),
            "timestamp": int(ts),
            "tx": float(tx),
            "ty": float(ty),
            "tz": float(tz),
            "qw": float(qw),
            "qx": float(qx),
            "qy": float(qy),
            "qz": float(qz),
        }
        for tok, ts, tx, ty, tz, qw, qx, qy, qz in rows
    }


def _compute_camera_row(
    item: tuple[dict[str, Any], Path],
) -> tuple[dict[str, Any], CameraPixelStats]:
    rec, extracted_root = item
    stats = compute_camera_pixel_stats(extracted_root / rec["filename"])
    return rec, stats


def ingest_runtime_store(
    extracted_root: Path,
    runtime_db_path: Path,
    version: str,
    chunk_size: int = 256,
    workers: int = 4,
    radar_adapter: RadarAdapter | None = None,
) -> RuntimeIngestCounts:
    """Ingest observable runtime signals into `runtime_db_path`.

    Never reads `scene["description"]` or annotation/GT metadata files.
    Enforces `assert_runtime_path_allowed` before opening the database.
    """
    safe_db_path = assert_runtime_path_allowed(runtime_db_path)
    safe_db_path.parent.mkdir(parents=True, exist_ok=True)
    meta_dir = extracted_root / version
    if not (meta_dir / "scene.json").is_file():
        raise FileNotFoundError(f"Missing extracted metadata in {meta_dir}")

    peak_rss = _sample_rss_mb(0.0)
    adapter: RadarAdapter = radar_adapter if radar_adapter is not None else NuScenesRadarAdapter()

    # Load small runtime metadata tables (explicitly omitting scene.description).
    sensors = {str(s["token"]): s for s in _read_json_list(meta_dir / "sensor.json")}
    logs = {str(lg["token"]): lg for lg in _read_json_list(meta_dir / "log.json")}
    cal_sensors_raw = _read_json_list(meta_dir / "calibrated_sensor.json")
    samples_raw = _read_json_list(meta_dir / "sample.json")
    scenes_raw = _read_json_list(meta_dir / "scene.json")

    keyframe_records, present_sample_tokens, wanted_pose_tokens = _load_keyframe_sample_data(
        meta_dir, extracted_root
    )
    peak_rss = _sample_rss_mb(peak_rss)

    active_samples = [s for s in samples_raw if str(s["token"]) in present_sample_tokens]
    sample_to_scene = {str(s["token"]): str(s["scene_token"]) for s in active_samples}
    active_scene_tokens = set(sample_to_scene.values())

    cal_map: dict[str, dict[str, Any]] = {}
    cal_rows: list[dict[str, Any]] = []
    for cs in cal_sensors_raw:
        s_info = sensors[str(cs["sensor_token"])]
        channel = str(s_info["channel"])
        modality = str(s_info["modality"])
        if modality not in ("camera", "radar"):
            continue
        intr = cs.get("camera_intrinsic") or []
        fx = float(intr[0][0]) if len(intr) >= 3 and len(intr[0]) >= 3 else None
        fy = float(intr[1][1]) if len(intr) >= 3 and len(intr[1]) >= 3 else None
        cx = float(intr[0][2]) if len(intr) >= 3 and len(intr[0]) >= 3 else None
        cy = float(intr[1][2]) if len(intr) >= 3 and len(intr[1]) >= 3 else None
        tx, ty, tz = (float(v) for v in cs["translation"])
        qw, qx, qy, qz = (float(v) for v in cs["rotation"])
        cal_entry = {
            "calibrated_sensor_token": str(cs["token"]),
            "dataset_version": version,
            "sensor_token": str(cs["sensor_token"]),
            "channel": channel,
            "modality": modality,
            "tx": tx,
            "ty": ty,
            "tz": tz,
            "qw": qw,
            "qx": qx,
            "qy": qy,
            "qz": qz,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "intrinsic_json": json.dumps(intr) if intr else None,
        }
        cal_map[cal_entry["calibrated_sensor_token"]] = cal_entry
        cal_rows.append(cal_entry)

    pose_by_token = _load_filtered_ego_poses(meta_dir, wanted_pose_tokens)
    peak_rss = _sample_rss_mb(peak_rss)

    # Group ego poses by (scene_token, channel) for finite-difference kinematics.
    channel_pose_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_pose_tokens: set[str] = set()
    pose_meta_rows: list[dict[str, Any]] = []
    cam_records: list[dict[str, Any]] = []
    radar_records: list[dict[str, Any]] = []

    for rec in keyframe_records:
        sample_tok = rec["sample_token"]
        scene_tok = sample_to_scene.get(sample_tok)
        cal_info = cal_map.get(rec["calibrated_sensor_token"])
        if scene_tok is None or cal_info is None:
            continue
        rec["scene_token"] = scene_tok
        rec["channel"] = cal_info["channel"]
        rec["modality"] = cal_info["modality"]

        if cal_info["modality"] == "camera":
            cam_records.append(rec)
        elif cal_info["modality"] == "radar":
            radar_records.append(rec)

        ep_tok = rec["ego_pose_token"]
        if ep_tok not in seen_pose_tokens and ep_tok in pose_by_token:
            seen_pose_tokens.add(ep_tok)
            pose_row = dict(pose_by_token[ep_tok])
            pose_row["sample_token"] = sample_tok
            pose_row["scene_token"] = scene_tok
            pose_row["channel"] = cal_info["channel"]
            channel_pose_groups[(scene_tok, cal_info["channel"])].append(pose_row)
            pose_meta_rows.append(pose_row)

    kinematics_map: dict[str, tuple[float, float, float, float]] = {}
    for group_poses in channel_pose_groups.values():
        kinematics_map.update(compute_channel_kinematics(group_poses))

    scene_rows: list[dict[str, Any]] = []
    for sc in scenes_raw:
        sc_tok = str(sc["token"])
        if sc_tok not in active_scene_tokens:
            continue
        lg = logs[str(sc["log_token"])]
        # Intentionally exclude sc["description"] from runtime store!
        scene_rows.append(
            {
                "scene_token": sc_tok,
                "dataset_version": version,
                "scene_name": str(sc["name"]),
                "log_token": str(sc["log_token"]),
                "location": str(lg["location"]),
                "date_captured": str(lg["date_captured"]),
                "nbr_samples": int(sc["nbr_samples"]),
                "first_sample_token": str(sc["first_sample_token"]),
                "last_sample_token": str(sc["last_sample_token"]),
            }
        )

    sample_rows = [
        {
            "sample_token": str(s["token"]),
            "scene_token": str(s["scene_token"]),
            "dataset_version": version,
            "timestamp": int(s["timestamp"]),
            "prev_sample_token": str(s["prev"]) if s.get("prev") else None,
            "next_sample_token": str(s["next"]) if s.get("next") else None,
        }
        for s in active_samples
    ]

    ego_pose_rows = []
    for pr in pose_meta_rows:
        speed_mps, yaw_rad, yaw_rate, accel = kinematics_map.get(
            pr["ego_pose_token"], (0.0, 0.0, 0.0, 0.0)
        )
        ego_pose_rows.append(
            {
                "ego_pose_token": pr["ego_pose_token"],
                "sample_token": pr["sample_token"],
                "scene_token": pr["scene_token"],
                "dataset_version": version,
                "channel": pr["channel"],
                "timestamp": pr["timestamp"],
                "tx": pr["tx"],
                "ty": pr["ty"],
                "tz": pr["tz"],
                "qw": pr["qw"],
                "qx": pr["qx"],
                "qy": pr["qy"],
                "qz": pr["qz"],
                "speed_mps": speed_mps,
                "yaw_rad": yaw_rad,
                "yaw_rate_rad_s": yaw_rate,
                "accel_mps2": accel,
            }
        )

    conn = duckdb.connect(str(safe_db_path))
    try:
        init_runtime_schema(conn)
        conn.begin()
        try:
            _delete_version_rows(
                conn,
                (
                    "radar_points",
                    "radar_sweeps",
                    "camera_frames",
                    "ego_poses",
                    "samples",
                    "calibrated_sensors",
                    "scenes_runtime",
                ),
                version,
            )
            _bulk_insert_arrow(conn, "scenes_runtime", pa.Table.from_pylist(scene_rows))
            _bulk_insert_arrow(conn, "samples", pa.Table.from_pylist(sample_rows))
            # calibrated_sensors uses token primary key shared across versions; upsert safely.
            if cal_rows:
                cal_tbl = pa.Table.from_pylist(cal_rows)
                conn.register("__batch_cal", cal_tbl)
                try:
                    cols = ", ".join(cal_tbl.column_names)
                    conn.execute(
                        f"""
                        INSERT OR REPLACE INTO calibrated_sensors ({cols})
                        SELECT {cols} FROM __batch_cal;
                        """
                    )
                finally:
                    conn.unregister("__batch_cal")

            _bulk_insert_arrow(conn, "ego_poses", pa.Table.from_pylist(ego_pose_rows))
            del pose_by_token, pose_meta_rows, keyframe_records, samples_raw, scenes_raw
            gc.collect()

            # Stream camera frames in chunks.
            cam_count = 0
            total_cams = len(cam_records)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                for start in range(0, total_cams, chunk_size):
                    batch = cam_records[start : start + chunk_size]
                    results = list(
                        pool.map(
                            _compute_camera_row,
                            [(rec, extracted_root) for rec in batch],
                        )
                    )
                    cam_rows = [
                        {
                            "sample_data_token": rec["sample_data_token"],
                            "sample_token": rec["sample_token"],
                            "scene_token": rec["scene_token"],
                            "dataset_version": version,
                            "channel": rec["channel"],
                            "ego_pose_token": rec["ego_pose_token"],
                            "calibrated_sensor_token": rec["calibrated_sensor_token"],
                            "timestamp": rec["timestamp"],
                            "filename": rec["filename"],
                            "width": stats.width,
                            "height": stats.height,
                            "mean_luma": stats.mean_luma,
                            "glare_ratio": stats.glare_ratio,
                            "dark_pixel_ratio": stats.dark_pixel_ratio,
                            "blur_laplacian": stats.blur_laplacian,
                        }
                        for rec, stats in results
                    ]
                    _bulk_insert_arrow(conn, "camera_frames", pa.Table.from_pylist(cam_rows))
                    cam_count += len(cam_rows)
                    peak_rss = _sample_rss_mb(peak_rss)
                    if cam_count % 2048 < chunk_size or cam_count == total_cams:
                        print(
                            f"[ingest:runtime:{version}] camera_frames={cam_count}/{total_cams} "
                            f"peak_rss={peak_rss:.0f}MB",
                            file=sys.stderr,
                        )

            # Stream radar sweeps and 18-field radar points in chunks.
            sweep_count = 0
            point_count = 0
            total_radars = len(radar_records)
            for start in range(0, total_radars, chunk_size):
                batch = radar_records[start : start + chunk_size]
                sweep_rows: list[dict[str, Any]] = []
                sd_tokens_cols: list[pa.Array] = []
                pt_idx_cols: list[pa.Array] = []
                sample_tok_cols: list[pa.Array] = []
                scene_tok_cols: list[pa.Array] = []
                ver_cols: list[pa.Array] = []
                chan_cols: list[pa.Array] = []
                field_chunks: dict[str, list[np.ndarray]] = {f: [] for f in RADAR_18_FIELDS}
                elev_chunks: list[pa.Array] = []

                for rec in batch:
                    pcd_batch = adapter.read_points(extracted_root / rec["filename"])
                    n_pts = pcd_batch.num_points
                    sweep_rows.append(
                        {
                            "sample_data_token": rec["sample_data_token"],
                            "sample_token": rec["sample_token"],
                            "scene_token": rec["scene_token"],
                            "dataset_version": version,
                            "channel": rec["channel"],
                            "ego_pose_token": rec["ego_pose_token"],
                            "calibrated_sensor_token": rec["calibrated_sensor_token"],
                            "timestamp": rec["timestamp"],
                            "filename": rec["filename"],
                            "num_points": n_pts,
                            "is_4d": pcd_batch.is_4d,
                        }
                    )
                    if n_pts > 0:
                        sd_tokens_cols.append(
                            pa.array([rec["sample_data_token"]] * n_pts, type=pa.string())
                        )
                        pt_idx_cols.append(pa.array(np.arange(n_pts, dtype=np.int32)))
                        sample_tok_cols.append(
                            pa.array([rec["sample_token"]] * n_pts, type=pa.string())
                        )
                        scene_tok_cols.append(
                            pa.array([rec["scene_token"]] * n_pts, type=pa.string())
                        )
                        ver_cols.append(pa.array([version] * n_pts, type=pa.string()))
                        chan_cols.append(pa.array([rec["channel"]] * n_pts, type=pa.string()))
                        for fname in RADAR_18_FIELDS:
                            field_chunks[fname].append(pcd_batch.fields[fname])
                        if pcd_batch.elevation_deg is None:
                            elev_chunks.append(pa.nulls(n_pts, type=pa.float32()))
                        else:
                            elev_chunks.append(
                                pa.array(
                                    pcd_batch.elevation_deg.astype(np.float32),
                                    type=pa.float32(),
                                )
                            )
                        point_count += n_pts

                _bulk_insert_arrow(conn, "radar_sweeps", pa.Table.from_pylist(sweep_rows))
                sweep_count += len(sweep_rows)

                if sd_tokens_cols:
                    point_dict: dict[str, pa.Array] = {
                        "sample_data_token": pa.concat_arrays(sd_tokens_cols),
                        "point_idx": pa.concat_arrays(pt_idx_cols),
                        "sample_token": pa.concat_arrays(sample_tok_cols),
                        "scene_token": pa.concat_arrays(scene_tok_cols),
                        "dataset_version": pa.concat_arrays(ver_cols),
                        "channel": pa.concat_arrays(chan_cols),
                    }
                    for fname in RADAR_18_FIELDS:
                        merged_np = np.concatenate(field_chunks[fname])
                        point_dict[fname] = pa.array(merged_np, type=_RADAR_PA_TYPES[fname])
                    point_dict["elevation_deg"] = pa.concat_arrays(elev_chunks)
                    _bulk_insert_arrow(conn, "radar_points", pa.table(point_dict))

                peak_rss = _sample_rss_mb(peak_rss)
                if sweep_count % 2048 < chunk_size or sweep_count == total_radars:
                    print(
                        f"[ingest:runtime:{version}] radar_sweeps={sweep_count}/{total_radars} "
                        f"points={point_count} peak_rss={peak_rss:.0f}MB",
                        file=sys.stderr,
                    )

            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return RuntimeIngestCounts(
        scenes_runtime=len(scene_rows),
        samples=len(sample_rows),
        calibrated_sensors=len(cal_rows),
        ego_poses=len(ego_pose_rows),
        camera_frames=cam_count,
        radar_sweeps=sweep_count,
        radar_points=point_count,
        peak_rss_mb=round(peak_rss, 2),
    )


def ingest_eval_store(
    extracted_root: Path,
    eval_db_path: Path,
    version: str,
    chunk_size: int = 2000,
) -> EvalIngestCounts:
    """Ingest ground-truth 3D boxes and `scene.description` into `eval_db_path`."""
    eval_db_path.parent.mkdir(parents=True, exist_ok=True)
    meta_dir = extracted_root / version
    if not (meta_dir / "scene.json").is_file():
        raise FileNotFoundError(f"Missing extracted metadata in {meta_dir}")

    peak_rss = _sample_rss_mb(0.0)
    _, present_sample_tokens, _ = _load_keyframe_sample_data(meta_dir, extracted_root)
    samples_raw = _read_json_list(meta_dir / "sample.json")
    active_samples = [s for s in samples_raw if str(s["token"]) in present_sample_tokens]
    sample_to_scene = {str(s["token"]): str(s["scene_token"]) for s in active_samples}
    active_scene_tokens = set(sample_to_scene.values())

    logs = {str(lg["token"]): lg for lg in _read_json_list(meta_dir / "log.json")}
    scenes_raw = _read_json_list(meta_dir / "scene.json")
    categories = {
        str(c["token"]): str(c["name"]) for c in _read_json_list(meta_dir / "category.json")
    }
    instances = {
        str(inst["token"]): str(inst["category_token"])
        for inst in _read_json_list(meta_dir / "instance.json")
    }
    attributes = {
        str(attr["token"]): str(attr["name"])
        for attr in _read_json_list(meta_dir / "attribute.json")
    }

    eval_scene_rows: list[dict[str, Any]] = []
    for sc in scenes_raw:
        sc_tok = str(sc["token"])
        if sc_tok not in active_scene_tokens:
            continue
        lg = logs[str(sc["log_token"])]
        desc = str(sc["description"])
        desc_lower = desc.lower()
        eval_scene_rows.append(
            {
                "scene_token": sc_tok,
                "dataset_version": version,
                "scene_name": str(sc["name"]),
                "location": str(lg["location"]),
                "date_captured": str(lg["date_captured"]),
                "description": desc,
                "is_night": "night" in desc_lower,
                "is_rain": "rain" in desc_lower,
                "split": None,
            }
        )

    sa_path = _sql_literal_path(meta_dir / "sample_annotation.json")
    sample_tbl = pa.table({"token": pa.array(sorted(sample_to_scene.keys()), type=pa.string())})
    helper = _new_helper_conn()
    try:
        helper.register("__active_samples", sample_tbl)
        ann_rows = helper.execute(
            f"""
            SELECT
                sa.token,
                sa.sample_token,
                sa.instance_token,
                sa.visibility_token,
                sa.attribute_tokens,
                CAST(sa.translation[1] AS DOUBLE) AS tx,
                CAST(sa.translation[2] AS DOUBLE) AS ty,
                CAST(sa.translation[3] AS DOUBLE) AS tz,
                CAST(sa.size[1] AS DOUBLE) AS size_w,
                CAST(sa.size[2] AS DOUBLE) AS size_l,
                CAST(sa.size[3] AS DOUBLE) AS size_h,
                CAST(sa.rotation[1] AS DOUBLE) AS qw,
                CAST(sa.rotation[2] AS DOUBLE) AS qx,
                CAST(sa.rotation[3] AS DOUBLE) AS qy,
                CAST(sa.rotation[4] AS DOUBLE) AS qz,
                CAST(sa.num_lidar_pts AS INTEGER) AS num_lidar_pts,
                CAST(sa.num_radar_pts AS INTEGER) AS num_radar_pts
            FROM read_json_auto('{sa_path}', maximum_object_size=67108864) sa
            INNER JOIN __active_samples s ON sa.sample_token = s.token;
            """
        ).fetchall()
    finally:
        helper.close()

    peak_rss = _sample_rss_mb(peak_rss)

    gt_schema = pa.schema(
        [
            pa.field("annotation_token", pa.string()),
            pa.field("sample_token", pa.string()),
            pa.field("scene_token", pa.string()),
            pa.field("dataset_version", pa.string()),
            pa.field("instance_token", pa.string()),
            pa.field("category_name", pa.string()),
            pa.field("canonical_class", pa.string(), nullable=True),
            pa.field("is_exclusion_mask", pa.bool_()),
            pa.field("visibility_level", pa.int32()),
            pa.field("num_lidar_pts", pa.int32()),
            pa.field("num_radar_pts", pa.int32()),
            pa.field("tx", pa.float64()),
            pa.field("ty", pa.float64()),
            pa.field("tz", pa.float64()),
            pa.field("size_w", pa.float64()),
            pa.field("size_l", pa.float64()),
            pa.field("size_h", pa.float64()),
            pa.field("qw", pa.float64()),
            pa.field("qx", pa.float64()),
            pa.field("qy", pa.float64()),
            pa.field("qz", pa.float64()),
            pa.field("attribute_names_json", pa.string()),
        ]
    )

    eval_scene_schema = pa.schema(
        [
            pa.field("scene_token", pa.string()),
            pa.field("dataset_version", pa.string()),
            pa.field("scene_name", pa.string()),
            pa.field("location", pa.string()),
            pa.field("date_captured", pa.string()),
            pa.field("description", pa.string()),
            pa.field("is_night", pa.bool_()),
            pa.field("is_rain", pa.bool_()),
            pa.field("split", pa.string(), nullable=True),
        ]
    )

    conn = duckdb.connect(str(eval_db_path))
    try:
        init_eval_schema(conn)
        conn.begin()
        try:
            _delete_version_rows(conn, ("gt_boxes_3d", "eval_scenes"), version)
            _bulk_insert_arrow(
                conn,
                "eval_scenes",
                pa.Table.from_pylist(eval_scene_rows, schema=eval_scene_schema),
            )

            gt_count = 0
            total_anns = len(ann_rows)
            for start in range(0, total_anns, chunk_size):
                batch = ann_rows[start : start + chunk_size]
                py_rows: list[dict[str, Any]] = []
                for (
                    ann_tok,
                    sample_tok,
                    inst_tok,
                    vis_tok,
                    attr_toks,
                    tx,
                    ty,
                    tz,
                    sw,
                    sl,
                    sh,
                    qw,
                    qx,
                    qy,
                    qz,
                    num_lidar,
                    num_radar,
                ) in batch:
                    cat_tok = instances[str(inst_tok)]
                    cat_name = categories[cat_tok]
                    canonical_cls, is_excl = map_nuscenes_category(cat_name)
                    attr_names = [
                        attributes[str(t)] for t in (attr_toks or []) if str(t) in attributes
                    ]
                    py_rows.append(
                        {
                            "annotation_token": str(ann_tok),
                            "sample_token": str(sample_tok),
                            "scene_token": sample_to_scene[str(sample_tok)],
                            "dataset_version": version,
                            "instance_token": str(inst_tok),
                            "category_name": cat_name,
                            "canonical_class": canonical_cls,
                            "is_exclusion_mask": is_excl,
                            "visibility_level": int(vis_tok) if vis_tok is not None else 0,
                            "num_lidar_pts": int(num_lidar),
                            "num_radar_pts": int(num_radar),
                            "tx": float(tx),
                            "ty": float(ty),
                            "tz": float(tz),
                            "size_w": float(sw),
                            "size_l": float(sl),
                            "size_h": float(sh),
                            "qw": float(qw),
                            "qx": float(qx),
                            "qy": float(qy),
                            "qz": float(qz),
                            "attribute_names_json": json.dumps(attr_names),
                        }
                    )
                _bulk_insert_arrow(
                    conn,
                    "gt_boxes_3d",
                    pa.Table.from_pylist(py_rows, schema=gt_schema),
                )
                gt_count += len(py_rows)
                peak_rss = _sample_rss_mb(peak_rss)
                if gt_count % 20000 < chunk_size or gt_count == total_anns:
                    print(
                        f"[ingest:eval:{version}] gt_boxes_3d={gt_count}/{total_anns} "
                        f"peak_rss={peak_rss:.0f}MB",
                        file=sys.stderr,
                    )

            del ann_rows, samples_raw, scenes_raw
            gc.collect()
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    return EvalIngestCounts(
        eval_scenes=len(eval_scene_rows),
        gt_boxes_3d=gt_count,
        peak_rss_mb=round(peak_rss, 2),
    )


def ingest_dual_stores(
    extracted_root: Path,
    runtime_db_path: Path,
    eval_db_path: Path,
    version: str,
    chunk_size: int = 256,
    workers: int = 4,
) -> IngestSummary:
    """Populate physically isolated runtime and evaluation DuckDB stores."""
    rt_counts = ingest_runtime_store(
        extracted_root=extracted_root,
        runtime_db_path=runtime_db_path,
        version=version,
        chunk_size=chunk_size,
        workers=workers,
    )
    ev_counts = ingest_eval_store(
        extracted_root=extracted_root,
        eval_db_path=eval_db_path,
        version=version,
    )
    return IngestSummary(
        dataset_version=version,
        runtime=rt_counts,
        eval=ev_counts,
        peak_rss_mb=max(rt_counts.peak_rss_mb, ev_counts.peak_rss_mb),
    )
