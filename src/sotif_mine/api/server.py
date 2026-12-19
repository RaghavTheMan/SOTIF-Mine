"""FastAPI server exposing runtime SOTIF-Mine inspection & live S4 triage APIs."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import duckdb
import httpx
import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from sotif_mine import __version__
from sotif_mine.agent import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    AbstentionConfig,
    AgenticTriagePipeline,
)
from sotif_mine.agent.schemas import (
    CitedMeasurement,
    FrameQualitySignals,
    MeasuredRadarTelemetry,
    TriageResponse,
)
from sotif_mine.api.schemas import (
    CameraBox2D,
    CameraFovGeometry,
    FaithfulnessCheckItem,
    FaithfulnessSummary,
    FrameInspectionPayload,
    HealthResponse,
    InspectorCandidate,
    InspectorQueryResponse,
    LiveQueryRequest,
    ProjectedConflictItem,
    RadarClusterItem,
    ShowcaseCaseSummary,
)
from sotif_mine.api.showcase import ShowcaseRepository, sanitize_query_plan
from sotif_mine.config import (
    EXPERIMENTS_DIR,
    PROJECT_ROOT,
    Settings,
    assert_runtime_path_allowed,
    get_settings,
    resolve_version_paths,
)
from sotif_mine.geometry import get_geometry_backend
from sotif_mine.retrieval import RRFConfig

DEFAULT_SHOWCASE_DIR: Path = EXPERIMENTS_DIR / "m6_heldout_test"
DEFAULT_STATIC_DIR: Path = PROJECT_ROOT / "web" / "dist"
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "frozen_test.yaml"

PipelineFactory = Callable[[str], AgenticTriagePipeline]


def _quat_to_rot_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 0.0:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _compute_structured_faithfulness(
    cited: CitedMeasurement,
    measured: MeasuredRadarTelemetry,
    *,
    abstained: bool,
    range_tol_m: float = 0.2,
    vel_tol_mps: float = 0.2,
    rcs_tol_dbsm: float = 0.5,
    pixel_tol_px: float = 5.0,
) -> FaithfulnessSummary:
    """Standalone runtime check comparing VLM-cited numbers vs verified telemetry."""
    specs: list[tuple[str, float | None, float | None, float]] = [
        ("range_m", cited.range_m, measured.range_m, range_tol_m),
        ("speed_comp_mps", cited.speed_comp_mps, measured.speed_comp_mps, vel_tol_mps),
        ("vx_comp_mps", cited.vx_comp_mps, measured.vx_comp_mps, vel_tol_mps),
        ("vy_comp_mps", cited.vy_comp_mps, measured.vy_comp_mps, vel_tol_mps),
        ("max_rcs_dbsm", cited.max_rcs_dbsm, measured.max_rcs_dbsm, rcs_tol_dbsm),
        ("u_px", cited.u_px, measured.u_px, pixel_tol_px),
        ("v_px", cited.v_px, measured.v_px, pixel_tol_px),
    ]
    checks: list[FaithfulnessCheckItem] = []
    matched = 0
    mismatched = 0
    fabricated = 0
    for name, cval, mval, tol in specs:
        if cval is not None and mval is None:
            fabricated += 1
            checks.append(
                FaithfulnessCheckItem(
                    field_name=name,
                    cited_value=round(float(cval), 4),
                    measured_value=None,
                    tolerance=tol,
                    abs_error=None,
                    status="fabricated",
                )
            )
        elif cval is None and mval is None:
            checks.append(
                FaithfulnessCheckItem(
                    field_name=name,
                    cited_value=None,
                    measured_value=None,
                    tolerance=tol,
                    abs_error=None,
                    status="not_applicable",
                )
            )
        elif cval is None and mval is not None:
            checks.append(
                FaithfulnessCheckItem(
                    field_name=name,
                    cited_value=None,
                    measured_value=round(float(mval), 4),
                    tolerance=tol,
                    abs_error=None,
                    status="omitted",
                )
            )
        else:
            assert cval is not None and mval is not None
            err = abs(float(cval) - float(mval))
            if err <= tol:
                matched += 1
                st = "matched"
            else:
                mismatched += 1
                st = "mismatched"
            checks.append(
                FaithfulnessCheckItem(
                    field_name=name,
                    cited_value=round(float(cval), 4),
                    measured_value=round(float(mval), 4),
                    tolerance=tol,
                    abs_error=round(err, 4),
                    status=st,  # type: ignore[arg-type]
                )
            )

    missing_core = False
    if not abstained:
        if measured.range_m is not None and cited.range_m is None:
            missing_core = True
        elif measured.range_m is None and (cited.u_px is None or cited.v_px is None):
            missing_core = True

    denom = matched + mismatched + fabricated
    score = (float(matched) / float(denom)) if denom > 0 else (1.0 if abstained else 0.0)
    passed = (mismatched == 0) and (fabricated == 0) and (not missing_core)
    return FaithfulnessSummary(
        passed=passed,
        score=round(score, 4),
        matched_count=matched,
        mismatched_count=mismatched,
        fabricated_count=fabricated,
        missing_core_citation=missing_core,
        structured_checks=checks,
    )


def _load_runtime_yaml_configs(
    config_path: Path | None,
) -> tuple[RRFConfig, AbstentionConfig, dict[str, float]]:
    rrf_cfg = RRFConfig()
    abs_cfg = AbstentionConfig()
    tols = {
        "range_tol_m": 0.2,
        "vel_tol_mps": 0.2,
        "rcs_tol_dbsm": 0.5,
        "pixel_tol_px": 5.0,
    }
    if config_path is None or not config_path.is_file():
        return rrf_cfg, abs_cfg, tols
    safe_path = assert_runtime_path_allowed(config_path)
    data = yaml.safe_load(safe_path.read_text(encoding="utf-8")) or {}
    if isinstance(data.get("rrf"), dict):
        rrf_cfg = RRFConfig(**data["rrf"])
    if isinstance(data.get("abstention"), dict):
        abs_cfg = AbstentionConfig(**data["abstention"])
    ft = data.get("faithfulness_tolerances")
    if isinstance(ft, dict):
        tols["range_tol_m"] = float(ft.get("range_tol_m", tols["range_tol_m"]))
        tols["vel_tol_mps"] = float(ft.get("velocity_tol_mps", tols["vel_tol_mps"]))
        tols["rcs_tol_dbsm"] = float(ft.get("rcs_tol_dbsm", tols["rcs_tol_dbsm"]))
        tols["pixel_tol_px"] = float(ft.get("pixel_tol_px", tols["pixel_tol_px"]))
    return rrf_cfg, abs_cfg, tols


def _lookup_channels(runtime_db_path: Path, tokens: list[str]) -> dict[str, str]:
    if not tokens or not runtime_db_path.is_file():
        return {}
    db = assert_runtime_path_allowed(runtime_db_path)
    conn = duckdb.connect(str(db), read_only=True)
    try:
        placeholders = ", ".join(["?"] * len(tokens))
        rows = conn.execute(
            f"SELECT sample_data_token, channel FROM camera_frames "
            f"WHERE sample_data_token IN ({placeholders});",
            tokens,
        ).fetchall()
        return {str(r[0]): str(r[1]) for r in rows}
    finally:
        conn.close()


def _resolve_raw_image_file(
    runtime_db_path: Path,
    extracted_root: Path,
    dataset_version: str,
    sample_data_token: str,
) -> Path:
    db = assert_runtime_path_allowed(runtime_db_path)
    root = assert_runtime_path_allowed(extracted_root)
    if not db.is_file():
        raise FileNotFoundError(f"Runtime database not found: {db}")
    conn = duckdb.connect(str(db), read_only=True)
    try:
        row = conn.execute(
            "SELECT filename FROM camera_frames WHERE sample_data_token = ?;",
            [sample_data_token],
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        raise KeyError(f"Unknown sample_data_token: {sample_data_token}")
    filename = str(row[0])
    candidates = [root / dataset_version / filename, root / filename]
    for cand in candidates:
        resolved = assert_runtime_path_allowed(cand)
        if root != resolved and root not in resolved.parents:
            raise PermissionError("Resolved image path escaped extracted_root.")
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        f"Image file missing for {dataset_version}/{sample_data_token} ({filename})"
    )


def load_frame_inspection(
    runtime_db_path: Path,
    dataset_version: str,
    sample_data_token: str,
    *,
    selected_conflict_id: str | None = None,
    det_score_threshold: float = 0.45,
) -> FrameInspectionPayload:
    """Hydrate synchronized camera, FOV, cluster, and conflict data from runtime DuckDB."""
    db = assert_runtime_path_allowed(runtime_db_path)
    if not db.is_file():
        raise FileNotFoundError(f"Runtime database not found: {db}")

    conn = duckdb.connect(str(db), read_only=True)
    try:
        row = conn.execute(
            """
            SELECT
                cf.sample_data_token, cf.sample_token, cf.scene_token,
                sr.scene_name, sr.location, cf.dataset_version,
                cf.channel, cf.timestamp, cf.width, cf.height,
                cf.mean_luma, cf.glare_ratio, cf.dark_pixel_ratio, cf.blur_laplacian,
                ep.speed_mps, ep.yaw_rate_rad_s, ep.accel_mps2,
                cs.tx, cs.ty, cs.tz, cs.qw, cs.qx, cs.qy, cs.qz,
                cs.fx, cs.fy, cs.cx, cs.cy
            FROM camera_frames cf
            JOIN ego_poses ep ON ep.ego_pose_token = cf.ego_pose_token
            JOIN scenes_runtime sr ON sr.scene_token = cf.scene_token
            JOIN calibrated_sensors cs ON cs.calibrated_sensor_token = cf.calibrated_sensor_token
            WHERE cf.sample_data_token = ?;
            """,
            [sample_data_token],
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown sample_data_token: {sample_data_token}")

        det_rows = conn.execute(
            """
            SELECT detection_id, class_name, score, x1, y1, x2, y2
            FROM detector_boxes_2d
            WHERE sample_data_token = ?
              AND class_name IS NOT NULL
              AND score >= ?
            ORDER BY score DESC, detection_id;
            """,
            [sample_data_token, float(det_score_threshold)],
        ).fetchall()

        cluster_rows = conn.execute(
            """
            SELECT
                cluster_id, radar_channel,
                u_center, v_center, u_min, v_min, u_max, v_max,
                depth_m, range_m, ego_x, ego_y, ego_z,
                vx_comp_ego, vy_comp_ego, speed_comp_mps, radial_vel_mps,
                mean_rcs, max_rcs,
                cluster_point_count, valid_point_count, invalid_point_count,
                dominant_dyn_prop, dominant_invalid_state, dominant_ambig_state
            FROM radar_clusters
            WHERE sample_data_token = ?
            ORDER BY cluster_id;
            """,
            [sample_data_token],
        ).fetchall()

        conflict_rows = conn.execute(
            """
            SELECT
                conflict_id, conflict_type, cluster_id, detection_id,
                class_name, det_score, u, v, roi_x1, roi_y1, roi_x2, roi_y2,
                range_m, depth_m, ego_x, ego_y, vx_comp_ego, vy_comp_ego,
                speed_comp_mps, radial_vel_mps, max_rcs, mean_rcs,
                cluster_point_count, valid_point_count, invalid_point_count,
                dominant_invalid_state, dominant_ambig_state, dominant_dyn_prop,
                nearest_det_dist_px
            FROM projected_conflicts
            WHERE sample_data_token = ?
            ORDER BY conflict_id;
            """,
            [sample_data_token],
        ).fetchall()
    finally:
        conn.close()

    width = int(row[8])
    height = int(row[9])
    cam_tx, cam_ty = float(row[17]), float(row[18])
    rot_cam_to_ego = _quat_to_rot_matrix(
        float(row[20]), float(row[21]), float(row[22]), float(row[23])
    )
    fx = float(row[24]) if row[24] is not None and float(row[24]) > 0.0 else float(width)
    fy = float(row[25]) if row[25] is not None and float(row[25]) > 0.0 else float(width)
    cx = float(row[26]) if row[26] is not None else width * 0.5
    cy = float(row[27]) if row[27] is not None else height * 0.5

    boresight_ego = rot_cam_to_ego @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    boresight_yaw = math.atan2(float(boresight_ego[1]), float(boresight_ego[0]))
    left_ray_ego = rot_cam_to_ego @ np.array([-cx / fx, 0.0, 1.0], dtype=np.float64)
    right_ray_ego = rot_cam_to_ego @ np.array([(width - cx) / fx, 0.0, 1.0], dtype=np.float64)
    left_yaw = math.atan2(float(left_ray_ego[1]), float(left_ray_ego[0]))
    right_yaw = math.atan2(float(right_ray_ego[1]), float(right_ray_ego[0]))
    hfov_rad = 2.0 * math.atan2(width * 0.5, fx)

    camera_fov = CameraFovGeometry(
        channel=str(row[6]),
        tx=round(cam_tx, 4),
        ty=round(cam_ty, 4),
        boresight_x=round(float(boresight_ego[0]), 6),
        boresight_y=round(float(boresight_ego[1]), 6),
        boresight_yaw_rad=round(boresight_yaw, 6),
        hfov_rad=round(hfov_rad, 6),
        left_edge_yaw_rad=round(left_yaw, 6),
        right_edge_yaw_rad=round(right_yaw, 6),
    )

    cluster_to_conflict: dict[str, str] = {}
    conflicts: list[ProjectedConflictItem] = []
    for cr in conflict_rows:
        cid = str(cr[0])
        cl_id = str(cr[2]) if cr[2] is not None else None
        if cl_id is not None:
            cluster_to_conflict[cl_id] = cid
        u_px = float(cr[6])
        v_px = float(cr[7])
        ray_cam = np.array([(u_px - cx) / fx, (v_px - cy) / fy, 1.0], dtype=np.float64)
        ray_ego = rot_cam_to_ego @ ray_cam
        bearing = math.atan2(float(ray_ego[1]), float(ray_ego[0]))
        conflicts.append(
            ProjectedConflictItem(
                conflict_id=cid,
                conflict_type=cr[1],
                cluster_id=cl_id,
                detection_id=str(cr[3]) if cr[3] is not None else None,
                class_name=cr[4],
                det_score=float(cr[5]) if cr[5] is not None else None,
                u=u_px,
                v=v_px,
                roi_x1=float(cr[8]),
                roi_y1=float(cr[9]),
                roi_x2=float(cr[10]),
                roi_y2=float(cr[11]),
                range_m=float(cr[12]) if cr[12] is not None else None,
                depth_m=float(cr[13]) if cr[13] is not None else None,
                ego_x=float(cr[14]) if cr[14] is not None else None,
                ego_y=float(cr[15]) if cr[15] is not None else None,
                vx_comp_ego=float(cr[16]) if cr[16] is not None else None,
                vy_comp_ego=float(cr[17]) if cr[17] is not None else None,
                speed_comp_mps=float(cr[18]) if cr[18] is not None else None,
                radial_vel_mps=float(cr[19]) if cr[19] is not None else None,
                max_rcs=float(cr[20]) if cr[20] is not None else None,
                mean_rcs=float(cr[21]) if cr[21] is not None else None,
                cluster_point_count=int(cr[22]) if cr[22] is not None else None,
                valid_point_count=int(cr[23]) if cr[23] is not None else None,
                invalid_point_count=int(cr[24]) if cr[24] is not None else None,
                dominant_invalid_state=int(cr[25]) if cr[25] is not None else None,
                dominant_ambig_state=int(cr[26]) if cr[26] is not None else None,
                dominant_dyn_prop=int(cr[27]) if cr[27] is not None else None,
                nearest_det_dist_px=float(cr[28]) if cr[28] is not None else None,
                bearing_rad_ego=round(bearing, 6),
            )
        )

    clusters: list[RadarClusterItem] = [
        RadarClusterItem(
            cluster_id=str(cl[0]),
            radar_channel=str(cl[1]),
            u_center=float(cl[2]),
            v_center=float(cl[3]),
            u_min=float(cl[4]),
            v_min=float(cl[5]),
            u_max=float(cl[6]),
            v_max=float(cl[7]),
            depth_m=float(cl[8]),
            range_m=float(cl[9]),
            ego_x=float(cl[10]),
            ego_y=float(cl[11]),
            ego_z=float(cl[12]),
            vx_comp_ego=float(cl[13]),
            vy_comp_ego=float(cl[14]),
            speed_comp_mps=float(cl[15]),
            radial_vel_mps=float(cl[16]),
            mean_rcs=float(cl[17]),
            max_rcs=float(cl[18]),
            cluster_point_count=int(cl[19]),
            valid_point_count=int(cl[20]),
            invalid_point_count=int(cl[21]),
            dominant_dyn_prop=int(cl[22]),
            dominant_invalid_state=int(cl[23]),
            dominant_ambig_state=int(cl[24]),
            linked_conflict_id=cluster_to_conflict.get(str(cl[0])),
        )
        for cl in cluster_rows
    ]

    det_boxes: list[CameraBox2D] = [
        CameraBox2D(
            detection_id=str(d[0]),
            class_name=d[1],
            score=float(d[2]),
            x1=float(d[3]),
            y1=float(d[4]),
            x2=float(d[5]),
            y2=float(d[6]),
        )
        for d in det_rows
    ]

    fq = FrameQualitySignals(
        mean_luma=float(row[10]),
        glare_ratio=float(row[11]),
        dark_pixel_ratio=float(row[12]),
        blur_laplacian=float(row[13]),
        ego_speed_mps=float(row[14]),
        ego_yaw_rate_rad_s=float(row[15]),
        ego_accel_mps2=float(row[16]),
    )

    chosen_cf = selected_conflict_id
    if chosen_cf is None and conflicts:
        non_match = [c for c in conflicts if c.conflict_type != "CROSS_MODAL_MATCH"]
        chosen_cf = non_match[0].conflict_id if non_match else conflicts[0].conflict_id

    return FrameInspectionPayload(
        sample_data_token=str(row[0]),
        sample_token=str(row[1]),
        scene_token=str(row[2]),
        scene_name=str(row[3]),
        location=str(row[4]),
        dataset_version=str(row[5]),
        channel=str(row[6]),
        timestamp=int(row[7]),
        image_width=width,
        image_height=height,
        raw_image_url=f"/api/frames/{dataset_version}/{sample_data_token}/image",
        frame_quality=fq,
        camera_fov=camera_fov,
        detector_boxes=det_boxes,
        radar_clusters=clusters,
        projected_conflicts=conflicts,
        selected_conflict_id=chosen_cf,
    )


def _discover_available_versions(settings: Settings) -> list[str]:
    versions: list[str] = []
    for candidate in ("v1.0-trainval", "v1.0-mini"):
        paths = resolve_version_paths(candidate, settings)
        if paths.runtime_db_path.is_file():
            versions.append(candidate)
    return versions


def _check_ollama_reachable(ollama_url: str) -> bool:
    try:
        resp = httpx.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=1.5)
        return resp.status_code == 200 and "models" in resp.json()
    except Exception:  # noqa: BLE001
        return False


def create_app(
    *,
    default_version: str | None = None,
    model: str = DEFAULT_VLM_MODEL,
    think: bool | None = DEFAULT_VLM_THINK,
    config_path: Path | None = DEFAULT_CONFIG_PATH,
    showcase_dir: Path | None = DEFAULT_SHOWCASE_DIR,
    static_dir: Path | None = DEFAULT_STATIC_DIR,
    settings: Settings | None = None,
    pipeline_factory: PipelineFactory | None = None,
) -> FastAPI:
    """Create the single-process SOTIF-Mine FastAPI app with static SPA serving."""
    cfg = settings if settings is not None else get_settings()
    available_versions = _discover_available_versions(cfg)
    resolved_default = default_version or (
        "v1.0-trainval"
        if "v1.0-trainval" in available_versions
        else (available_versions[0] if available_versions else "v1.0-mini")
    )

    rrf_cfg, abs_cfg, faith_tols = _load_runtime_yaml_configs(config_path)
    geom_backend = get_geometry_backend(prefer_cpp=True)

    sc_dir = showcase_dir if showcase_dir is not None else DEFAULT_SHOWCASE_DIR
    showcase_repo = ShowcaseRepository(
        sc_dir,
        dataset_version="v1.0-trainval"
        if "v1.0-trainval" in available_versions
        else resolved_default,
        model_id=model,
    )

    pipeline_cache: dict[str, AgenticTriagePipeline] = {}

    def _get_pipeline(version: str) -> AgenticTriagePipeline:
        if version not in pipeline_cache:
            if pipeline_factory is not None:
                pipeline_cache[version] = pipeline_factory(version)
            else:
                paths = resolve_version_paths(version, cfg)
                if not paths.runtime_db_path.is_file():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Runtime store not found for dataset version {version!r}.",
                    )
                pipeline_cache[version] = AgenticTriagePipeline(
                    runtime_db_path=paths.runtime_db_path,
                    lance_dir=paths.lance_dir,
                    extracted_root=paths.extracted_root,
                    verifier_cache_dir=paths.verifier_cache_dir,
                    model=model,
                    think=think,
                    ollama_base_url=cfg.ollama_base_url,
                    abstention_config=abs_cfg,
                    rrf_config=rrf_cfg,
                )
        return pipeline_cache[version]

    static_root = static_dir.resolve() if static_dir is not None else None
    index_html = (static_root / "index.html") if static_root is not None else None
    static_built = bool(index_html is not None and index_html.is_file())

    app = FastAPI(
        title="SOTIF-Mine Inspector API",
        version=__version__,
        description=(
            "Runtime-isolated FastAPI backend serving synchronized Camera/Radar/BEV triage."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            sotif_mine_version=__version__,
            default_version=resolved_default,
            available_versions=available_versions,
            geometry_backend=geom_backend.backend_name,
            ollama_reachable=_check_ollama_reachable(cfg.ollama_base_url),
            ollama_url=cfg.ollama_base_url,
            vlm_model=model,
            showcase_count=showcase_repo.count(),
            static_ui_built=static_built,
        )

    @app.get("/api/showcase", response_model=list[ShowcaseCaseSummary])
    def list_showcase() -> list[ShowcaseCaseSummary]:
        paths = resolve_version_paths(showcase_repo.dataset_version, cfg)
        lookup = _lookup_channels(paths.runtime_db_path, showcase_repo.primary_tokens())
        return showcase_repo.list_summaries(channel_lookup=lookup)

    @app.get("/api/showcase/{case_id}", response_model=InspectorQueryResponse)
    def get_showcase_case(case_id: str) -> InspectorQueryResponse:
        raw = showcase_repo.get_case(case_id)
        if raw is None:
            raise HTTPException(status_code=404, detail=f"Showcase case {case_id!r} not found.")
        version = str(raw["dataset_version"])
        paths = resolve_version_paths(version, cfg)

        hydrated: list[InspectorCandidate] = []
        for rc in raw["candidates"]:
            try:
                frame = load_frame_inspection(
                    paths.runtime_db_path,
                    version,
                    rc["sample_data_token"],
                    selected_conflict_id=rc["conflict_id"],
                )
            except (FileNotFoundError, KeyError) as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            hydrated.append(
                InspectorCandidate(
                    rank=rc["rank"],
                    sample_data_token=rc["sample_data_token"],
                    scene_token=rc["scene_token"],
                    conflict_id=rc["conflict_id"],
                    conflict_type=rc["conflict_type"],  # type: ignore[arg-type]
                    raw_label=rc["raw_label"],  # type: ignore[arg-type]
                    effective_label=rc["effective_label"],  # type: ignore[arg-type]
                    calibrated_abstained=rc["calibrated_abstained"],
                    calibrated_abstention_reasons=rc["calibrated_abstention_reasons"],
                    confidence=rc["confidence"],
                    suspected_object_class=rc["suspected_object_class"],  # type: ignore[arg-type]
                    cited_telemetry=CitedMeasurement(**rc["cited_telemetry"]),
                    visual_evidence=rc["visual_evidence"],
                    root_cause_summary=rc["root_cause_summary"],
                    sotif_triggering_condition=rc["sotif_triggering_condition"],
                    faithfulness=rc["faithfulness"],
                    latency_ms=rc["latency_ms"],
                    frame=frame,
                )
            )

        return InspectorQueryResponse(
            source="precomputed_heldout_test",
            case_id=raw["case_id"],
            dataset_version=version,
            query=raw["query"],
            regime=raw["regime"],
            model_id=raw["model_id"],
            abstained=raw["abstained"],
            abstention_reason=raw["abstention_reason"],
            summary=raw["summary"],
            query_plan=raw["query_plan"],
            candidates=hydrated,
            stage_latencies_ms=raw["stage_latencies_ms"],
            total_latency_ms=raw["total_latency_ms"],
        )

    @app.get(
        "/api/frames/{version}/{sample_data_token}",
        response_model=FrameInspectionPayload,
    )
    def get_frame(
        version: str,
        sample_data_token: str,
        selected_conflict_id: str | None = Query(default=None),
    ) -> FrameInspectionPayload:
        try:
            paths = resolve_version_paths(version, cfg)
            return load_frame_inspection(
                paths.runtime_db_path,
                version,
                sample_data_token,
                selected_conflict_id=selected_conflict_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/frames/{version}/{sample_data_token}/image")
    def get_frame_image(version: str, sample_data_token: str) -> FileResponse:
        try:
            paths = resolve_version_paths(version, cfg)
            img_path = _resolve_raw_image_file(
                paths.runtime_db_path,
                paths.extracted_root,
                version,
                sample_data_token,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return FileResponse(path=str(img_path), media_type="image/jpeg")

    @app.post("/api/query", response_model=InspectorQueryResponse)
    async def run_live_query(req: LiveQueryRequest) -> InspectorQueryResponse:
        version = req.version or resolved_default
        try:
            paths = resolve_version_paths(version, cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pipeline = _get_pipeline(version)
        try:
            triage_resp: TriageResponse = await run_in_threadpool(
                lambda: pipeline.run(
                    req.query.strip(),
                    dataset_version=version,
                    top_k=req.top_k,
                    verify_top_n=req.verify_k,
                    keep_alive=req.keep_alive,
                )
            )
        except (httpx.ConnectError, httpx.TimeoutException, ConnectionError) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Local Ollama service unreachable at {cfg.ollama_base_url}: {exc}",
            ) from exc

        hydrated: list[InspectorCandidate] = []
        for cand in triage_resp.candidates:
            tc = cand.verification.target_conflict
            frame = load_frame_inspection(
                paths.runtime_db_path,
                version,
                cand.verification.sample_data_token,
                selected_conflict_id=tc.conflict_id,
            )
            faith = _compute_structured_faithfulness(
                cand.critic.cited_telemetry,
                tc,
                abstained=cand.calibrated_abstained,
                range_tol_m=faith_tols["range_tol_m"],
                vel_tol_mps=faith_tols["vel_tol_mps"],
                rcs_tol_dbsm=faith_tols["rcs_tol_dbsm"],
                pixel_tol_px=faith_tols["pixel_tol_px"],
            )
            hydrated.append(
                InspectorCandidate(
                    rank=cand.rank,
                    sample_data_token=cand.verification.sample_data_token,
                    scene_token=cand.verification.scene_token,
                    conflict_id=tc.conflict_id,
                    conflict_type=tc.conflict_type,
                    raw_label=cand.critic.attribution_label,
                    effective_label=cand.effective_label,
                    calibrated_abstained=cand.calibrated_abstained,
                    calibrated_abstention_reasons=cand.calibrated_abstention_reasons,
                    confidence=cand.critic.confidence,
                    suspected_object_class=cand.critic.suspected_object_class,
                    cited_telemetry=cand.critic.cited_telemetry,
                    visual_evidence=cand.critic.visual_evidence,
                    root_cause_summary=cand.critic.root_cause_summary,
                    sotif_triggering_condition=cand.critic.sotif_triggering_condition,
                    faithfulness=faith,
                    latency_ms=cand.latency_ms,
                    frame=frame,
                )
            )

        clean_plan = sanitize_query_plan(triage_resp.query_plan.model_dump())
        return InspectorQueryResponse(
            source="live_s4",
            case_id=None,
            dataset_version=version,
            query=triage_resp.query,
            regime=triage_resp.query_plan.query_intent,
            model_id=triage_resp.model_id,
            abstained=triage_resp.abstained,
            abstention_reason=triage_resp.abstention_reason,
            summary=triage_resp.summary,
            query_plan=clean_plan,
            candidates=hydrated,
            stage_latencies_ms=triage_resp.stage_latencies_ms,
            total_latency_ms=triage_resp.total_latency_ms,
        )

    if static_built and static_root is not None and index_html is not None:
        assets_dir = static_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(str(index_html))

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found.")
            candidate_file = (static_root / full_path).resolve()
            if (
                static_root in candidate_file.parents
                and candidate_file.is_file()
            ):
                return FileResponse(str(candidate_file))
            return FileResponse(str(index_html))

    return app
