"""Strict Pydantic v2 schemas for the SOTIF-Mine FastAPI inspector backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from sotif_mine.agent.schemas import (
    AbstentionReason,
    AttributionLabel,
    CitedMeasurement,
    FrameQualitySignals,
    SuspectedObjectClass,
)
from sotif_mine.retrieval.types import CanonicalClassLiteral, ConflictTypeLiteral


class HealthResponse(BaseModel):
    """Service health, active datasets, geometry backend, and Ollama status."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    sotif_mine_version: str
    default_version: str
    available_versions: list[str]
    geometry_backend: str
    ollama_reachable: bool
    ollama_url: str
    vlm_model: str
    showcase_count: int
    static_ui_built: bool


class CameraBox2D(BaseModel):
    """2D camera detector bounding box in native image pixels."""

    model_config = ConfigDict(extra="forbid")

    detection_id: str
    class_name: CanonicalClassLiteral
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


class RadarClusterItem(BaseModel):
    """Projected radar cluster in both image and ego-frame BEV coordinates."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str
    radar_channel: str
    u_center: float
    v_center: float
    u_min: float
    v_min: float
    u_max: float
    v_max: float
    depth_m: float
    range_m: float
    ego_x: float
    ego_y: float
    ego_z: float
    vx_comp_ego: float
    vy_comp_ego: float
    speed_comp_mps: float
    radial_vel_mps: float
    mean_rcs: float
    max_rcs: float
    cluster_point_count: int
    valid_point_count: int
    invalid_point_count: int
    dominant_dyn_prop: int
    dominant_invalid_state: int
    dominant_ambig_state: int
    linked_conflict_id: str | None = None


class ProjectedConflictItem(BaseModel):
    """Observable cross-modal conflict row with deterministic BEV bearing angle."""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    conflict_type: ConflictTypeLiteral
    cluster_id: str | None = None
    detection_id: str | None = None
    class_name: CanonicalClassLiteral | None = None
    det_score: float | None = None
    u: float
    v: float
    roi_x1: float
    roi_y1: float
    roi_x2: float
    roi_y2: float
    range_m: float | None = None
    depth_m: float | None = None
    ego_x: float | None = None
    ego_y: float | None = None
    vx_comp_ego: float | None = None
    vy_comp_ego: float | None = None
    speed_comp_mps: float | None = None
    radial_vel_mps: float | None = None
    max_rcs: float | None = None
    mean_rcs: float | None = None
    cluster_point_count: int | None = None
    valid_point_count: int | None = None
    invalid_point_count: int | None = None
    dominant_invalid_state: int | None = None
    dominant_ambig_state: int | None = None
    dominant_dyn_prop: int | None = None
    nearest_det_dist_px: float | None = None
    bearing_rad_ego: float


class CameraFovGeometry(BaseModel):
    """Exact ego-frame camera horizontal FOV wedge derived from calibration."""

    model_config = ConfigDict(extra="forbid")

    channel: str
    tx: float
    ty: float
    boresight_x: float
    boresight_y: float
    boresight_yaw_rad: float
    hfov_rad: float
    left_edge_yaw_rad: float
    right_edge_yaw_rad: float


class FrameInspectionPayload(BaseModel):
    """Synchronized camera, radar BEV, quality, and conflict payload for one frame."""

    model_config = ConfigDict(extra="forbid")

    sample_data_token: str
    sample_token: str
    scene_token: str
    scene_name: str
    location: str
    dataset_version: str
    channel: str
    timestamp: int
    image_width: int
    image_height: int
    raw_image_url: str
    frame_quality: FrameQualitySignals
    camera_fov: CameraFovGeometry
    detector_boxes: list[CameraBox2D] = Field(default_factory=list)
    radar_clusters: list[RadarClusterItem] = Field(default_factory=list)
    projected_conflicts: list[ProjectedConflictItem] = Field(default_factory=list)
    selected_conflict_id: str | None = None


class FaithfulnessCheckItem(BaseModel):
    """Single deterministic numeric comparison between cited and measured telemetry."""

    model_config = ConfigDict(extra="forbid")

    field_name: str
    cited_value: float | None = None
    measured_value: float | None = None
    tolerance: float
    abs_error: float | None = None
    status: Literal["matched", "mismatched", "fabricated", "omitted", "not_applicable"]


class FaithfulnessSummary(BaseModel):
    """Structured numeric faithfulness summary for one triage candidate."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    score: float
    matched_count: int
    mismatched_count: int
    fabricated_count: int
    missing_core_citation: bool
    structured_checks: list[FaithfulnessCheckItem] = Field(default_factory=list)


class InspectorCandidate(BaseModel):
    """Hydrated triage candidate combining agent trace with live runtime frame data."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    sample_data_token: str
    scene_token: str
    conflict_id: str
    conflict_type: ConflictTypeLiteral
    raw_label: AttributionLabel
    effective_label: AttributionLabel
    calibrated_abstained: bool
    calibrated_abstention_reasons: list[AbstentionReason] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    suspected_object_class: SuspectedObjectClass = "none_or_unknown"
    cited_telemetry: CitedMeasurement = Field(default_factory=CitedMeasurement)
    visual_evidence: str = ""
    root_cause_summary: str = ""
    sotif_triggering_condition: str = ""
    faithfulness: FaithfulnessSummary | None = None
    latency_ms: float = 0.0
    frame: FrameInspectionPayload


class ShowcaseCaseSummary(BaseModel):
    """Compact summary entry for the instant precomputed showcase selector."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    title: str
    badge_label: str
    category: Literal[
        "camera_miss",
        "radar_ghost",
        "radar_miss",
        "consistent_agreement",
        "abstain",
    ]
    regime: str
    query_text: str
    abstained: bool
    abstention_reason: AbstentionReason
    candidate_count: int
    primary_channel: str | None = None
    primary_conflict_id: str | None = None
    total_latency_ms: float = 0.0


class InspectorQueryResponse(BaseModel):
    """Unified response shape for both precomputed showcase and live S4 queries."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["precomputed_heldout_test", "live_s4"]
    case_id: str | None = None
    dataset_version: str
    query: str
    regime: str | None = None
    model_id: str
    abstained: bool
    abstention_reason: AbstentionReason = "NONE"
    summary: str
    query_plan: dict[str, Any] | None = None
    candidates: list[InspectorCandidate] = Field(default_factory=list)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    total_latency_ms: float = 0.0


class LiveQueryRequest(BaseModel):
    """Request body for live S4 agentic triage through FastAPI."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=500)
    version: str | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    verify_k: int = Field(default=3, ge=1, le=5)
    keep_alive: str | int = "5m"
