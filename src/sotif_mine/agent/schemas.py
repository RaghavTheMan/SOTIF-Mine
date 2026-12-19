"""Strict Pydantic v2 schemas for Milestone 4 agentic triage & calibrated abstention."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from sotif_mine.retrieval.types import (
    CanonicalClassLiteral,
    ConflictTypeLiteral,
    RetrievalHit,
    SortByLiteral,
    TelemetryFilter,
)

# Locked VLM critic defaults (selected via M4 10-frame smoke benchmark).
DEFAULT_VLM_MODEL: str = "qwen2.5vl:7b"
DEFAULT_VLM_THINK: bool | None = None

AttributionLabel = Literal[
    "CAMERA_MISS_RADAR_CATCH",
    "RADAR_GHOST_CLUTTER",
    "RADAR_MISS_CAMERA_CATCH",
    "CONSISTENT_AGREEMENT",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
]

# Conflict-type-specialized physically admissible attribution label sets (M4 carry-forward).
UnmatchedRadarAttributionLabel = Literal[
    "CAMERA_MISS_RADAR_CATCH",
    "RADAR_GHOST_CLUTTER",
    "CONSISTENT_AGREEMENT",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
]

UnmatchedCameraAttributionLabel = Literal[
    "RADAR_MISS_CAMERA_CATCH",
    "CONSISTENT_AGREEMENT",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
]

CrossModalMatchAttributionLabel = Literal[
    "CONSISTENT_AGREEMENT",
    "ABSTAIN_INSUFFICIENT_EVIDENCE",
]

AbstentionReason = Literal[
    "NONE",
    "OUT_OF_CORPUS_OR_NO_EVIDENCE",
    "LOW_RETRIEVAL_CONFIDENCE",
    "LOW_VISUAL_QUALITY",
    "LOW_RADAR_QUALITY",
    "BEYOND_RELIABLE_RANGE",
    "HEAVY_OCCLUSION_OR_AMBIGUOUS",
]

QueryIntent = Literal[
    "visual_semantic",
    "kinematic_radar",
    "cross_modal_conflict",
    "unanswerable_or_out_of_corpus",
]

SuspectedObjectClass = Literal[
    "pedestrian",
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck",
    "infrastructure_or_clutter",
    "none_or_unknown",
]


class AbstentionConfig(BaseModel):
    """Thresholds governing deterministic & calibrated abstention rules."""

    model_config = ConfigDict(extra="forbid")

    max_reliable_radar_range_m: float = Field(default=50.0, gt=0.0)
    min_visual_luma: float = Field(default=12.0, ge=0.0)
    max_dark_pixel_ratio_with_low_luma: float = Field(default=0.88, ge=0.0, le=1.0)
    low_luma_with_dark_ratio: float = Field(default=18.0, ge=0.0)
    max_glare_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    min_blur_laplacian: float = Field(default=10.0, ge=0.0)
    min_critic_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    min_visual_similarity: float = Field(default=0.09, ge=-1.0, le=1.0)
    apply_visual_sim_gate_when_no_conflict_filter: bool = False


class PlannerLLMOutput(BaseModel):
    """Flat structured JSON output emitted by the Query Planner LLM."""

    model_config = ConfigDict(extra="forbid")

    query_intent: QueryIntent
    visual_query: str | None = None
    conflict_types: list[ConflictTypeLiteral] | None = None
    class_names: list[CanonicalClassLiteral] | None = None
    frame_detected_classes: list[CanonicalClassLiteral] | None = None
    channels: list[str] | None = None
    max_range_m: float | None = None
    min_range_m: float | None = None
    min_speed_comp_mps: float | None = None
    max_speed_comp_mps: float | None = None
    min_radial_vel_mps: float | None = None
    max_radial_vel_mps: float | None = None
    min_rcs: float | None = None
    max_rcs: float | None = None
    min_cluster_point_count: int | None = None
    max_valid_point_count: int | None = None
    ambig_states: list[int] | None = None
    min_mean_luma: float | None = None
    max_mean_luma: float | None = None
    min_glare_ratio: float | None = None
    max_blur_laplacian: float | None = None
    min_ego_speed_mps: float | None = None
    max_ego_speed_mps: float | None = None
    min_ego_accel_mps2: float | None = None
    max_ego_accel_mps2: float | None = None
    min_abs_yaw_rate_rad_s: float | None = None
    require_valid_radar: bool | None = None
    require_telemetry_match: bool = False
    sort_by: SortByLiteral = "salience"
    unsupported_reason: str | None = None
    reasoning: str = ""


class QueryPlan(BaseModel):
    """Validated query execution plan combining visual search and SQL telemetry filter."""

    model_config = ConfigDict(extra="forbid")

    original_query: str
    query_intent: QueryIntent
    visual_query: str | None = None
    telemetry_filter: TelemetryFilter = Field(default_factory=TelemetryFilter)
    require_telemetry_match: bool = False
    unsupported_reason: str | None = None
    reasoning: str = ""


class MeasuredRadarTelemetry(BaseModel):
    """Exact observable radar & detector conflict telemetry from runtime DuckDB."""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str
    conflict_type: ConflictTypeLiteral
    cluster_id: str | None = None
    detection_id: str | None = None
    detected_class: CanonicalClassLiteral | None = None
    det_score: float | None = None
    u_px: float
    v_px: float
    roi_xyxy: tuple[float, float, float, float]
    range_m: float | None = None
    depth_m: float | None = None
    ego_x_m: float | None = None
    ego_y_m: float | None = None
    vx_comp_mps: float | None = None
    vy_comp_mps: float | None = None
    speed_comp_mps: float | None = None
    radial_vel_mps: float | None = None
    max_rcs_dbsm: float | None = None
    mean_rcs_dbsm: float | None = None
    cluster_point_count: int | None = None
    valid_point_count: int | None = None
    invalid_point_count: int | None = None
    dominant_invalid_state: int | None = None
    dominant_ambig_state: int | None = None
    dominant_dyn_prop: int | None = None
    nearest_det_dist_px: float | None = None


class FrameQualitySignals(BaseModel):
    """Observable camera pixel statistics and ego kinematics for a frame."""

    model_config = ConfigDict(extra="forbid")

    mean_luma: float
    glare_ratio: float
    dark_pixel_ratio: float
    blur_laplacian: float
    ego_speed_mps: float
    ego_yaw_rate_rad_s: float
    ego_accel_mps2: float


class VerificationPacket(BaseModel):
    """Deterministic Geometric Verifier output packet for one candidate frame."""

    model_config = ConfigDict(extra="forbid")

    sample_data_token: str
    sample_token: str
    scene_token: str
    dataset_version: str
    channel: str
    image_width: int
    image_height: int
    raw_image_path: str
    overlay_image_path: str
    roi_crop_image_path: str
    frame_quality: FrameQualitySignals
    target_conflict: MeasuredRadarTelemetry
    nearby_conflicts: list[MeasuredRadarTelemetry] = Field(default_factory=list)
    detector_boxes_count: int = Field(ge=0)
    projected_radar_points_count: int = Field(ge=0)
    abstention_triggers: list[AbstentionReason] = Field(default_factory=list)


class CitedMeasurement(BaseModel):
    """Numeric measurements explicitly cited by the VLM critic."""

    model_config = ConfigDict(extra="forbid")

    range_m: float | None = None
    speed_comp_mps: float | None = None
    vx_comp_mps: float | None = None
    vy_comp_mps: float | None = None
    max_rcs_dbsm: float | None = None
    u_px: float | None = None
    v_px: float | None = None


class CriticAssessment(BaseModel):
    """Strict structured JSON diagnosis emitted by the VLM Critic."""

    model_config = ConfigDict(extra="forbid")

    attribution_label: AttributionLabel
    abstained: bool
    abstention_reason: AbstentionReason = "NONE"
    confidence: float = Field(ge=0.0, le=1.0)
    suspected_object_class: SuspectedObjectClass = "none_or_unknown"
    cited_telemetry: CitedMeasurement = Field(default_factory=CitedMeasurement)
    visual_evidence: str
    root_cause_summary: str
    sotif_triggering_condition: str


class UnmatchedRadarCriticAssessment(CriticAssessment):
    """Grammar-constrained critic schema for `UNMATCHED_RADAR_IN_FRUSTUM` conflicts."""

    model_config = ConfigDict(extra="forbid")

    attribution_label: UnmatchedRadarAttributionLabel


class UnmatchedCameraCriticAssessment(CriticAssessment):
    """Grammar-constrained critic schema for `UNMATCHED_CAMERA_DETECTION` conflicts."""

    model_config = ConfigDict(extra="forbid")

    attribution_label: UnmatchedCameraAttributionLabel


class CrossModalMatchCriticAssessment(CriticAssessment):
    """Grammar-constrained critic schema for `CROSS_MODAL_MATCH` pairs."""

    model_config = ConfigDict(extra="forbid")

    attribution_label: CrossModalMatchAttributionLabel


def get_critic_schema_for_conflict_type(
    conflict_type: ConflictTypeLiteral | None,
    *,
    specialize: bool = True,
) -> type[CriticAssessment]:
    """Return the Pydantic critic schema matching observable conflict physics."""
    if not specialize or conflict_type is None:
        return CriticAssessment
    if conflict_type == "UNMATCHED_RADAR_IN_FRUSTUM":
        return UnmatchedRadarCriticAssessment
    if conflict_type == "UNMATCHED_CAMERA_DETECTION":
        return UnmatchedCameraCriticAssessment
    if conflict_type == "CROSS_MODAL_MATCH":
        return CrossModalMatchCriticAssessment
    return CriticAssessment


class TriageCandidateResult(BaseModel):
    """End-to-end verified & calibrated triage result for a single candidate frame."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    retrieval_hit: RetrievalHit
    verification: VerificationPacket
    critic: CriticAssessment
    effective_label: AttributionLabel
    calibrated_abstained: bool
    calibrated_abstention_reasons: list[AbstentionReason] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)


class TriageResponse(BaseModel):
    """Full response returned by the Stage 2 agentic triage pipeline."""

    model_config = ConfigDict(extra="forbid")

    query: str
    model_id: str
    think_enabled: bool | None = None
    query_plan: QueryPlan
    abstained: bool
    abstention_reason: AbstentionReason = "NONE"
    summary: str
    retrieval_hits: list[RetrievalHit] = Field(default_factory=list)
    candidates: list[TriageCandidateResult] = Field(default_factory=list)
    total_latency_ms: float = Field(ge=0.0)
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
