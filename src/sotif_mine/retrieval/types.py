"""Shared Pydantic schemas for Milestone 3 retrieval and hybrid RRF fusion."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ConflictTypeLiteral = Literal[
    "UNMATCHED_RADAR_IN_FRUSTUM",
    "UNMATCHED_CAMERA_DETECTION",
    "CROSS_MODAL_MATCH",
]
CanonicalClassLiteral = Literal[
    "pedestrian",
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck",
]
SortByLiteral = Literal[
    "salience",
    "closest_range",
    "highest_speed",
    "highest_rcs",
    "lowest_rcs",
    "darkest",
    "highest_glare",
    "highest_ego_speed",
    "hardest_braking",
]
RetrievalModeLiteral = Literal[
    "visual_frame",
    "visual_roi",
    "visual_combined",
    "sql_telemetry",
    "hybrid_rrf",
]


class TelemetryFilter(BaseModel):
    """Observable runtime SQL filter constraints (zero GT or human caption fields)."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str | None = None
    allowed_scene_tokens: list[str] | None = None
    channels: list[str] | None = None

    # Observable camera pixel statistics (camera_frames)
    min_mean_luma: float | None = None
    max_mean_luma: float | None = None
    min_dark_pixel_ratio: float | None = None
    max_dark_pixel_ratio: float | None = None
    min_glare_ratio: float | None = None
    max_glare_ratio: float | None = None
    min_blur_laplacian: float | None = None
    max_blur_laplacian: float | None = None

    # Observable ego kinematics (ego_poses)
    min_ego_speed_mps: float | None = None
    max_ego_speed_mps: float | None = None
    min_abs_yaw_rate_rad_s: float | None = None
    min_ego_accel_mps2: float | None = None
    max_ego_accel_mps2: float | None = None

    # Observable conflict & radar telemetry (projected_conflicts / detector_boxes_2d)
    conflict_types: list[ConflictTypeLiteral] | None = None
    class_names: list[CanonicalClassLiteral] | None = None
    frame_detected_classes: list[CanonicalClassLiteral] | None = None
    min_frame_det_score: float = Field(default=0.45, ge=0.0, le=1.0)
    min_range_m: float | None = None
    max_range_m: float | None = None
    min_speed_comp_mps: float | None = None
    max_speed_comp_mps: float | None = None
    min_radial_vel_mps: float | None = None
    max_radial_vel_mps: float | None = None
    min_rcs: float | None = None
    max_rcs: float | None = None
    min_det_score: float | None = None
    max_det_score: float | None = None
    min_cluster_point_count: int | None = None
    max_valid_point_count: int | None = None
    require_valid_radar: bool | None = None
    ambig_states: list[int] | None = None
    dyn_props: list[int] | None = None
    min_nearest_det_dist_px: float | None = None

    sort_by: SortByLiteral = "salience"

    def has_conflict_constraints(self) -> bool:
        """Return True if any conflict/radar-specific constraint is active."""
        return any(
            val is not None
            for val in (
                self.conflict_types,
                self.class_names,
                self.min_range_m,
                self.max_range_m,
                self.min_speed_comp_mps,
                self.max_speed_comp_mps,
                self.min_radial_vel_mps,
                self.max_radial_vel_mps,
                self.min_rcs,
                self.max_rcs,
                self.min_det_score,
                self.max_det_score,
                self.min_cluster_point_count,
                self.max_valid_point_count,
                self.require_valid_radar,
                self.ambig_states,
                self.dyn_props,
                self.min_nearest_det_dist_px,
            )
        )

    def has_any_constraints(self) -> bool:
        """Return True if any frame, ego, detector, or conflict constraint is active."""
        return self.has_conflict_constraints() or any(
            val is not None
            for val in (
                self.channels,
                self.min_mean_luma,
                self.max_mean_luma,
                self.min_dark_pixel_ratio,
                self.max_dark_pixel_ratio,
                self.min_glare_ratio,
                self.max_glare_ratio,
                self.min_blur_laplacian,
                self.max_blur_laplacian,
                self.min_ego_speed_mps,
                self.max_ego_speed_mps,
                self.min_abs_yaw_rate_rad_s,
                self.min_ego_accel_mps2,
                self.max_ego_accel_mps2,
                self.frame_detected_classes,
            )
        )


class RRFConfig(BaseModel):
    """Reciprocal Rank Fusion (RRF) configuration."""

    model_config = ConfigDict(extra="forbid")

    rrf_k: int = Field(default=60, ge=1)
    weight_frame_visual: float = Field(default=1.0, ge=0.0)
    weight_roi_visual: float = Field(default=0.75, ge=0.0)
    weight_telemetry_sql: float = Field(default=1.25, ge=0.0)
    candidate_pool_multiplier: int = Field(default=5, ge=1)
    min_candidate_pool: int = Field(default=100, ge=10)
    include_roi_visual: bool = True
    require_telemetry_match: bool = False
    force_sql: bool = False


class RetrievalHit(BaseModel):
    """Single ranked camera-frame retrieval hit with observable telemetry."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1)
    sample_data_token: str
    sample_token: str
    scene_token: str
    dataset_version: str
    channel: str
    filename: str
    score: float
    retrieval_mode: RetrievalModeLiteral
    top_conflict_id: str | None = None
    top_conflict_type: str | None = None
    source_ranks: dict[str, int] = Field(default_factory=dict)
    source_scores: dict[str, float] = Field(default_factory=dict)
    matched_conflict_count: int = Field(default=0, ge=0)
    telemetry: dict[str, Any] = Field(default_factory=dict)
