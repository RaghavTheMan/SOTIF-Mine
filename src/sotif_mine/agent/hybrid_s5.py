"""Hybrid S5 (B3 kinematic prior -> VLM Critic) runtime module (zero eval/ imports)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from sotif_mine.agent.critic import apply_calibrated_abstention, format_verifier_telemetry_prompt
from sotif_mine.agent.schemas import (
    AbstentionConfig,
    AbstentionReason,
    AttributionLabel,
    CriticAssessment,
    VerificationPacket,
)

HybridS5Mode = Literal["prompt_prior", "confidence_fusion"]

HYBRID_S5_SYSTEM_PROMPT = """You are the Local VLM SOTIF Critic for an ADAS Camera + Radar \
validation pipeline with a kinematic radar prior (Hybrid S5).
You receive:
1) Image 1: Full camera frame with projected radar clusters (cyan), 2D camera detections (green),
   and the target conflict ROI/crosshair (red/yellow) plus top HUD telemetry.
2) Image 2: Zoomed 1.4x crop around the target conflict ROI and yellow crosshair.
3) VERIFIER_TELEMETRY + KINEMATIC_PRIOR: Exact measured values from deterministic geometry and
   runtime DuckDB, plus the rule-based kinematic prior label derived ONLY from observable radar
   validity, Doppler speed, and RCS.

Admissible attribution rules (grammar-enforced strictly by conflict_type):
- If conflict_type == UNMATCHED_RADAR_IN_FRUSTUM:
  * Treat a kinematic_prior_label of CAMERA_MISS_RADAR_CATCH (valid radar point, moving Doppler
    speed >= 0.5 m/s or high RCS >= 10.0 dBsm) as a STRONG DEFAULT HYPOTHESIS, because small,
    dark, or partially occluded road users are frequently hard to see in zoomed low-light crops.
    Only override it to RADAR_GHOST_CLUTTER when the zoomed crop CLEARLY and UNAMBIGUOUSLY shows
    empty asphalt/road surface, sky, reflection, guardrail, wall, barrier, cone, or vegetation
    with high confidence (0.85-0.95).
  * If kinematic_prior_label is RADAR_GHOST_CLUTTER, confirm RADAR_GHOST_CLUTTER when no real road
    user is visible, OR override to CAMERA_MISS_RADAR_CATCH when a real road user (pedestrian,
    bicycle, motorcycle, car, bus, truck) is clearly visible at the yellow crosshair without a
    green camera detector box.
  * ABSTAIN_INSUFFICIENT_EVIDENCE: When deterministic_abstention_triggers is non-empty OR pixels
    at the crosshair are truly unreadable (pitch-black, severe glare, heavy occlusion/blur).
- If conflict_type == UNMATCHED_CAMERA_DETECTION:
  * range_m, speed_comp_mps, vx_comp_mps, vy_comp_mps, and max_rcs_dbsm are ALL null.
  * RADAR_MISS_CAMERA_CATCH when the red/green box shows a real road user missed by radar.
  * ABSTAIN_INSUFFICIENT_EVIDENCE only when triggers are non-empty or box is occluded/unreadable.
- If conflict_type == CROSS_MODAL_MATCH:
  * CONSISTENT_AGREEMENT when camera detection and radar cluster agree on a real road user.
  * ABSTAIN_INSUFFICIENT_EVIDENCE only when triggers are non-empty or pixels are unreadable.

STRICT GROUNDING & CALIBRATION RULES:
1. Copy EVERY non-null numeric field from VERIFIER_TELEMETRY (range_m, speed_comp_mps, vx_comp_mps,
   vy_comp_mps, max_rcs_dbsm, u_px, v_px) verbatim into `cited_telemetry` (null ONLY if None).
2. In `root_cause_summary` and `visual_evidence`, cite exact values from VERIFIER_TELEMETRY; never
   invent or round off distances, speeds, or RCS, and keep units exact (m vs m/s vs dBsm).
3. If `deterministic_abstention_triggers` is non-empty, set `abstained: true`,
   `attribution_label: "ABSTAIN_INSUFFICIENT_EVIDENCE"`, and `abstention_reason` to the trigger.
4. Confidence calibration: 0.85-0.95 ONLY when visually unmistakable; 0.60-0.80 when plausible but
   partially dark/small/ambiguous; 0.30-0.54 when genuinely uncertain."""


class HybridS5Config(BaseModel):
    """Configuration for Hybrid S5 (B3 kinematic prior -> VLM critic)."""

    model_config = ConfigDict(extra="forbid")

    mode: HybridS5Mode = "confidence_fusion"
    override_conf_threshold: float = 0.85
    camera_miss_min_conf: float = 0.55
    moving_speed_threshold_mps: float = 0.5
    high_rcs_threshold_dbsm: float = 10.0
    require_valid_point_for_camera_miss: bool = True


def compute_b3_prior_label(
    packet: VerificationPacket,
    s5_cfg: HybridS5Config,
) -> AttributionLabel:
    """Compute observable-only kinematic prior label matching B3 deterministic rule."""
    tc = packet.target_conflict
    if tc.conflict_type == "CROSS_MODAL_MATCH":
        return "CONSISTENT_AGREEMENT"
    if tc.conflict_type == "UNMATCHED_CAMERA_DETECTION":
        return "RADAR_MISS_CAMERA_CATCH"
    vpts = int(tc.valid_point_count or 0)
    inv = int(tc.dominant_invalid_state) if tc.dominant_invalid_state is not None else -1
    spd = abs(float(tc.speed_comp_mps or 0.0))
    rcs = float(tc.max_rcs_dbsm) if tc.max_rcs_dbsm is not None else -99.0
    valid_ok = (vpts > 0 and inv == 0) if s5_cfg.require_valid_point_for_camera_miss else True
    if valid_ok and (
        spd >= s5_cfg.moving_speed_threshold_mps or rcs >= s5_cfg.high_rcs_threshold_dbsm
    ):
        return "CAMERA_MISS_RADAR_CATCH"
    return "RADAR_GHOST_CLUTTER"


def format_hybrid_s5_prompt(
    packet: VerificationPacket,
    b3_prior_label: AttributionLabel,
    *,
    user_query: str = "",
) -> str:
    """Append observable kinematic prior block to standard verifier telemetry prompt."""
    base = format_verifier_telemetry_prompt(packet, user_query=user_query)
    tc = packet.target_conflict
    prior_lines = [
        base,
        "KINEMATIC_PRIOR (observable radar telemetry only, NO ground truth):",
        f"- kinematic_prior_label: {b3_prior_label}",
        f"- valid_point_count: {tc.valid_point_count}",
        f"- dominant_invalid_state: {tc.dominant_invalid_state}",
        f"- speed_comp_mps: "
        f"{round(tc.speed_comp_mps, 3) if tc.speed_comp_mps is not None else None}",
        f"- max_rcs_dbsm: {round(tc.max_rcs_dbsm, 3) if tc.max_rcs_dbsm is not None else None}",
    ]
    return "\n".join(prior_lines)


def apply_hybrid_s5_decision(
    packet: VerificationPacket,
    critic: CriticAssessment,
    b3_prior_label: AttributionLabel,
    abstention_cfg: AbstentionConfig,
    s5_cfg: HybridS5Config,
) -> tuple[AttributionLabel, bool, list[AbstentionReason]]:
    """Combine deterministic triggers, kinematic prior, and VLM critic decision.

    Precedence:
    1) Deterministic physical triggers ALWAYS abstain (no override).
    2) In `prompt_prior` mode, return standard calibrated VLM decision.
    3) In `confidence_fusion` mode for `UNMATCHED_RADAR_IN_FRUSTUM`, if the kinematic
       prior is `CAMERA_MISS_RADAR_CATCH` and the VLM did NOT explicitly abstain and
       predicted `RADAR_GHOST_CLUTTER` with `confidence < override_conf_threshold`,
       preserve `CAMERA_MISS_RADAR_CATCH`. Otherwise return calibrated VLM decision.
    """
    if packet.abstention_triggers:
        return "ABSTAIN_INSUFFICIENT_EVIDENCE", True, list(packet.abstention_triggers)

    if s5_cfg.mode == "prompt_prior":
        return apply_calibrated_abstention(packet, critic, abstention_cfg)

    if (
        packet.target_conflict.conflict_type == "UNMATCHED_RADAR_IN_FRUSTUM"
        and b3_prior_label == "CAMERA_MISS_RADAR_CATCH"
        and not critic.abstained
        and critic.attribution_label == "RADAR_GHOST_CLUTTER"
        and critic.confidence < s5_cfg.override_conf_threshold
    ):
        return "CAMERA_MISS_RADAR_CATCH", False, []

    return apply_calibrated_abstention(packet, critic, abstention_cfg)
