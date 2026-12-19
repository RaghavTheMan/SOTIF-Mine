"""Local VLM Critic with grounded verifier telemetry and calibrated abstention."""

from __future__ import annotations

from pathlib import Path

from sotif_mine.agent.ollama_client import (
    OllamaClient,
    OllamaStructuredResult,
    encode_image_base64,
)
from sotif_mine.agent.schemas import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    AbstentionConfig,
    AbstentionReason,
    AttributionLabel,
    CitedMeasurement,
    CriticAssessment,
    VerificationPacket,
    get_critic_schema_for_conflict_type,
)

GROUNDED_CRITIC_SYSTEM_PROMPT = """You are the Local VLM SOTIF Critic for an ADAS Camera + Radar \
validation pipeline.
You receive:
1) Image 1: Full camera frame with projected radar clusters (cyan), 2D camera detections (green),
   and the target conflict ROI/crosshair (red/yellow) plus top HUD telemetry.
2) Image 2: Zoomed 1.4x crop around the target conflict ROI and yellow crosshair.
3) VERIFIER_TELEMETRY: Exact measured values from deterministic geometry and runtime DuckDB.

Labeling definitions (choose ONLY from `admissible_attribution_labels` in VERIFIER_TELEMETRY):
- CAMERA_MISS_RADAR_CATCH (for UNMATCHED_RADAR_IN_FRUSTUM): The zoomed crop at the yellow crosshair
  clearly shows a real road user (pedestrian, bicycle, motorcycle, car, bus, truck) missed by any
  green camera detector box.
- RADAR_GHOST_CLUTTER (for UNMATCHED_RADAR_IN_FRUSTUM): The yellow crosshair lands on empty road,
  sky, shadow, guardrail/curb/barrier/cone/wall/building, or multipath clutter with NO missed
  road user (especially when invalid_state != 0 or stationary speed ~0 m/s).
- RADAR_MISS_CAMERA_CATCH (for UNMATCHED_CAMERA_DETECTION): Valid green camera detection of a
  real road user with no matching radar cluster.
- CONSISTENT_AGREEMENT: Camera detection and radar cluster agree on the same real object.
- ABSTAIN_INSUFFICIENT_EVIDENCE: Visual evidence is too dark, glared, blurred, heavily occluded,
  or beyond reliable radar range (> 50.0 m).

STRICT GROUNDING RULES:
1. ALWAYS copy EVERY non-null numeric field from VERIFIER_TELEMETRY (range_m, speed_comp_mps,
   vx_comp_mps, vy_comp_mps, max_rcs_dbsm, u_px, v_px) verbatim into `cited_telemetry` (set any
   field to null ONLY if it is None in VERIFIER_TELEMETRY).
2. In `root_cause_summary` and `visual_evidence`, cite exact values from VERIFIER_TELEMETRY; never
   invent or round off distances, speeds, or RCS.
3. If `deterministic_abstention_triggers` is non-empty, set `abstained: true`,
   `attribution_label: "ABSTAIN_INSUFFICIENT_EVIDENCE"`, and `abstention_reason` to the trigger.
4. Set `confidence` to 0.75-0.95 when visual + telemetry evidence is clear, or < 0.50 if unsure."""

_GROUNDED_CRITIC_SYSTEM_PROMPT = GROUNDED_CRITIC_SYSTEM_PROMPT

GROUNDED_CRITIC_REFINED_PROMPT = """You are the Local VLM SOTIF Critic for an ADAS Camera + Radar \
validation pipeline.
You receive:
1) Image 1: Full camera frame with projected radar clusters (cyan), 2D camera detections (green),
   and the target conflict ROI/crosshair (red/yellow) plus top HUD telemetry.
2) Image 2: Zoomed 1.4x crop around the target conflict ROI and yellow crosshair.
3) VERIFIER_TELEMETRY: Exact measured values from deterministic geometry and runtime DuckDB.

Admissible attribution rules (grammar-enforced strictly by conflict_type):
- If conflict_type == UNMATCHED_RADAR_IN_FRUSTUM:
  * CAMERA_MISS_RADAR_CATCH: The zoomed crop RIGHT AT the yellow crosshair shows a real road user
    (pedestrian, bicycle, motorcycle, car, bus, truck) that has NO green detector box around it.
    Valid radar points (valid_point_count >= 1, dominant_invalid_state == 0), speed_comp_mps >= 0.5,
    or vehicle-like RCS (>= 0 dBsm) strongly support a missed target when pixels show a road user.
  * RADAR_GHOST_CLUTTER: The yellow crosshair lands on empty asphalt/road surface, sky, reflection,
    shadow, guardrail, wall, building, pole, curb, barrier, cone, or vegetation with NO missed
    canonical road user. Note: multipath ghosts often have dominant_invalid_state != 0,
    valid_point_count == 0, low/unstable RCS, or land away from any visible road user.
    If you clearly identify RADAR_GHOST_CLUTTER, report honest confidence (0.65-0.90), NOT 0.0.
  * ABSTAIN_INSUFFICIENT_EVIDENCE: Only when deterministic_abstention_triggers is non-empty OR
    pixels at the crosshair are truly unreadable (pitch-black, severe glare, heavy occlusion/blur).
- If conflict_type == UNMATCHED_CAMERA_DETECTION:
  * Note: range_m, speed_comp_mps, vx_comp_mps, vy_comp_mps, and max_rcs_dbsm are ALL null because
    deterministic geometry found NO matching radar cluster for this green camera box.
  * Do NOT claim a nearby cyan radar dot matches this detection when range_m is null.
  * RADAR_MISS_CAMERA_CATCH: The red/green box clearly contains a real road user (pedestrian,
    bicycle, motorcycle, car, bus, truck) missed by radar.
  * ABSTAIN_INSUFFICIENT_EVIDENCE: Only when deterministic_abstention_triggers is non-empty OR the
    boxed detection is clearly occluded/unreadable/ambiguous.
- If conflict_type == CROSS_MODAL_MATCH:
  * CONSISTENT_AGREEMENT: Camera detection and radar cluster matched on the same real road user.
  * ABSTAIN_INSUFFICIENT_EVIDENCE: Only when deterministic_abstention_triggers is non-empty OR
    pixels are unreadable/heavily occluded.

STRICT GROUNDING & CALIBRATION RULES:
1. Copy EVERY non-null numeric field from VERIFIER_TELEMETRY (range_m, speed_comp_mps, vx_comp_mps,
   vy_comp_mps, max_rcs_dbsm, u_px, v_px) verbatim into `cited_telemetry`. Leave a field null ONLY
   when it is None in VERIFIER_TELEMETRY (if UNMATCHED_CAMERA_DETECTION, range/speed/vx/vy/rcs
   MUST be null).
2. In `root_cause_summary` and `visual_evidence`, cite exact values from VERIFIER_TELEMETRY; never
   invent or round off distances, speeds, or RCS.
3. If `deterministic_abstention_triggers` is non-empty, set `abstained: true`,
   `attribution_label: "ABSTAIN_INSUFFICIENT_EVIDENCE"`, and `abstention_reason` to the trigger.
4. Confidence calibration: 0.70-0.95 for clear visual + telemetry evidence (including clear ghost
   clutter on empty road/walls/guardrails or clear camera/radar misses); 0.30-0.54 ONLY when
   genuinely unsure."""

_UNGROUNDED_CRITIC_SYSTEM_PROMPT = """You are a visual-only ADAS perception critic inspecting ONLY
a single raw camera image (without radar overlays or numeric radar telemetry).
Assess whether there appears to be a camera miss, radar miss, clutter, or consistent agreement
based only on visible cues.
Since you have NO measured radar telemetry, set all fields in `cited_telemetry` to null and do not
invent radar range, velocity, or RCS numbers.
Output valid JSON matching the exact schema."""


def format_verifier_telemetry_prompt(packet: VerificationPacket, *, user_query: str = "") -> str:
    """Format exact measured verifier telemetry into a concise prompt block."""
    fq = packet.frame_quality
    tc = packet.target_conflict
    triggers_str = ", ".join(packet.abstention_triggers) if packet.abstention_triggers else "NONE"
    if tc.conflict_type == "UNMATCHED_RADAR_IN_FRUSTUM":
        admissible = (
            "CAMERA_MISS_RADAR_CATCH, RADAR_GHOST_CLUTTER, "
            "CONSISTENT_AGREEMENT, ABSTAIN_INSUFFICIENT_EVIDENCE"
        )
    elif tc.conflict_type == "UNMATCHED_CAMERA_DETECTION":
        admissible = "RADAR_MISS_CAMERA_CATCH, CONSISTENT_AGREEMENT, ABSTAIN_INSUFFICIENT_EVIDENCE"
    else:
        admissible = "CONSISTENT_AGREEMENT, ABSTAIN_INSUFFICIENT_EVIDENCE"
    lines = [
        f"USER_QUERY: {user_query or 'Inspect target sensor conflict'}",
        "VERIFIER_TELEMETRY:",
        f"- sample_data_token: {packet.sample_data_token}",
        f"- channel: {packet.channel}",
        f"- conflict_id: {tc.conflict_id}",
        f"- conflict_type: {tc.conflict_type}",
        f"- admissible_attribution_labels: [{admissible}]",
        f"- detected_class: {tc.detected_class}",
        f"- det_score: {round(tc.det_score, 4) if tc.det_score is not None else None}",
        f"- u_px: {round(tc.u_px, 2)}",
        f"- v_px: {round(tc.v_px, 2)}",
        f"- range_m: {round(tc.range_m, 3) if tc.range_m is not None else None}",
        f"- depth_m: {round(tc.depth_m, 3) if tc.depth_m is not None else None}",
        f"- speed_comp_mps: "
        f"{round(tc.speed_comp_mps, 3) if tc.speed_comp_mps is not None else None}",
        f"- vx_comp_mps: {round(tc.vx_comp_mps, 3) if tc.vx_comp_mps is not None else None}",
        f"- vy_comp_mps: {round(tc.vy_comp_mps, 3) if tc.vy_comp_mps is not None else None}",
        f"- radial_vel_mps: "
        f"{round(tc.radial_vel_mps, 3) if tc.radial_vel_mps is not None else None}",
        f"- max_rcs_dbsm: {round(tc.max_rcs_dbsm, 3) if tc.max_rcs_dbsm is not None else None}",
        f"- mean_rcs_dbsm: {round(tc.mean_rcs_dbsm, 3) if tc.mean_rcs_dbsm is not None else None}",
        f"- cluster_point_count: {tc.cluster_point_count}",
        f"- valid_point_count: {tc.valid_point_count}",
        f"- invalid_point_count: {tc.invalid_point_count}",
        f"- dominant_invalid_state: {tc.dominant_invalid_state}",
        f"- dominant_ambig_state: {tc.dominant_ambig_state}",
        f"- dominant_dyn_prop: {tc.dominant_dyn_prop}",
        f"- nearest_det_dist_px: "
        f"{round(tc.nearest_det_dist_px, 2) if tc.nearest_det_dist_px is not None else None}",
        f"- frame_mean_luma: {round(fq.mean_luma, 2)}",
        f"- frame_glare_ratio: {round(fq.glare_ratio, 4)}",
        f"- frame_dark_pixel_ratio: {round(fq.dark_pixel_ratio, 4)}",
        f"- frame_blur_laplacian: {round(fq.blur_laplacian, 2)}",
        f"- ego_speed_mps: {round(fq.ego_speed_mps, 3)}",
        f"- ego_yaw_rate_rad_s: {round(fq.ego_yaw_rate_rad_s, 4)}",
        f"- ego_accel_mps2: {round(fq.ego_accel_mps2, 3)}",
        f"- deterministic_abstention_triggers: [{triggers_str}]",
    ]
    return "\n".join(lines)


def apply_calibrated_abstention(
    packet: VerificationPacket,
    critic: CriticAssessment,
    config: AbstentionConfig,
) -> tuple[AttributionLabel, bool, list[AbstentionReason]]:
    """Combine deterministic verifier triggers and critic confidence into calibrated abstention."""
    reasons: list[AbstentionReason] = list(packet.abstention_triggers)

    if critic.abstained or critic.attribution_label == "ABSTAIN_INSUFFICIENT_EVIDENCE":
        if critic.abstention_reason != "NONE" and critic.abstention_reason not in reasons:
            reasons.append(critic.abstention_reason)
        elif not reasons:
            reasons.append("HEAVY_OCCLUSION_OR_AMBIGUOUS")

    if critic.confidence < config.min_critic_confidence and not reasons:
        reasons.append("HEAVY_OCCLUSION_OR_AMBIGUOUS")

    if reasons:
        return "ABSTAIN_INSUFFICIENT_EVIDENCE", True, reasons
    return critic.attribution_label, False, []


def fallback_abstained_assessment(
    packet: VerificationPacket,
    error_reason: str,
) -> CriticAssessment:
    """Create a safe schema-valid abstained CriticAssessment if VLM retries exhaust."""
    tc = packet.target_conflict
    trigger = (
        packet.abstention_triggers[0]
        if packet.abstention_triggers
        else "HEAVY_OCCLUSION_OR_AMBIGUOUS"
    )
    return CriticAssessment(
        attribution_label="ABSTAIN_INSUFFICIENT_EVIDENCE",
        abstained=True,
        abstention_reason=trigger,
        confidence=0.0,
        suspected_object_class="none_or_unknown",
        cited_telemetry=CitedMeasurement(
            range_m=round(tc.range_m, 3) if tc.range_m is not None else None,
            speed_comp_mps=(
            round(tc.speed_comp_mps, 3) if tc.speed_comp_mps is not None else None
        ),
            vx_comp_mps=round(tc.vx_comp_mps, 3) if tc.vx_comp_mps is not None else None,
            vy_comp_mps=round(tc.vy_comp_mps, 3) if tc.vy_comp_mps is not None else None,
            max_rcs_dbsm=round(tc.max_rcs_dbsm, 3) if tc.max_rcs_dbsm is not None else None,
            u_px=round(tc.u_px, 2),
            v_px=round(tc.v_px, 2),
        ),
        visual_evidence=f"Critic fell back to abstention ({error_reason}).",
        root_cause_summary=(
            "Insufficient structured critic reliability; calibrated abstention applied."
        ),
        sotif_triggering_condition="Abstained due to critic failure or signal degradation.",
    )


class VlmCritic:
    """Local Ollama VLM critic grounded in Deterministic Geometric Verifier artifacts."""

    def __init__(
        self,
        ollama_client: OllamaClient | None = None,
        *,
        model: str = DEFAULT_VLM_MODEL,
        think: bool | None = DEFAULT_VLM_THINK,
        grounded: bool = True,
        use_specialized_schemas: bool = True,
        system_prompt_override: str | None = None,
        num_ctx: int = 4096,
        num_predict: int = 1024,
        timeout: float = 120.0,
    ) -> None:
        self.client = ollama_client if ollama_client is not None else OllamaClient()
        self.model = model
        self.think = think
        self.grounded = bool(grounded)
        self.use_specialized_schemas = bool(use_specialized_schemas)
        self.system_prompt_override = system_prompt_override
        self.num_ctx = int(num_ctx)
        self.num_predict = int(num_predict)
        self.timeout = float(timeout)

    def assess_with_meta(
        self,
        packet: VerificationPacket,
        *,
        user_query: str = "",
        retry_on_invalid: bool = True,
        keep_alive: str | int = "5m",
    ) -> tuple[CriticAssessment | None, OllamaStructuredResult[CriticAssessment]]:
        """Run VLM critic on `packet` and return `(assessment, raw_structured_result)`."""
        if self.grounded:
            images = [
                encode_image_base64(Path(packet.overlay_image_path)),
                encode_image_base64(Path(packet.roi_crop_image_path)),
            ]
            system_prompt = self.system_prompt_override or _GROUNDED_CRITIC_SYSTEM_PROMPT
            user_prompt = format_verifier_telemetry_prompt(packet, user_query=user_query)
        else:
            images = [encode_image_base64(Path(packet.raw_image_path))]
            system_prompt = self.system_prompt_override or _UNGROUNDED_CRITIC_SYSTEM_PROMPT
            user_prompt = (
                f"USER_QUERY: {user_query or 'Inspect this camera frame for sensor conflicts.'}\n"
                f"Channel: {packet.channel}. Inspect the raw image and return JSON."
            )

        response_schema = get_critic_schema_for_conflict_type(
            packet.target_conflict.conflict_type,
            specialize=(self.grounded and self.use_specialized_schemas),
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        res = self.client.chat_structured(
            self.model,
            messages,
            response_schema,
            images_b64=images,
            think=self.think,
            temperature=0.0,
            seed=42,
            num_ctx=self.num_ctx,
            num_predict=self.num_predict,
            keep_alive=keep_alive,
            timeout=self.timeout,
        )

        if res.parsed is None and retry_on_invalid:
            retry_messages = list(messages) + [
                {"role": "assistant", "content": res.raw_content},
                {
                    "role": "user",
                    "content": (
                        f"JSON validation failed: {res.validation_error}. "
                        "Return ONLY valid JSON conforming strictly to the schema."
                    ),
                },
            ]
            retry_res = self.client.chat_structured(
                self.model,
                retry_messages,
                response_schema,
                images_b64=images,
                think=self.think,
                temperature=0.0,
                seed=42,
                num_ctx=self.num_ctx,
                num_predict=self.num_predict,
                keep_alive=keep_alive,
                timeout=self.timeout,
            )
            normalized_retry = (
                CriticAssessment.model_validate(retry_res.parsed.model_dump())
                if retry_res.parsed is not None
                else None
            )
            return normalized_retry, retry_res

        normalized = (
            CriticAssessment.model_validate(res.parsed.model_dump())
            if res.parsed is not None
            else None
        )
        return normalized, res

    def assess(
        self,
        packet: VerificationPacket,
        *,
        user_query: str = "",
        keep_alive: str | int = "5m",
    ) -> tuple[CriticAssessment, float]:
        """Run VLM critic with fallback abstention on invalid JSON; return (assessment, ms)."""
        parsed, res = self.assess_with_meta(
            packet,
            user_query=user_query,
            retry_on_invalid=True,
            keep_alive=keep_alive,
        )
        if parsed is None:
            return (
                fallback_abstained_assessment(packet, res.validation_error or "invalid_json"),
                res.latency_ms,
            )
        return parsed, res.latency_ms
