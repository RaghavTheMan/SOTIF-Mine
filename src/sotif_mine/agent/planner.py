"""Query Planner decomposing natural-language SOTIF queries into visual + SQL plans."""

from __future__ import annotations

import re

from sotif_mine.agent.ollama_client import OllamaClient
from sotif_mine.agent.schemas import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    PlannerLLMOutput,
    QueryPlan,
)
from sotif_mine.retrieval.types import CanonicalClassLiteral, ConflictTypeLiteral, TelemetryFilter

_UNSUPPORTED_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(lidar|point\s*cloud\s*intensity|laserscan)\b", re.IGNORECASE),
        "Query requests LiDAR sensor data, which is excluded from runtime SOTIF-Mine stores.",
    ),
    (
        re.compile(r"\b(thermal|infrared|\bir\s+camera\b|lwir|flir)\b", re.IGNORECASE),
        "Query requests thermal/infrared camera signals not present in nuScenes runtime data.",
    ),
    (
        re.compile(r"\b(ultrasonic|sonar|v2x|dsrc|c-v2x)\b", re.IGNORECASE),
        "Query requests ultrasonic or V2X signals not present in runtime stores.",
    ),
    (
        re.compile(
            r"\b(can\s*bus|brake\s*pressure|steering\s*torque|heart\s*rate|driver\s*monitoring|dms|cabin\s*camera)\b",
            re.IGNORECASE,
        ),
        "Query requests cabin/CAN-bus telemetry not present in runtime stores.",
    ),
    (
        re.compile(
            r"\b(snowstorm|blizzard|heavy\s*snow|hailstorm|tornado|underwater|flooded\s*tunnel|polar\s*bear)\b",
            re.IGNORECASE,
        ),
        "Query requests weather or scene conditions outside the nuScenes Boston/Singapore corpus.",
    ),
)

_PLANNER_SYSTEM_PROMPT = """You are the Query Planner for SOTIF-Mine, an ADAS Camera + Radar \
validation system.
Decompose the user's natural-language query into a structured JSON QueryPlan using ONLY observable
runtime signals (no ground-truth boxes or human captions exist at runtime).

IMPORTANT: Any query asking about camera, radar, detections, conflicts, night/dark, glare, blur,
speed, range, RCS, or road users (pedestrian, bicycle, motorcycle, car, bus, truck) IS SUPPORTED
by this corpus. Only set `query_intent = "unanswerable_or_out_of_corpus"` if the user query ITSELF
explicitly asks for unavailable sensors (LiDAR, thermal/IR, ultrasonic, V2X, CAN bus) or
impossible/non-urban scenarios (snowstorm, blizzard, underwater, > 80 m/s).

Available runtime signal fields:
- `visual_query`: short phrase for CPU SigLIP2 visual search (or null if purely numerical).
- `conflict_types`: optional list from ["UNMATCHED_RADAR_IN_FRUSTUM",
  "UNMATCHED_CAMERA_DETECTION", "CROSS_MODAL_MATCH"].
  * Camera miss / radar catch / ghost / clutter -> ["UNMATCHED_RADAR_IN_FRUSTUM"] (leave
    `class_names: null` because unmatched radar rows have null `class_name`).
  * Radar miss / camera only / low-RCS VRU -> ["UNMATCHED_CAMERA_DETECTION"].
- `class_names`: optional list from ["pedestrian", "bicycle", "motorcycle", "car", "bus",
  "truck"] (only when NOT querying UNMATCHED_RADAR_IN_FRUSTUM).
- `channels`: optional list from ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
  "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"].
- Lighting/image stats: night/dark -> `max_mean_luma: 70.0`; glare -> `min_glare_ratio: 0.04`;
  blur -> `max_blur_laplacian: 25.0`.
- Radar telemetry: `min_range_m`, `max_range_m` (<= 80.0), `min_speed_comp_mps` (moving -> 1.0),
  `max_speed_comp_mps`, `min_rcs`, `max_rcs`, `require_valid_radar`.
- Ego kinematics: `min_ego_speed_mps`, `max_ego_accel_mps2`, `min_abs_yaw_rate_rad_s`.
- `require_telemetry_match`: true when SQL constraints (like conflict_types or luma) must filter
  hits.
- `sort_by`: one of ["salience", "closest_range", "highest_speed", "highest_rcs",
  "lowest_rcs", "darkest", "highest_glare", "highest_ego_speed", "hardest_braking"].

Examples:
- "Find dark low-light scenes where camera missed a moving object caught by radar" ->
  query_intent="cross_modal_conflict", visual_query="dark road object at night",
  conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"], class_names=null, max_mean_luma=70.0,
  min_speed_comp_mps=1.0, require_telemetry_match=true, sort_by="salience", unsupported_reason=null.
- "Find pedestrians detected by camera that radar missed" ->
  query_intent="cross_modal_conflict", visual_query="pedestrian on street",
  conflict_types=["UNMATCHED_CAMERA_DETECTION"], class_names=["pedestrian"],
  require_telemetry_match=true, sort_by="salience", unsupported_reason=null.
- "Find LiDAR intensity drops in a snowstorm" ->
  query_intent="unanswerable_or_out_of_corpus", visual_query=null,
  unsupported_reason="LiDAR and snowstorms are outside the Camera+Radar nuScenes corpus."
"""


def detect_unsupported_query(query: str) -> str | None:
    """Return an explicit reason if the query asks for absent sensors or impossible conditions."""
    for pattern, reason in _UNSUPPORTED_RULES:
        if pattern.search(query):
            return reason
    # Negative range or impossible speed (> 80 m/s ~= 288 km/h) check.
    neg_range = re.search(r"-\d+(?:\.\d+)?\s*(?:m|meters|metres)\b", query, re.IGNORECASE)
    if neg_range:
        return "Query specifies a physically impossible negative distance."
    speed_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:m/s|mps)\b", query, re.IGNORECASE)
    if speed_match and float(speed_match.group(1)) > 80.0:
        return f"Query specifies an out-of-range speed ({speed_match.group(1)} m/s > 80 m/s)."
    return None


def deterministic_plan_query(
    query: str,
    *,
    dataset_version: str = "v1.0-mini",
    allowed_scene_tokens: list[str] | None = None,
) -> QueryPlan:
    """Rule-based query planner fallback for offline tests and deterministic baselines."""
    unsupported = detect_unsupported_query(query)
    if unsupported is not None:
        return QueryPlan(
            original_query=query,
            query_intent="unanswerable_or_out_of_corpus",
            visual_query=None,
            telemetry_filter=TelemetryFilter(
                dataset_version=dataset_version,
                allowed_scene_tokens=allowed_scene_tokens,
            ),
            require_telemetry_match=False,
            unsupported_reason=unsupported,
            reasoning="Deterministic unsupported-modality/out-of-corpus precheck triggered.",
        )

    q_lower = query.lower()
    conflict_types: list[ConflictTypeLiteral] | None = None
    class_names: list[CanonicalClassLiteral] | None = None
    channels: list[str] | None = None

    radar_miss_kws = (
        "radar miss",
        "missed by radar",
        "unmatched camera",
        "camera only",
        "low rcs",
        "low-rcs",
    )
    cam_miss_kws = (
        "camera miss",
        "missed by camera",
        "unmatched radar",
        "ghost",
        "clutter",
        "multipath",
        "radar catch",
        "radar only",
    )
    if any(k in q_lower for k in cam_miss_kws):
        conflict_types = ["UNMATCHED_RADAR_IN_FRUSTUM"]
    elif any(k in q_lower for k in radar_miss_kws):
        conflict_types = ["UNMATCHED_CAMERA_DETECTION"]

    matched_classes: list[CanonicalClassLiteral] = []
    class_aliases: tuple[tuple[str, CanonicalClassLiteral], ...] = (
        ("pedestrian", "pedestrian"),
        ("walker", "pedestrian"),
        ("jaywalker", "pedestrian"),
        ("bicycle", "bicycle"),
        ("cyclist", "bicycle"),
        ("motorcycle", "motorcycle"),
        ("motorbike", "motorcycle"),
        ("scooter", "motorcycle"),
        ("car", "car"),
        ("sedan", "car"),
        ("suv", "car"),
        ("bus", "bus"),
        ("truck", "truck"),
    )
    for alias, canonical in class_aliases:
        if re.search(rf"\b{re.escape(alias)}s?\b", q_lower) and canonical not in matched_classes:
            matched_classes.append(canonical)
    # Only filter projected_conflicts.class_name when not querying UNMATCHED_RADAR_IN_FRUSTUM.
    if matched_classes and conflict_types != ["UNMATCHED_RADAR_IN_FRUSTUM"]:
        class_names = matched_classes

    for ch in (
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
        "CAM_FRONT",
        "CAM_BACK",
    ):
        if ch.lower() in q_lower:
            channels = (channels or []) + [ch]

    max_mean_luma: float | None = None
    if any(k in q_lower for k in ("night", "dark", "low light", "low-light", "poorly lit")):
        max_mean_luma = 70.0
    min_glare_ratio: float | None = 0.04 if "glare" in q_lower else None
    max_blur_laplacian: float | None = 25.0 if "blur" in q_lower else None

    min_speed_comp: float | None = 1.0 if "moving" in q_lower else None
    max_range_m: float | None = None
    range_m_match = re.search(r"(?:within|under|<|<=|below)\s*(\d+(?:\.\d+)?)\s*m\b", q_lower)
    if range_m_match:
        max_range_m = float(range_m_match.group(1))
    elif "close" in q_lower or "near" in q_lower:
        max_range_m = 35.0

    require_valid: bool | None = True if "valid radar" in q_lower else None
    has_sql = any(
        x is not None
        for x in (
            conflict_types,
            class_names,
            channels,
            max_mean_luma,
            min_glare_ratio,
            max_blur_laplacian,
            min_speed_comp,
            max_range_m,
            require_valid,
        )
    )
    intent = (
        "cross_modal_conflict"
        if conflict_types is not None
        else ("kinematic_radar" if has_sql else "visual_semantic")
    )

    tf = TelemetryFilter(
        dataset_version=dataset_version,
        allowed_scene_tokens=allowed_scene_tokens,
        channels=channels,
        conflict_types=conflict_types,
        class_names=class_names,
        max_mean_luma=max_mean_luma,
        min_glare_ratio=min_glare_ratio,
        max_blur_laplacian=max_blur_laplacian,
        min_speed_comp_mps=min_speed_comp,
        max_range_m=max_range_m,
        require_valid_radar=require_valid,
        sort_by="darkest" if max_mean_luma is not None and conflict_types is None else "salience",
    )
    return QueryPlan(
        original_query=query,
        query_intent=intent,
        visual_query=query.strip(),
        telemetry_filter=tf,
        require_telemetry_match=bool(conflict_types is not None or max_mean_luma is not None),
        unsupported_reason=None,
        reasoning="Deterministic rule-based query decomposition.",
    )


class QueryPlanner:
    """Decompose natural-language SOTIF queries via Ollama JSON schema or deterministic fallback."""

    def __init__(
        self,
        ollama_client: OllamaClient | None = None,
        *,
        model: str = DEFAULT_VLM_MODEL,
        think: bool | None = DEFAULT_VLM_THINK,
        use_llm: bool = True,
    ) -> None:
        self.client = ollama_client if ollama_client is not None else OllamaClient()
        self.model = model
        self.think = think
        self.use_llm = bool(use_llm)

    def plan(
        self,
        query: str,
        *,
        dataset_version: str = "v1.0-mini",
        allowed_scene_tokens: list[str] | None = None,
    ) -> QueryPlan:
        """Build a validated `QueryPlan` for `query`."""
        unsupported = detect_unsupported_query(query)
        if unsupported is not None:
            return QueryPlan(
                original_query=query,
                query_intent="unanswerable_or_out_of_corpus",
                visual_query=None,
                telemetry_filter=TelemetryFilter(
                    dataset_version=dataset_version,
                    allowed_scene_tokens=allowed_scene_tokens,
                ),
                require_telemetry_match=False,
                unsupported_reason=unsupported,
                reasoning="Deterministic unsupported-modality/out-of-corpus check triggered.",
            )

        if not self.use_llm:
            return deterministic_plan_query(
                query,
                dataset_version=dataset_version,
                allowed_scene_tokens=allowed_scene_tokens,
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": _PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": f"User query: {query}"},
        ]

        res = self.client.chat_structured(
            self.model,
            messages,
            PlannerLLMOutput,
            think=self.think,
            temperature=0.0,
            seed=42,
            num_ctx=4096,
            num_predict=512,
        )
        if res.parsed is None:
            retry_messages = list(messages) + [
                {"role": "assistant", "content": res.raw_content},
                {
                    "role": "user",
                    "content": (
                        f"Previous JSON failed validation: {res.validation_error}. "
                        "Emit valid JSON matching the exact schema."
                    ),
                },
            ]
            res = self.client.chat_structured(
                self.model,
                retry_messages,
                PlannerLLMOutput,
                think=self.think,
                temperature=0.0,
                seed=42,
                num_ctx=4096,
                num_predict=512,
            )

        if res.parsed is None:
            return deterministic_plan_query(
                query,
                dataset_version=dataset_version,
                allowed_scene_tokens=allowed_scene_tokens,
            )

        out = res.parsed
        if out.query_intent == "unanswerable_or_out_of_corpus":
            # Guard against LLM falsely claiming an absent modality not mentioned in `query`.
            reason_lower = (out.unsupported_reason or "").lower()
            query_lower = query.lower()
            absent_markers = ("lidar", "thermal", "infrared", "ultrasonic", "v2x", "snow", "hail")
            hallucinated_marker = any(
                m in reason_lower and m not in query_lower for m in absent_markers
            )
            if hallucinated_marker:
                return deterministic_plan_query(
                    query,
                    dataset_version=dataset_version,
                    allowed_scene_tokens=allowed_scene_tokens,
                )
            return QueryPlan(
                original_query=query,
                query_intent="unanswerable_or_out_of_corpus",
                visual_query=None,
                telemetry_filter=TelemetryFilter(
                    dataset_version=dataset_version,
                    allowed_scene_tokens=allowed_scene_tokens,
                ),
                require_telemetry_match=False,
                unsupported_reason=out.unsupported_reason
                or "Planner classified query as out-of-corpus or unsupported.",
                reasoning=out.reasoning,
            )

        # Guardrail: UNMATCHED_RADAR_IN_FRUSTUM rows have class_name=NULL in runtime DB.
        class_names = out.class_names
        if out.conflict_types == ["UNMATCHED_RADAR_IN_FRUSTUM"] and class_names is not None:
            class_names = None

        max_range = out.max_range_m
        if max_range is not None:
            max_range = min(max(1.0, float(max_range)), 80.0)
        min_range = out.min_range_m
        if min_range is not None:
            min_range = max(0.0, float(min_range))

        tf = TelemetryFilter(
            dataset_version=dataset_version,
            allowed_scene_tokens=allowed_scene_tokens,
            channels=out.channels,
            conflict_types=out.conflict_types,
            class_names=class_names,
            max_range_m=max_range,
            min_range_m=min_range,
            min_speed_comp_mps=out.min_speed_comp_mps,
            max_speed_comp_mps=out.max_speed_comp_mps,
            min_rcs=out.min_rcs,
            max_rcs=out.max_rcs,
            max_mean_luma=out.max_mean_luma,
            min_glare_ratio=out.min_glare_ratio,
            max_blur_laplacian=out.max_blur_laplacian,
            min_ego_speed_mps=out.min_ego_speed_mps,
            max_ego_accel_mps2=out.max_ego_accel_mps2,
            min_abs_yaw_rate_rad_s=out.min_abs_yaw_rate_rad_s,
            require_valid_radar=out.require_valid_radar,
            sort_by=out.sort_by,
        )
        visual_query = out.visual_query.strip() if out.visual_query else None
        if not visual_query and not tf.has_any_constraints():
            visual_query = query.strip()

        return QueryPlan(
            original_query=query,
            query_intent=out.query_intent,
            visual_query=visual_query,
            telemetry_filter=tf,
            require_telemetry_match=bool(out.require_telemetry_match and tf.has_any_constraints()),
            unsupported_reason=None,
            reasoning=out.reasoning,
        )
