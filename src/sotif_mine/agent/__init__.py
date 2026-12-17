"""Stage 2 local VLM agentic triage loop, geometric verifier, and calibrated abstention."""

from sotif_mine.agent.critic import (
    VlmCritic,
    apply_calibrated_abstention,
    fallback_abstained_assessment,
    format_verifier_telemetry_prompt,
)
from sotif_mine.agent.ollama_client import (
    OllamaClient,
    OllamaStructuredResult,
    encode_image_base64,
    inline_json_schema,
)
from sotif_mine.agent.pipeline import AgenticTriagePipeline
from sotif_mine.agent.planner import (
    QueryPlanner,
    detect_unsupported_query,
    deterministic_plan_query,
)
from sotif_mine.agent.schemas import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    AbstentionConfig,
    AbstentionReason,
    AttributionLabel,
    CitedMeasurement,
    CriticAssessment,
    FrameQualitySignals,
    MeasuredRadarTelemetry,
    PlannerLLMOutput,
    QueryIntent,
    QueryPlan,
    SuspectedObjectClass,
    TriageCandidateResult,
    TriageResponse,
    VerificationPacket,
)
from sotif_mine.agent.verifier import (
    DEFAULT_VERIFIER_CACHE_DIR,
    DeterministicGeometricVerifier,
    compute_verifier_abstention_triggers,
)

__all__ = [
    "AbstentionConfig",
    "AbstentionReason",
    "AgenticTriagePipeline",
    "AttributionLabel",
    "CitedMeasurement",
    "CriticAssessment",
    "DEFAULT_VERIFIER_CACHE_DIR",
    "DEFAULT_VLM_MODEL",
    "DEFAULT_VLM_THINK",
    "DeterministicGeometricVerifier",
    "FrameQualitySignals",
    "MeasuredRadarTelemetry",
    "OllamaClient",
    "OllamaStructuredResult",
    "PlannerLLMOutput",
    "QueryIntent",
    "QueryPlan",
    "QueryPlanner",
    "SuspectedObjectClass",
    "TriageCandidateResult",
    "TriageResponse",
    "VerificationPacket",
    "VlmCritic",
    "apply_calibrated_abstention",
    "compute_verifier_abstention_triggers",
    "detect_unsupported_query",
    "deterministic_plan_query",
    "encode_image_base64",
    "fallback_abstained_assessment",
    "format_verifier_telemetry_prompt",
    "inline_json_schema",
]
