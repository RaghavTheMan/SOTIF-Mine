"""Curated precomputed Held-Out test showcase loader (runtime fields only)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sotif_mine.api.schemas import (
    AbstentionReason,
    FaithfulnessCheckItem,
    FaithfulnessSummary,
    ShowcaseCaseSummary,
)
from sotif_mine.config import assert_runtime_path_allowed

ShowcaseCategory = Literal[
    "camera_miss",
    "radar_ghost",
    "radar_miss",
    "consistent_agreement",
    "abstain",
]


@dataclass(frozen=True)
class CuratedCaseSpec:
    """Metadata describing one curated precomputed S4 showcase case."""

    case_id: str
    title: str
    badge_label: str
    category: ShowcaseCategory


CURATED_SHOWCASE_SPECS: tuple[CuratedCaseSpec, ...] = (
    CuratedCaseSpec(
        case_id="cm_20",
        title="Camera Miss · Braking/Turning",
        badge_label="CAMERA_MISS_RADAR_CATCH",
        category="camera_miss",
    ),
    CuratedCaseSpec(
        case_id="cm_11",
        title="Radar Ghost · Night Clutter",
        badge_label="RADAR_GHOST_CLUTTER",
        category="radar_ghost",
    ),
    CuratedCaseSpec(
        case_id="cm_16",
        title="Radar Miss · Night Pedestrian",
        badge_label="RADAR_MISS_CAMERA_CATCH",
        category="radar_miss",
    ),
    CuratedCaseSpec(
        case_id="vis_10",
        title="Consistent Match · Transit Bus",
        badge_label="CONSISTENT_AGREEMENT",
        category="consistent_agreement",
    ),
    CuratedCaseSpec(
        case_id="abs_11",
        title="Abstain · Beyond 50m Range",
        badge_label="ABSTAIN_RANGE",
        category="abstain",
    ),
    CuratedCaseSpec(
        case_id="abs_17",
        title="Abstain · 4D Elevation Guard",
        badge_label="ABSTAIN_4D_GUARD",
        category="abstain",
    ),
)

_ALLOWED_PLAN_KEYS: frozenset[str] = frozenset(
    {
        "original_query",
        "query_intent",
        "visual_query",
        "require_telemetry_match",
        "unsupported_reason",
        "reasoning",
    }
)

_ALLOWED_FILTER_KEYS: frozenset[str] = frozenset(
    {
        "dataset_version",
        "channels",
        "conflict_types",
        "class_names",
        "frame_detected_classes",
        "min_range_m",
        "max_range_m",
        "min_speed_comp_mps",
        "max_speed_comp_mps",
        "min_radial_vel_mps",
        "max_radial_vel_mps",
        "min_rcs",
        "max_rcs",
        "min_cluster_point_count",
        "max_valid_point_count",
        "ambig_states",
        "min_mean_luma",
        "max_mean_luma",
        "min_glare_ratio",
        "max_blur_laplacian",
        "min_ego_speed_mps",
        "max_ego_speed_mps",
        "min_ego_accel_mps2",
        "max_ego_accel_mps2",
        "min_abs_yaw_rate_rad_s",
        "require_valid_radar",
        "sort_by",
    }
)

_ALLOWED_CITED_KEYS: frozenset[str] = frozenset(
    {
        "range_m",
        "speed_comp_mps",
        "vx_comp_mps",
        "vy_comp_mps",
        "max_rcs_dbsm",
        "u_px",
        "v_px",
    }
)


def sanitize_query_plan(raw_plan: dict[str, Any] | None) -> dict[str, Any] | None:
    """Whitelist runtime query-plan fields and strip split-token lists."""
    if not isinstance(raw_plan, dict):
        return None
    clean: dict[str, Any] = {k: raw_plan[k] for k in _ALLOWED_PLAN_KEYS if k in raw_plan}
    raw_tf = raw_plan.get("telemetry_filter")
    if isinstance(raw_tf, dict):
        clean_tf = {
            k: raw_tf[k]
            for k in _ALLOWED_FILTER_KEYS
            if k in raw_tf and raw_tf[k] is not None and raw_tf[k] != []
        }
        clean["telemetry_filter"] = clean_tf
    return clean


def _sanitize_faithfulness(raw: dict[str, Any] | None) -> FaithfulnessSummary | None:
    if not isinstance(raw, dict):
        return None
    checks: list[FaithfulnessCheckItem] = []
    for item in raw.get("structured_checks") or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "not_applicable"))
        if status not in ("matched", "mismatched", "fabricated", "omitted", "not_applicable"):
            status = "not_applicable"
        checks.append(
            FaithfulnessCheckItem(
                field_name=str(item.get("field_name", "")),
                cited_value=float(item["cited_value"])
                if item.get("cited_value") is not None
                else None,
                measured_value=float(item["measured_value"])
                if item.get("measured_value") is not None
                else None,
                tolerance=float(item.get("tolerance", 0.0)),
                abs_error=float(item["abs_error"]) if item.get("abs_error") is not None else None,
                status=status,  # type: ignore[arg-type]
            )
        )
    return FaithfulnessSummary(
        passed=bool(raw.get("passed", False)),
        score=float(raw.get("score", 0.0)),
        matched_count=int(raw.get("matched_count", 0)),
        mismatched_count=int(raw.get("mismatched_count", 0)),
        fabricated_count=int(raw.get("fabricated_count", 0)),
        missing_core_citation=bool(raw.get("missing_core_citation", False)),
        structured_checks=checks,
    )


def _summarize_showcase_row(row: dict[str, Any], plan: dict[str, Any] | None) -> str:
    abstained = bool(row.get("abstained", False))
    reason = str(row.get("abstention_reason", "NONE"))
    cands = row.get("candidates") or []
    if abstained and not cands:
        unsupported = (plan or {}).get("unsupported_reason")
        if unsupported:
            return str(unsupported)
        return f"Query-level abstention triggered ({reason})."
    if abstained:
        return (
            f"Calibrated abstention triggered across all {len(cands)} verified candidates "
            f"(primary reason: {reason})."
        )
    if cands:
        c0 = cands[0]
        return (
            f"Verified {len(cands)} Held-Out test candidates; top candidate "
            f"{c0['conflict_id']} -> {c0['effective_label']} "
            f"(confidence={float(c0.get('confidence', 0.0)):.2f})."
        )
    return "No verified candidates available."


class ShowcaseRepository:
    """In-memory index of curated precomputed S4 showcase cases (strictly sanitized)."""

    def __init__(
        self,
        showcase_dir: Path,
        *,
        dataset_version: str = "v1.0-trainval",
        model_id: str = "qwen2.5vl:7b",
    ) -> None:
        self.showcase_dir = assert_runtime_path_allowed(showcase_dir)
        self.dataset_version = dataset_version
        self.model_id = model_id
        self._cases: dict[str, dict[str, Any]] = {}
        self._order: list[CuratedCaseSpec] = []
        self._load()

    def _load(self) -> None:
        pred_path = self.showcase_dir / "predictions_S4.jsonl"
        plan_path = self.showcase_dir / "planner_cache.jsonl"
        if not pred_path.is_file():
            return
        pred_path = assert_runtime_path_allowed(pred_path)

        raw_preds: dict[str, dict[str, Any]] = {}
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("query_id")
            if isinstance(qid, str):
                raw_preds[qid] = row

        raw_plans: dict[str, dict[str, Any]] = {}
        if plan_path.is_file():
            plan_path = assert_runtime_path_allowed(plan_path)
            for line in plan_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row.get("query_id")
                if isinstance(qid, str) and isinstance(row.get("plan"), dict):
                    raw_plans[qid] = row["plan"]

        for spec in CURATED_SHOWCASE_SPECS:
            raw = raw_preds.get(spec.case_id)
            if raw is None:
                continue
            clean_plan = sanitize_query_plan(raw_plans.get(spec.case_id))

            # Explicit runtime-only whitelist (strips all non-runtime annotation metadata).
            clean_cands: list[dict[str, Any]] = []
            for rc in raw.get("candidates") or []:
                cited_raw = rc.get("cited_telemetry") or {}
                clean_cited = {k: cited_raw.get(k) for k in _ALLOWED_CITED_KEYS}
                clean_cands.append(
                    {
                        "rank": int(rc["rank"]),
                        "sample_data_token": str(rc["sample_data_token"]),
                        "scene_token": str(rc["scene_token"]),
                        "conflict_id": str(rc["conflict_id"]),
                        "conflict_type": str(rc["conflict_type"]),
                        "raw_label": str(rc["raw_label"]),
                        "effective_label": str(rc["effective_label"]),
                        "calibrated_abstained": bool(rc.get("calibrated_abstained", False)),
                        "calibrated_abstention_reasons": list(
                            rc.get("calibrated_abstention_reasons") or []
                        ),
                        "confidence": float(rc.get("confidence", 0.0)),
                        "suspected_object_class": str(
                            rc.get("suspected_object_class", "none_or_unknown")
                        ),
                        "cited_telemetry": clean_cited,
                        "visual_evidence": str(rc.get("visual_evidence", "")),
                        "root_cause_summary": str(rc.get("root_cause_summary", "")),
                        "sotif_triggering_condition": str(
                            rc.get("sotif_triggering_condition", "")
                        ),
                        "faithfulness": _sanitize_faithfulness(rc.get("faithfulness")),
                        "latency_ms": float(rc.get("latency_ms", 0.0)),
                    }
                )

            raw_reason = str(raw.get("abstention_reason", "NONE"))
            stage_lat = {
                str(k): float(v) for k, v in (raw.get("stage_latencies_ms") or {}).items()
            }
            self._cases[spec.case_id] = {
                "spec": spec,
                "case_id": spec.case_id,
                "dataset_version": self.dataset_version,
                "query": str(raw["query_text"]),
                "regime": str(raw.get("regime", "")),
                "model_id": self.model_id,
                "abstained": bool(raw.get("abstained", False)),
                "abstention_reason": raw_reason,
                "summary": _summarize_showcase_row(
                    {**raw, "candidates": clean_cands}, clean_plan
                ),
                "query_plan": clean_plan,
                "candidates": clean_cands,
                "stage_latencies_ms": stage_lat,
                "total_latency_ms": float(raw.get("total_latency_ms", 0.0)),
            }
            self._order.append(spec)

    def count(self) -> int:
        return len(self._order)

    def list_summaries(
        self,
        channel_lookup: dict[str, str] | None = None,
    ) -> list[ShowcaseCaseSummary]:
        lookup = channel_lookup or {}
        summaries: list[ShowcaseCaseSummary] = []
        for spec in self._order:
            item = self._cases[spec.case_id]
            cands = item["candidates"]
            primary_channel: str | None = None
            primary_cf: str | None = None
            if cands:
                primary_cf = str(cands[0]["conflict_id"])
                primary_channel = lookup.get(str(cands[0]["sample_data_token"]))
            abs_reason: AbstentionReason = item["abstention_reason"]  # type: ignore[assignment]
            summaries.append(
                ShowcaseCaseSummary(
                    case_id=spec.case_id,
                    title=spec.title,
                    badge_label=spec.badge_label,
                    category=spec.category,
                    regime=item["regime"],
                    query_text=item["query"],
                    abstained=item["abstained"],
                    abstention_reason=abs_reason,
                    candidate_count=len(cands),
                    primary_channel=primary_channel,
                    primary_conflict_id=primary_cf,
                    total_latency_ms=item["total_latency_ms"],
                )
            )
        return summaries

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        return self._cases.get(case_id)

    def primary_tokens(self) -> list[str]:
        tokens: list[str] = []
        for spec in self._order:
            cands = self._cases[spec.case_id]["candidates"]
            if cands:
                tokens.append(str(cands[0]["sample_data_token"]))
        return tokens
