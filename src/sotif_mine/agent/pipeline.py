"""End-to-end Stage 2 Agentic SOTIF Triage Pipeline with calibrated abstention."""

from __future__ import annotations

import time
from pathlib import Path

from sotif_mine.agent.critic import VlmCritic, apply_calibrated_abstention
from sotif_mine.agent.ollama_client import OllamaClient
from sotif_mine.agent.planner import QueryPlanner
from sotif_mine.agent.schemas import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    AbstentionConfig,
    AbstentionReason,
    TriageCandidateResult,
    TriageResponse,
)
from sotif_mine.agent.verifier import DEFAULT_VERIFIER_CACHE_DIR, DeterministicGeometricVerifier
from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.retrieval import HybridRetriever, RRFConfig
from sotif_mine.retrieval.types import RetrievalHit


def _max_visual_similarity(hits: list[RetrievalHit]) -> float:
    """Return top frame-level visual similarity (fallback to ROI similarity if absent)."""
    best_frame = float("-inf")
    best_any = float("-inf")
    for h in hits:
        frame_val = h.source_scores.get("visual_frame")
        if frame_val is not None:
            best_frame = max(best_frame, float(frame_val))
        for key in ("visual_frame", "visual_roi"):
            val = h.source_scores.get(key)
            if val is not None:
                best_any = max(best_any, float(val))
    return best_frame if best_frame > float("-inf") else best_any


class AgenticTriagePipeline:
    """Orchestrates Planner -> Hybrid RRF -> Geometric Verifier -> VLM Critic."""

    def __init__(
        self,
        runtime_db_path: Path,
        lance_dir: Path,
        extracted_root: Path,
        *,
        verifier_cache_dir: Path | None = None,
        model: str = DEFAULT_VLM_MODEL,
        think: bool | None = DEFAULT_VLM_THINK,
        ollama_base_url: str | None = None,
        abstention_config: AbstentionConfig | None = None,
        rrf_config: RRFConfig | None = None,
        use_llm_planner: bool = True,
        retriever: HybridRetriever | None = None,
        planner: QueryPlanner | None = None,
        verifier: DeterministicGeometricVerifier | None = None,
        critic: VlmCritic | None = None,
    ) -> None:
        self.runtime_db_path = assert_runtime_path_allowed(runtime_db_path)
        self.lance_dir = assert_runtime_path_allowed(lance_dir)
        self.extracted_root = assert_runtime_path_allowed(extracted_root)
        self.verifier_cache_dir = assert_runtime_path_allowed(
            verifier_cache_dir if verifier_cache_dir is not None else DEFAULT_VERIFIER_CACHE_DIR
        )
        self.model = model
        self.think = think
        self.abstention_config = (
            abstention_config if abstention_config is not None else AbstentionConfig()
        )
        self.ollama_client = OllamaClient(base_url=ollama_base_url)

        self.retriever = (
            retriever
            if retriever is not None
            else HybridRetriever(
                runtime_db_path=self.runtime_db_path,
                lance_dir=self.lance_dir,
                rrf_config=rrf_config if rrf_config is not None else RRFConfig(),
            )
        )
        self.planner = (
            planner
            if planner is not None
            else QueryPlanner(
                self.ollama_client,
                model=self.model,
                think=self.think,
                use_llm=use_llm_planner,
            )
        )
        self.verifier = (
            verifier
            if verifier is not None
            else DeterministicGeometricVerifier(
                runtime_db_path=self.runtime_db_path,
                extracted_root=self.extracted_root,
                output_dir=self.verifier_cache_dir,
                abstention_config=self.abstention_config,
            )
        )
        self.critic = (
            critic
            if critic is not None
            else VlmCritic(
                self.ollama_client,
                model=self.model,
                think=self.think,
                grounded=True,
            )
        )

    def run(
        self,
        query: str,
        *,
        dataset_version: str = "v1.0-mini",
        allowed_scene_tokens: list[str] | None = None,
        top_k: int = 10,
        verify_top_n: int = 3,
        keep_alive: str | int = "5m",
    ) -> TriageResponse:
        """Execute full agentic triage for a natural-language SOTIF query."""
        t_total_start = time.perf_counter()
        stage_latencies: dict[str, float] = {}

        t0 = time.perf_counter()
        plan = self.planner.plan(
            query,
            dataset_version=dataset_version,
            allowed_scene_tokens=allowed_scene_tokens,
        )
        if plan.telemetry_filter.allowed_scene_tokens != allowed_scene_tokens:
            plan = plan.model_copy(
                update={
                    "telemetry_filter": plan.telemetry_filter.model_copy(
                        update={"allowed_scene_tokens": allowed_scene_tokens}
                    )
                }
            )
        stage_latencies["planner_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        if plan.query_intent == "unanswerable_or_out_of_corpus":
            total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            return TriageResponse(
                query=query,
                model_id=self.model,
                think_enabled=self.think,
                query_plan=plan,
                abstained=True,
                abstention_reason="OUT_OF_CORPUS_OR_NO_EVIDENCE",
                summary=(
                    plan.unsupported_reason
                    or "Query is outside supported runtime corpus/sensors."
                ),
                candidates=[],
                total_latency_ms=total_ms,
                stage_latencies_ms=stage_latencies,
            )

        t1 = time.perf_counter()
        rrf_cfg = self.retriever.rrf_config.model_copy(
            update={"require_telemetry_match": plan.require_telemetry_match}
        )
        hits = self.retriever.search(
            visual_query=plan.visual_query,
            telemetry_filter=plan.telemetry_filter,
            top_k=max(1, top_k),
            rrf_config=rrf_cfg,
        )
        stage_latencies["retrieval_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)

        if not hits:
            total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            return TriageResponse(
                query=query,
                model_id=self.model,
                think_enabled=self.think,
                query_plan=plan,
                abstained=True,
                abstention_reason="OUT_OF_CORPUS_OR_NO_EVIDENCE",
                summary="Zero matching frames returned by Hybrid RRF retrieval.",
                retrieval_hits=[],
                candidates=[],
                total_latency_ms=total_ms,
                stage_latencies_ms=stage_latencies,
            )

        check_vis_sim = (not plan.telemetry_filter.has_any_constraints()) or (
            self.abstention_config.apply_visual_sim_gate_when_no_conflict_filter
            and not plan.telemetry_filter.has_conflict_constraints()
            and plan.visual_query is not None
        )
        if check_vis_sim:
            max_sim = _max_visual_similarity(hits)
            if max_sim < self.abstention_config.min_visual_similarity:
                total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
                return TriageResponse(
                    query=query,
                    model_id=self.model,
                    think_enabled=self.think,
                    query_plan=plan,
                    abstained=True,
                    abstention_reason="LOW_RETRIEVAL_CONFIDENCE",
                    summary=(
                        f"Top visual similarity ({max_sim:.4f}) is below calibrated threshold "
                        f"({self.abstention_config.min_visual_similarity:.4f})."
                    ),
                    retrieval_hits=hits,
                    candidates=[],
                    total_latency_ms=total_ms,
                    stage_latencies_ms=stage_latencies,
                )

        t2 = time.perf_counter()
        candidates: list[TriageCandidateResult] = []
        verifier_ms_acc = 0.0
        critic_ms_acc = 0.0

        for hit in hits:
            if len(candidates) >= max(1, verify_top_n):
                break
            tv0 = time.perf_counter()
            try:
                packet = self.verifier.verify(
                    hit.sample_data_token,
                    target_conflict_id=hit.top_conflict_id,
                    preferred_conflict_types=plan.telemetry_filter.conflict_types,
                    render_images=True,
                )
            except ValueError:
                continue
            verifier_ms = (time.perf_counter() - tv0) * 1000.0
            verifier_ms_acc += verifier_ms

            assessment, critic_ms = self.critic.assess(
                packet,
                user_query=query,
                keep_alive=keep_alive,
            )
            critic_ms_acc += critic_ms

            eff_label, cal_abstained, cal_reasons = apply_calibrated_abstention(
                packet, assessment, self.abstention_config
            )
            candidates.append(
                TriageCandidateResult(
                    rank=len(candidates) + 1,
                    retrieval_hit=hit,
                    verification=packet,
                    critic=assessment,
                    effective_label=eff_label,
                    calibrated_abstained=cal_abstained,
                    calibrated_abstention_reasons=cal_reasons,
                    latency_ms=round(verifier_ms + critic_ms, 2),
                )
            )

        stage_latencies["verifier_ms"] = round(verifier_ms_acc, 2)
        stage_latencies["critic_ms"] = round(critic_ms_acc, 2)
        stage_latencies["verify_and_critic_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)

        if not candidates:
            total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            return TriageResponse(
                query=query,
                model_id=self.model,
                think_enabled=self.think,
                query_plan=plan,
                abstained=True,
                abstention_reason="OUT_OF_CORPUS_OR_NO_EVIDENCE",
                summary="Retrieved frames contained no verifiable projected conflict candidates.",
                retrieval_hits=hits,
                candidates=[],
                total_latency_ms=total_ms,
                stage_latencies_ms=stage_latencies,
            )

        all_abstained = all(c.calibrated_abstained for c in candidates)
        top_reason: AbstentionReason = "NONE"
        if all_abstained:
            top_reason = (
                candidates[0].calibrated_abstention_reasons[0]
                if candidates[0].calibrated_abstention_reasons
                else "HEAVY_OCCLUSION_OR_AMBIGUOUS"
            )
            summary = (
                f"Calibrated abstention triggered across all {len(candidates)} verified candidates "
                f"(primary reason: {top_reason})."
            )
        else:
            non_abstained = [c for c in candidates if not c.calibrated_abstained]
            top_c = non_abstained[0]
            summary = (
                f"Verified {len(candidates)} candidates ({len(non_abstained)} actionable); "
                f"top candidate {top_c.verification.target_conflict.conflict_id} -> "
                f"{top_c.effective_label} (confidence={top_c.critic.confidence:.2f})."
            )

        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
        return TriageResponse(
            query=query,
            model_id=self.model,
            think_enabled=self.think,
            query_plan=plan,
            abstained=all_abstained,
            abstention_reason=top_reason,
            summary=summary,
            retrieval_hits=hits,
            candidates=candidates,
            total_latency_ms=total_ms,
            stage_latencies_ms=stage_latencies,
        )
