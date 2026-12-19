"""Hybrid Reciprocal Rank Fusion (RRF) retriever combining SigLIP2 and DuckDB SQL."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.indexing.siglip_indexer import DEFAULT_SIGLIP_MODEL_ID
from sotif_mine.retrieval.sql_telemetry import SqlTelemetryRetriever
from sotif_mine.retrieval.types import RetrievalHit, RRFConfig, TelemetryFilter
from sotif_mine.retrieval.visual import TextEncoder, VisualRetriever

_FRAME_EGO_KEYS: tuple[str, ...] = (
    "timestamp",
    "mean_luma",
    "glare_ratio",
    "dark_pixel_ratio",
    "blur_laplacian",
    "ego_speed_mps",
    "ego_yaw_rate_rad_s",
    "ego_accel_mps2",
)


def fuse_reciprocal_rank(
    ranked_lists: Mapping[str, Sequence[RetrievalHit]],
    weights: Mapping[str, float],
    *,
    rrf_k: int = 60,
    allowed_tokens: set[str] | None = None,
) -> list[tuple[str, float, dict[str, int], dict[str, float]]]:
    """Fuse ranked lists using weighted Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    ranks_by_tok: dict[str, dict[str, int]] = {}
    raw_scores_by_tok: dict[str, dict[str, float]] = {}

    for modality, hits in ranked_lists.items():
        weight = float(weights.get(modality, 0.0))
        if weight <= 0.0:
            continue
        for hit in hits:
            tok = hit.sample_data_token
            if allowed_tokens is not None and tok not in allowed_tokens:
                continue
            scores[tok] = scores.get(tok, 0.0) + weight / (rrf_k + hit.rank)
            ranks_by_tok.setdefault(tok, {})[modality] = hit.rank
            raw_scores_by_tok.setdefault(tok, {})[modality] = hit.score

    ordered = sorted(scores.items(), key=lambda kv: (-round(kv[1], 10), kv[0]))
    return [
        (tok, round(score, 8), ranks_by_tok[tok], raw_scores_by_tok[tok])
        for tok, score in ordered
    ]


class HybridRetriever:
    """Hybrid retriever fusing Stage 2 CPU SigLIP2 visual search and DuckDB SQL."""

    def __init__(
        self,
        runtime_db_path: Path,
        lance_dir: Path,
        *,
        model_id: str = DEFAULT_SIGLIP_MODEL_ID,
        rrf_config: RRFConfig | None = None,
        text_encoder: TextEncoder | None = None,
    ) -> None:
        self.runtime_db_path = assert_runtime_path_allowed(runtime_db_path)
        self.lance_dir = assert_runtime_path_allowed(lance_dir)
        self.rrf_config = rrf_config if rrf_config is not None else RRFConfig()
        self.visual = VisualRetriever(
            lance_dir=self.lance_dir,
            runtime_db_path=self.runtime_db_path,
            model_id=model_id,
            text_encoder=text_encoder,
        )
        self.sql = SqlTelemetryRetriever(runtime_db_path=self.runtime_db_path)

    def search(
        self,
        visual_query: str | None = None,
        telemetry_filter: TelemetryFilter | None = None,
        top_k: int = 20,
        *,
        rrf_config: RRFConfig | None = None,
    ) -> list[RetrievalHit]:
        """Run hybrid RRF retrieval over SigLIP2 (frame + ROI) and DuckDB telemetry."""
        if top_k <= 0:
            return []

        cfg = rrf_config if rrf_config is not None else self.rrf_config
        tf = telemetry_filter if telemetry_filter is not None else TelemetryFilter()
        pool_k = max(cfg.min_candidate_pool, top_k * cfg.candidate_pool_multiplier)
        clean_query = (visual_query or "").strip()

        ranked_lists: dict[str, list[RetrievalHit]] = {}
        hit_lookup: dict[tuple[str, str], RetrievalHit] = {}

        if clean_query:
            frame_hits = self.visual.search_frames(
                clean_query,
                top_k=pool_k,
                dataset_version=tf.dataset_version,
                channels=tf.channels,
                allowed_scene_tokens=tf.allowed_scene_tokens,
            )
            ranked_lists["visual_frame"] = frame_hits
            for h in frame_hits:
                hit_lookup[("visual_frame", h.sample_data_token)] = h

            if cfg.include_roi_visual:
                roi_hits = self.visual.search_rois(
                    clean_query,
                    top_k=pool_k,
                    dataset_version=tf.dataset_version,
                    channels=tf.channels,
                    conflict_types=tf.conflict_types,
                    allowed_scene_tokens=tf.allowed_scene_tokens,
                    deduplicate_frames=True,
                )
                ranked_lists["visual_roi"] = roi_hits
                for h in roi_hits:
                    hit_lookup[("visual_roi", h.sample_data_token)] = h

        has_sql_constraints = tf.has_any_constraints()
        run_sql = has_sql_constraints or cfg.force_sql or not clean_query
        allowed_tokens: set[str] | None = None

        if run_sql:
            sql_limit = (
                max(pool_k, 10000)
                if (cfg.require_telemetry_match and has_sql_constraints)
                else pool_k
            )
            sql_hits = self.sql.search(tf, top_k=sql_limit)
            ranked_lists["sql_telemetry"] = sql_hits
            for h in sql_hits:
                hit_lookup[("sql_telemetry", h.sample_data_token)] = h
            if cfg.require_telemetry_match and has_sql_constraints:
                allowed_tokens = {h.sample_data_token for h in sql_hits}
                if not allowed_tokens:
                    return []

        weights = {
            "visual_frame": cfg.weight_frame_visual,
            "visual_roi": cfg.weight_roi_visual,
            "sql_telemetry": cfg.weight_telemetry_sql,
        }
        fused = fuse_reciprocal_rank(
            ranked_lists,
            weights,
            rrf_k=cfg.rrf_k,
            allowed_tokens=allowed_tokens,
        )[:top_k]

        top_tokens = [tok for tok, _, _, _ in fused]
        meta_by_tok = self.sql.fetch_frame_metadata(top_tokens)

        results: list[RetrievalHit] = []
        for idx, (tok, score, src_ranks, src_scores) in enumerate(fused, start=1):
            sql_hit = hit_lookup.get(("sql_telemetry", tok))
            roi_hit = hit_lookup.get(("visual_roi", tok))
            frame_hit = hit_lookup.get(("visual_frame", tok))
            db_meta: dict[str, Any] = meta_by_tok.get(tok, {})

            ref_hit = sql_hit or frame_hit or roi_hit
            assert ref_hit is not None

            top_conflict_id = (
                sql_hit.top_conflict_id
                if sql_hit and sql_hit.top_conflict_id
                else (
                    roi_hit.top_conflict_id
                    if roi_hit and roi_hit.top_conflict_id
                    else db_meta.get("top_conflict_id")
                )
            )
            top_conflict_type = (
                sql_hit.top_conflict_type
                if sql_hit and sql_hit.top_conflict_type
                else (
                    roi_hit.top_conflict_type
                    if roi_hit and roi_hit.top_conflict_type
                    else db_meta.get("top_conflict_type")
                )
            )
            matched_count = (
                sql_hit.matched_conflict_count
                if sql_hit is not None
                else int(db_meta.get("matched_conflict_count", 0))
            )

            telemetry: dict[str, Any] = {}
            db_tel = db_meta.get("telemetry", {})
            if sql_hit is not None:
                telemetry.update(sql_hit.telemetry)
            elif roi_hit is not None and roi_hit.top_conflict_id != db_meta.get("top_conflict_id"):
                for k in _FRAME_EGO_KEYS:
                    if k in db_tel:
                        telemetry[k] = db_tel[k]
                for k, v in roi_hit.telemetry.items():
                    if v is not None:
                        telemetry[k] = v
            else:
                telemetry.update(db_tel)
                if roi_hit is not None:
                    for k, v in roi_hit.telemetry.items():
                        if v is not None and k not in telemetry:
                            telemetry[k] = v

            filename = ref_hit.filename or str(db_meta.get("filename", ""))
            results.append(
                RetrievalHit(
                    rank=idx,
                    sample_data_token=tok,
                    sample_token=ref_hit.sample_token,
                    scene_token=ref_hit.scene_token,
                    dataset_version=ref_hit.dataset_version,
                    channel=ref_hit.channel,
                    filename=filename,
                    score=score,
                    retrieval_mode="hybrid_rrf",
                    top_conflict_id=top_conflict_id,
                    top_conflict_type=top_conflict_type,
                    source_ranks=src_ranks,
                    source_scores=src_scores,
                    matched_conflict_count=matched_count,
                    telemetry=telemetry,
                )
            )
        return results
