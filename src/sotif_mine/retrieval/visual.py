"""Stage 2 CPU-only SigLIP2 text encoder and LanceDB visual retriever."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import lancedb
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, SiglipTextModel

from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.indexing.siglip_indexer import (
    DEFAULT_SIGLIP_MODEL_ID,
    FRAME_VECTORS_TABLE,
    ROI_VECTORS_TABLE,
)
from sotif_mine.retrieval.types import RetrievalHit


class TextEncoder(Protocol):
    """Protocol for Stage 2 CPU-only text embedding encoders."""

    device_str: str

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single query string into an L2-normalized float32 vector."""

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a batch of query strings into L2-normalized `(N, D)` float32 vectors."""


class CpuSiglipTextEncoder:
    """Stage 2 frozen SigLIP2 text encoder pinned strictly to CPU (0 MB CUDA VRAM)."""

    def __init__(self, model_id: str = DEFAULT_SIGLIP_MODEL_ID) -> None:
        self.model_id = model_id
        self.device = torch.device("cpu")
        self.device_str = "cpu"

        cfg = AutoConfig.from_pretrained(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if getattr(cfg, "model_type", "") == "siglip":
            self.model: Any = SiglipTextModel.from_pretrained(model_id)
            self._is_text_only = True
        else:
            self.model = AutoModel.from_pretrained(model_id)
            self._is_text_only = False

        self.model.eval()
        self.model.to(self.device)
        text_cfg = getattr(cfg, "text_config", cfg)
        self.max_length = int(getattr(text_cfg, "max_position_embeddings", 64))
        self.embedding_dim = int(getattr(text_cfg, "hidden_size", 768))
        self.assert_cpu_only()

    def assert_cpu_only(self) -> None:
        """Verify all model parameters and buffers reside strictly on CPU."""
        for param in self.model.parameters():
            if param.device.type != "cpu":
                raise RuntimeError(
                    f"CpuSiglipTextEncoder parameter found on {param.device}, expected cpu"
                )
        for buf in self.model.buffers():
            if buf.device.type != "cpu":
                raise RuntimeError(
                    f"CpuSiglipTextEncoder buffer found on {buf.device}, expected cpu"
                )

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        lowercase: bool = True,
    ) -> np.ndarray:
        """Encode query strings on CPU into L2-normalized `(N, D)` float32 vectors."""
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        prepared = [str(t).strip().lower() if lowercase else str(t).strip() for t in texts]
        inputs = self.tokenizer(
            prepared,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        cpu_inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            if self._is_text_only:
                out = self.model(**cpu_inputs)
            else:
                out = self.model.get_text_features(**cpu_inputs)

            if isinstance(out, torch.Tensor):
                feats = out
            elif hasattr(out, "pooler_output") and out.pooler_output is not None:
                feats = out.pooler_output
            else:
                feats = out[0]

            feats = feats.float()
            feats = F.normalize(feats, p=2, dim=-1, eps=1e-12)
            return feats.numpy().astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single query string on CPU into a 1D `(D,)` float32 vector."""
        return self.encode_texts([text])[0]


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _build_lance_where(
    *,
    dataset_version: str | None = None,
    channels: Sequence[str] | None = None,
    channel_col: str = "channel",
    conflict_types: Sequence[str] | None = None,
    allowed_scene_tokens: Sequence[str] | None = None,
) -> str | None:
    clauses: list[str] = []
    if dataset_version is not None:
        clauses.append(f"dataset_version = {_sql_quote(dataset_version)}")
    if channels:
        quoted = ", ".join(_sql_quote(c) for c in channels)
        clauses.append(f"{channel_col} IN ({quoted})")
    if conflict_types:
        quoted = ", ".join(_sql_quote(c) for c in conflict_types)
        clauses.append(f"conflict_type IN ({quoted})")
    if allowed_scene_tokens is not None:
        if not allowed_scene_tokens:
            return "1 = 0"
        quoted = ", ".join(_sql_quote(s) for s in allowed_scene_tokens)
        clauses.append(f"scene_token IN ({quoted})")
    return " AND ".join(clauses) if clauses else None


class VisualRetriever:
    """Disk-backed LanceDB visual retriever powered by CPU-only SigLIP2 text encoding."""

    def __init__(
        self,
        lance_dir: Path,
        runtime_db_path: Path | None = None,
        *,
        model_id: str = DEFAULT_SIGLIP_MODEL_ID,
        text_encoder: TextEncoder | None = None,
    ) -> None:
        self.lance_dir = assert_runtime_path_allowed(lance_dir)
        self.runtime_db_path = (
            assert_runtime_path_allowed(runtime_db_path) if runtime_db_path is not None else None
        )
        self.model_id = model_id
        self._text_encoder = text_encoder
        self._db: lancedb.DBConnection | None = None

    @property
    def text_encoder(self) -> TextEncoder:
        """Lazily initialize the CPU-only text encoder."""
        if self._text_encoder is None:
            self._text_encoder = CpuSiglipTextEncoder(model_id=self.model_id)
        return self._text_encoder

    def _connect(self) -> lancedb.DBConnection:
        if self._db is None:
            self._db = lancedb.connect(str(self.lance_dir))
        return self._db

    def _open_table_if_exists(self, table_name: str) -> Any | None:
        db = self._connect()
        if not db.table_exists([table_name]):
            return None
        return db.open_table(table_name)

    def search_frames(
        self,
        query_text: str,
        top_k: int = 20,
        *,
        dataset_version: str | None = None,
        channels: Sequence[str] | None = None,
        allowed_scene_tokens: Sequence[str] | None = None,
    ) -> list[RetrievalHit]:
        """Search full camera frame embeddings in `frame_vectors`."""
        if top_k <= 0 or not query_text.strip():
            return []
        table = self._open_table_if_exists(FRAME_VECTORS_TABLE)
        if table is None or table.count_rows() == 0:
            return []

        q_vec = self.text_encoder.encode_text(query_text).tolist()
        where_pred = _build_lance_where(
            dataset_version=dataset_version,
            channels=channels,
            channel_col="channel",
            allowed_scene_tokens=allowed_scene_tokens,
        )
        query = table.search(q_vec).metric("cosine")
        if where_pred is not None:
            query = query.where(where_pred, prefilter=True)
        rows = query.limit(top_k).to_list()

        scored_rows: list[tuple[float, str, dict[str, Any]]] = []
        for r in rows:
            dist = float(r.get("_distance", 1.0))
            sim = 1.0 - dist
            scored_rows.append((sim, str(r["sample_data_token"]), r))

        scored_rows.sort(key=lambda item: (-round(item[0], 7), item[1]))
        hits: list[RetrievalHit] = []
        for idx, (sim, sd_tok, r) in enumerate(scored_rows[:top_k], start=1):
            hits.append(
                RetrievalHit(
                    rank=idx,
                    sample_data_token=sd_tok,
                    sample_token=str(r["sample_token"]),
                    scene_token=str(r["scene_token"]),
                    dataset_version=str(r["dataset_version"]),
                    channel=str(r["channel"]),
                    filename=str(r["filename"]),
                    score=round(sim, 6),
                    retrieval_mode="visual_frame",
                    source_ranks={"visual_frame": idx},
                    source_scores={"visual_frame": round(sim, 6)},
                    telemetry={"timestamp": int(r["timestamp"])},
                )
            )
        return hits

    def search_rois(
        self,
        query_text: str,
        top_k: int = 20,
        *,
        dataset_version: str | None = None,
        channels: Sequence[str] | None = None,
        conflict_types: Sequence[str] | None = None,
        allowed_scene_tokens: Sequence[str] | None = None,
        deduplicate_frames: bool = False,
    ) -> list[RetrievalHit]:
        """Search salient conflict-ROI crop embeddings in `roi_vectors`."""
        if top_k <= 0 or not query_text.strip():
            return []
        table = self._open_table_if_exists(ROI_VECTORS_TABLE)
        if table is None or table.count_rows() == 0:
            return []

        q_vec = self.text_encoder.encode_text(query_text).tolist()
        where_pred = _build_lance_where(
            dataset_version=dataset_version,
            channels=channels,
            channel_col="camera_channel",
            conflict_types=conflict_types,
            allowed_scene_tokens=allowed_scene_tokens,
        )
        fetch_k = max(top_k * 4, 40) if deduplicate_frames else top_k
        query = table.search(q_vec).metric("cosine")
        if where_pred is not None:
            query = query.where(where_pred, prefilter=True)
        rows = query.limit(fetch_k).to_list()

        scored_rows: list[tuple[float, str, str, dict[str, Any]]] = []
        for r in rows:
            dist = float(r.get("_distance", 1.0))
            sim = 1.0 - dist
            scored_rows.append((sim, str(r["sample_data_token"]), str(r["conflict_id"]), r))

        scored_rows.sort(key=lambda item: (-round(item[0], 7), item[1], item[2]))

        if deduplicate_frames:
            deduped: list[tuple[float, str, str, dict[str, Any]]] = []
            seen_frames: set[str] = set()
            for item in scored_rows:
                if item[1] in seen_frames:
                    continue
                seen_frames.add(item[1])
                deduped.append(item)
            scored_rows = deduped

        hits: list[RetrievalHit] = []
        for idx, (sim, sd_tok, cf_id, r) in enumerate(scored_rows[:top_k], start=1):
            hits.append(
                RetrievalHit(
                    rank=idx,
                    sample_data_token=sd_tok,
                    sample_token=str(r["sample_token"]),
                    scene_token=str(r["scene_token"]),
                    dataset_version=str(r["dataset_version"]),
                    channel=str(r["camera_channel"]),
                    filename="",
                    score=round(sim, 6),
                    retrieval_mode="visual_roi",
                    top_conflict_id=cf_id,
                    top_conflict_type=str(r["conflict_type"]),
                    source_ranks={"visual_roi": idx},
                    source_scores={"visual_roi": round(sim, 6)},
                    matched_conflict_count=1,
                    telemetry={
                        "class_name": r.get("class_name"),
                        "salience_score": float(r["salience_score"]),
                        "roi_x1": float(r["roi_x1"]),
                        "roi_y1": float(r["roi_y1"]),
                        "roi_x2": float(r["roi_x2"]),
                        "roi_y2": float(r["roi_y2"]),
                        "range_m": r.get("range_m"),
                        "speed_comp_mps": r.get("speed_comp_mps"),
                        "max_rcs": r.get("max_rcs"),
                        "det_score": r.get("det_score"),
                    },
                )
            )
        return hits

    def search(
        self,
        query_text: str,
        top_k: int = 20,
        *,
        include_rois: bool = False,
        frame_weight: float = 1.0,
        roi_weight: float = 0.75,
        rrf_k: int = 60,
        dataset_version: str | None = None,
        channels: Sequence[str] | None = None,
        conflict_types: Sequence[str] | None = None,
        allowed_scene_tokens: Sequence[str] | None = None,
    ) -> list[RetrievalHit]:
        """Search visual embeddings (frames only for B1, or frame+ROI RRF when requested)."""
        if not include_rois:
            return self.search_frames(
                query_text,
                top_k=top_k,
                dataset_version=dataset_version,
                channels=channels,
                allowed_scene_tokens=allowed_scene_tokens,
            )

        pool_k = max(top_k * 4, 60)
        frame_hits = self.search_frames(
            query_text,
            top_k=pool_k,
            dataset_version=dataset_version,
            channels=channels,
            allowed_scene_tokens=allowed_scene_tokens,
        )
        roi_hits = self.search_rois(
            query_text,
            top_k=pool_k,
            dataset_version=dataset_version,
            channels=channels,
            conflict_types=conflict_types,
            allowed_scene_tokens=allowed_scene_tokens,
            deduplicate_frames=True,
        )

        rrf_scores: dict[str, float] = {}
        ranks_by_tok: dict[str, dict[str, int]] = {}
        scores_by_tok: dict[str, dict[str, float]] = {}
        best_frame: dict[str, RetrievalHit] = {}
        best_roi: dict[str, RetrievalHit] = {}

        for hit in frame_hits:
            tok = hit.sample_data_token
            rrf_scores[tok] = rrf_scores.get(tok, 0.0) + frame_weight / (rrf_k + hit.rank)
            ranks_by_tok.setdefault(tok, {})["visual_frame"] = hit.rank
            scores_by_tok.setdefault(tok, {})["visual_frame"] = hit.score
            best_frame[tok] = hit

        for hit in roi_hits:
            tok = hit.sample_data_token
            rrf_scores[tok] = rrf_scores.get(tok, 0.0) + roi_weight / (rrf_k + hit.rank)
            ranks_by_tok.setdefault(tok, {})["visual_roi"] = hit.rank
            scores_by_tok.setdefault(tok, {})["visual_roi"] = hit.score
            best_roi[tok] = hit

        ordered = sorted(rrf_scores.items(), key=lambda kv: (-round(kv[1], 10), kv[0]))
        fused: list[RetrievalHit] = []
        for idx, (tok, rrf_val) in enumerate(ordered[:top_k], start=1):
            base = best_frame.get(tok) or best_roi[tok]
            roi_hit = best_roi.get(tok)
            fused.append(
                RetrievalHit(
                    rank=idx,
                    sample_data_token=tok,
                    sample_token=base.sample_token,
                    scene_token=base.scene_token,
                    dataset_version=base.dataset_version,
                    channel=base.channel,
                    filename=base.filename,
                    score=round(rrf_val, 8),
                    retrieval_mode="visual_combined",
                    top_conflict_id=roi_hit.top_conflict_id if roi_hit else None,
                    top_conflict_type=roi_hit.top_conflict_type if roi_hit else None,
                    source_ranks=ranks_by_tok[tok],
                    source_scores=scores_by_tok[tok],
                    matched_conflict_count=1 if roi_hit else 0,
                    telemetry=roi_hit.telemetry if roi_hit else base.telemetry,
                )
            )
        return fused
