"""Stage 1 frozen SigLIP2 image/ROI indexer into disk-backed LanceDB."""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import duckdb
import lancedb
import numpy as np
import psutil
import pyarrow as pa
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModel, SiglipVisionModel

from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.ingest.schema import init_runtime_schema

DEFAULT_SIGLIP_MODEL_ID = "google/siglip2-base-patch16-384"
FRAME_VECTORS_TABLE = "frame_vectors"
ROI_VECTORS_TABLE = "roi_vectors"
DEFAULT_MAX_ROIS_PER_FRAME = 4
ALLOWED_ROI_CONFLICT_TYPES: tuple[str, str] = (
    "UNMATCHED_RADAR_IN_FRUSTUM",
    "UNMATCHED_CAMERA_DETECTION",
)
VRU_CLASSES: frozenset[str] = frozenset({"pedestrian", "bicycle", "motorcycle"})


def frame_vectors_schema(dim: int) -> pa.Schema:
    """Return the Arrow schema for the LanceDB `frame_vectors` table."""
    return pa.schema(
        [
            pa.field("sample_data_token", pa.string()),
            pa.field("sample_token", pa.string()),
            pa.field("scene_token", pa.string()),
            pa.field("dataset_version", pa.string()),
            pa.field("channel", pa.string()),
            pa.field("timestamp", pa.int64()),
            pa.field("filename", pa.string()),
            pa.field("model_id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def roi_vectors_schema(dim: int) -> pa.Schema:
    """Return the Arrow schema for the LanceDB `roi_vectors` table."""
    return pa.schema(
        [
            pa.field("conflict_id", pa.string()),
            pa.field("sample_data_token", pa.string()),
            pa.field("sample_token", pa.string()),
            pa.field("scene_token", pa.string()),
            pa.field("dataset_version", pa.string()),
            pa.field("camera_channel", pa.string()),
            pa.field("conflict_type", pa.string()),
            pa.field("class_name", pa.string(), nullable=True),
            pa.field("salience_score", pa.float32()),
            pa.field("roi_x1", pa.float32()),
            pa.field("roi_y1", pa.float32()),
            pa.field("roi_x2", pa.float32()),
            pa.field("roi_y2", pa.float32()),
            pa.field("range_m", pa.float32(), nullable=True),
            pa.field("speed_comp_mps", pa.float32(), nullable=True),
            pa.field("max_rcs", pa.float32(), nullable=True),
            pa.field("det_score", pa.float32(), nullable=True),
            pa.field("model_id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ]
    )


def compute_conflict_salience(conflict: Mapping[str, Any]) -> float:
    """Compute deterministic observable salience for a runtime conflict candidate.

    Prioritizes near/mid-range, valid, moving, higher-RCS `UNMATCHED_RADAR_IN_FRUSTUM`
    and confident/VRU `UNMATCHED_CAMERA_DETECTION`. Excludes `CROSS_MODAL_MATCH` (0.0).
    """
    ctype = str(conflict.get("conflict_type") or "")
    if ctype == "UNMATCHED_RADAR_IN_FRUSTUM":
        raw_range = conflict.get("range_m")
        range_m = float(raw_range) if raw_range is not None else 80.0
        range_score = max(0.0, 1.0 - max(0.0, range_m - 5.0) / 75.0)

        pts = max(1, int(conflict.get("cluster_point_count") or 1))
        valid_pts = max(0, int(conflict.get("valid_point_count") or 0))
        valid_ratio = min(1.0, valid_pts / float(pts))
        dom_invalid = conflict.get("dominant_invalid_state")
        valid_bonus = 0.35 * valid_ratio + (0.15 if dom_invalid == 0 else 0.0)

        speed = abs(float(conflict.get("speed_comp_mps") or 0.0))
        motion_score = min(1.0, speed / 5.0)

        raw_rcs = conflict.get("max_rcs")
        rcs = float(raw_rcs) if raw_rcs is not None else -10.0
        rcs_score = float(np.clip((rcs + 10.0) / 35.0, 0.0, 1.0))

        pts_score = min(1.0, float(pts - 1) / 3.0)
        return round(
            1.0 * range_score
            + valid_bonus
            + 0.30 * motion_score
            + 0.20 * rcs_score
            + 0.10 * pts_score,
            6,
        )

    if ctype == "UNMATCHED_CAMERA_DETECTION":
        det_score = float(np.clip(float(conflict.get("det_score") or 0.0), 0.0, 1.0))
        roi_w = max(
            0.0, float(conflict.get("roi_x2") or 0.0) - float(conflict.get("roi_x1") or 0.0)
        )
        roi_h = max(
            0.0, float(conflict.get("roi_y2") or 0.0) - float(conflict.get("roi_y1") or 0.0)
        )
        area_score = min(1.0, math.sqrt(roi_w * roi_h) / 250.0)
        cls_name = conflict.get("class_name")
        vru_bonus = 0.25 if cls_name in VRU_CLASSES else 0.0
        return round(0.85 + 0.65 * det_score + 0.25 * area_score + vru_bonus, 6)

    return 0.0


def select_salient_conflicts(
    conflicts: Sequence[Mapping[str, Any]],
    max_rois_per_frame: int = DEFAULT_MAX_ROIS_PER_FRAME,
    min_roi_px: float = 4.0,
) -> list[dict[str, Any]]:
    """Filter to non-match observable conflicts and keep top-K per frame deterministically."""
    if max_rois_per_frame <= 0:
        return []

    scored: list[dict[str, Any]] = []
    for item in conflicts:
        ctype = str(item.get("conflict_type") or "")
        if ctype not in ALLOWED_ROI_CONFLICT_TYPES:
            continue
        x1 = float(item.get("roi_x1") or 0.0)
        y1 = float(item.get("roi_y1") or 0.0)
        x2 = float(item.get("roi_x2") or 0.0)
        y2 = float(item.get("roi_y2") or 0.0)
        if (x2 - x1) < min_roi_px or (y2 - y1) < min_roi_px:
            continue
        row = dict(item)
        row["salience_score"] = compute_conflict_salience(row)
        scored.append(row)

    scored.sort(key=lambda r: (-float(r["salience_score"]), str(r["conflict_id"])))
    return scored[:max_rois_per_frame]


def crop_roi_image(
    img: Image.Image,
    roi_x1: float,
    roi_y1: float,
    roi_x2: float,
    roi_y2: float,
) -> Image.Image | None:
    """Safely clamp and crop an ROI sub-image from a PIL RGB image."""
    w, h = img.size
    ix1 = max(0, min(w, int(math.floor(roi_x1))))
    iy1 = max(0, min(h, int(math.floor(roi_y1))))
    ix2 = max(0, min(w, int(math.ceil(roi_x2))))
    iy2 = max(0, min(h, int(math.ceil(roi_y2))))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return img.crop((ix1, iy1, ix2, iy2))


class ImageEncoder(Protocol):
    """Protocol for image embedding encoders (real SigLIP2 or deterministic test stubs)."""

    embedding_dim: int
    device_str: str

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Encode a batch of PIL RGB images into L2-normalized float32 embeddings."""


class GpuSiglipImageEncoder:
    """Stage 1 frozen SigLIP2 vision encoder (CUDA fp16 when available)."""

    def __init__(
        self,
        model_id: str = DEFAULT_SIGLIP_MODEL_ID,
        *,
        fp16: bool = True,
    ) -> None:
        self.model_id = model_id
        self.use_cuda = torch.cuda.is_available()
        self.fp16 = bool(fp16 and self.use_cuda)
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        self.device_str = str(self.device)

        if self.use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

        cfg = AutoConfig.from_pretrained(model_id)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        if getattr(cfg, "model_type", "") == "siglip":
            self.model: Any = SiglipVisionModel.from_pretrained(model_id)
            self._is_vision_only = True
        else:
            self.model = AutoModel.from_pretrained(model_id)
            self._is_vision_only = False

        self.model.eval()
        self.model.to(self.device)
        vision_cfg = getattr(cfg, "vision_config", cfg)
        self.embedding_dim = int(getattr(vision_cfg, "hidden_size", 768))

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Encode RGB PIL images into L2-normalized `(N, D)` float32 embeddings."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        inputs = self.processor(images=list(images), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            if self.use_cuda and self.fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = self._forward_features(inputs)
            else:
                feats = self._forward_features(inputs)

            feats = feats.float()
            feats = F.normalize(feats, p=2, dim=-1, eps=1e-12)
            return feats.detach().cpu().numpy().astype(np.float32)

    def _forward_features(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self._is_vision_only:
            out = self.model(**inputs)
        else:
            out = self.model.get_image_features(**inputs)
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out[0]

    def close(self) -> None:
        """Release model weights and clear CUDA cache."""
        del self.model
        del self.processor
        gc.collect()
        if self.use_cuda:
            torch.cuda.empty_cache()


@dataclass(frozen=True)
class IndexingSummary:
    """Summary of Stage 1 SigLIP2 frame + capped conflict-ROI indexing."""

    dataset_version: str
    model_id: str
    device: str
    fp16: bool
    embedding_dim: int
    max_rois_per_frame: int
    frames_indexed: int
    rois_indexed: int
    total_observable_conflicts: int
    excluded_cross_modal_matches: int
    peak_vram_mb: float
    peak_vram_reserved_mb: float
    peak_rss_mb: float
    elapsed_sec: float
    lance_dir: str
    scenes_skipped: int = 0


def _sql_escape(value: str) -> str:
    return value.replace("'", "''")


def _safe_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_") or "default"


def _table_exists(db: lancedb.DBConnection, table_name: str) -> bool:
    return bool(db.table_exists([table_name]))


def _load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _load_index_checkpoint(
    ckpt_path: Path,
    *,
    version: str,
    model_id: str,
    max_rois_per_frame: int,
) -> list[str]:
    if not ckpt_path.is_file():
        return []
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (
            data.get("version") == version
            and data.get("model_id") == model_id
            and int(data.get("max_rois_per_frame", -1)) == int(max_rois_per_frame)
            and isinstance(data.get("completed_scenes"), list)
        ):
            return [str(s) for s in data["completed_scenes"]]
    except Exception:  # noqa: BLE001
        return []
    return []


def _write_index_checkpoint(
    ckpt_path: Path,
    *,
    version: str,
    model_id: str,
    max_rois_per_frame: int,
    completed_scenes: list[str],
) -> None:
    tmp_path = ckpt_path.with_suffix(".json.tmp")
    payload = {
        "version": version,
        "model_id": model_id,
        "max_rois_per_frame": int(max_rois_per_frame),
        "completed_scenes": completed_scenes,
    }
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, ckpt_path)


def _encode_batched(
    encoder: ImageEncoder,
    items: Sequence[tuple[dict[str, Any], Image.Image]],
    batch_size: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    step = max(1, batch_size)
    for start in range(0, len(items), step):
        chunk = items[start : start + step]
        imgs = [pair[1] for pair in chunk]
        vecs = encoder.encode_images(imgs)
        for (meta, _im), vec in zip(chunk, vecs, strict=True):
            row = dict(meta)
            row["vector"] = vec.astype(np.float32).tolist()
            rows.append(row)
    return rows


def _count_version_rows(table: lancedb.table.Table | None, version_pred: str) -> int:
    if table is None:
        return 0
    try:
        return int(table.count_rows(filter=version_pred))
    except TypeError:
        tbl = table.to_arrow()
        if tbl.num_rows == 0:
            return 0
        # Fallback filter if LanceDB version does not accept filter= in count_rows
        return len(table.search().where(version_pred).to_list())


def index_siglip_embeddings(
    extracted_root: Path,
    runtime_db_path: Path,
    lance_dir: Path,
    version: str,
    *,
    model_id: str = DEFAULT_SIGLIP_MODEL_ID,
    batch_size: int = 16,
    roi_batch_size: int = 32,
    max_rois_per_frame: int = DEFAULT_MAX_ROIS_PER_FRAME,
    fp16: bool = True,
    max_frames: int | None = None,
    flush_interval_frames: int = 128,
    overwrite: bool = False,
    resume: bool = False,
    checkpoint_scenes: int = 5,
    num_io_workers: int = 4,
    encoder: ImageEncoder | None = None,
) -> IndexingSummary:
    """Index full camera frames and top-K salient conflict ROIs into disk-backed LanceDB."""
    if max_rois_per_frame < 1:
        raise ValueError(f"max_rois_per_frame must be >= 1, got {max_rois_per_frame}")
    _ = flush_interval_frames

    safe_db_path = assert_runtime_path_allowed(runtime_db_path)
    safe_lance_dir = assert_runtime_path_allowed(lance_dir)
    safe_lance_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    proc = psutil.Process()
    peak_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    conn = duckdb.connect(str(safe_db_path), read_only=True)
    try:
        init_runtime_schema_check = conn.execute(
            """
            SELECT COUNT(*) FROM information_schema.tables
            WHERE table_name IN ('camera_frames', 'projected_conflicts');
            """
        ).fetchone()
        if init_runtime_schema_check is None or int(init_runtime_schema_check[0]) < 2:
            conn.close()
            rw_conn = duckdb.connect(str(safe_db_path))
            try:
                init_runtime_schema(rw_conn)
            finally:
                rw_conn.close()
            conn = duckdb.connect(str(safe_db_path), read_only=True)

        frame_rows = conn.execute(
            """
            SELECT
                sample_data_token, sample_token, scene_token,
                channel, timestamp, filename
            FROM camera_frames
            WHERE dataset_version = ?
            ORDER BY scene_token, timestamp, channel;
            """,
            [version],
        ).fetchall()

        count_rows = conn.execute(
            """
            SELECT conflict_type, COUNT(*)
            FROM projected_conflicts
            WHERE dataset_version = ?
            GROUP BY conflict_type;
            """,
            [version],
        ).fetchall()
    finally:
        conn.close()

    if max_frames is not None:
        frame_rows = frame_rows[: max(0, max_frames)]

    counts_map = {str(r[0]): int(r[1]) for r in count_rows}
    excluded_cross_modal = counts_map.get("CROSS_MODAL_MATCH", 0)
    total_observable_conflicts = sum(
        counts_map.get(ctype, 0) for ctype in ALLOWED_ROI_CONFLICT_TYPES
    )

    if not frame_rows:
        return IndexingSummary(
            dataset_version=version,
            model_id=model_id,
            device="none",
            fp16=False,
            embedding_dim=0,
            max_rois_per_frame=max_rois_per_frame,
            frames_indexed=0,
            rois_indexed=0,
            total_observable_conflicts=total_observable_conflicts,
            excluded_cross_modal_matches=excluded_cross_modal,
            peak_vram_mb=0.0,
            peak_vram_reserved_mb=0.0,
            peak_rss_mb=round(peak_rss_mb, 2),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            lance_dir=str(safe_lance_dir),
            scenes_skipped=0,
        )

    frames_by_scene: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    scene_order: list[str] = []
    for row in frame_rows:
        sc_tok = str(row[2])
        if sc_tok not in frames_by_scene:
            scene_order.append(sc_tok)
        frames_by_scene[sc_tok].append(row)

    db = lancedb.connect(str(safe_lance_dir))
    escaped_version = _sql_escape(version)
    version_pred = f"dataset_version = '{escaped_version}'"
    ckpt_path = safe_lance_dir / f".index_checkpoint_{_safe_slug(version)}.json"

    can_resume = bool(resume and not overwrite and max_frames is None)
    completed_list: list[str] = []
    if can_resume and _table_exists(db, FRAME_VECTORS_TABLE):
        completed_list = _load_index_checkpoint(
            ckpt_path,
            version=version,
            model_id=model_id,
            max_rois_per_frame=max_rois_per_frame,
        )
    elif ckpt_path.is_file() and (overwrite or not can_resume):
        ckpt_path.unlink(missing_ok=True)

    completed_set = set(completed_list)
    pending_scenes = [s for s in scene_order if s not in completed_set]
    scenes_skipped = len(scene_order) - len(pending_scenes)

    if can_resume and not pending_scenes:
        frame_table = db.open_table(FRAME_VECTORS_TABLE)
        roi_table = (
            db.open_table(ROI_VECTORS_TABLE) if _table_exists(db, ROI_VECTORS_TABLE) else None
        )
        frames_indexed = _count_version_rows(frame_table, version_pred)
        rois_indexed = _count_version_rows(roi_table, version_pred)
        emb_dim = 768
        try:
            vec_field = frame_table.schema.field("vector")
            if hasattr(vec_field.type, "list_size"):
                emb_dim = int(vec_field.type.list_size)
        except Exception:  # noqa: BLE001
            pass
        return IndexingSummary(
            dataset_version=version,
            model_id=model_id,
            device="cached",
            fp16=fp16,
            embedding_dim=emb_dim,
            max_rois_per_frame=max_rois_per_frame,
            frames_indexed=frames_indexed,
            rois_indexed=rois_indexed,
            total_observable_conflicts=total_observable_conflicts,
            excluded_cross_modal_matches=excluded_cross_modal,
            peak_vram_mb=0.0,
            peak_vram_reserved_mb=0.0,
            peak_rss_mb=round(peak_rss_mb, 2),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            lance_dir=str(safe_lance_dir),
            scenes_skipped=scenes_skipped,
        )

    owns_encoder = encoder is None
    active_encoder: ImageEncoder = (
        GpuSiglipImageEncoder(model_id=model_id, fp16=fp16) if encoder is None else encoder
    )
    emb_dim = int(active_encoder.embedding_dim)
    f_schema = frame_vectors_schema(emb_dim)
    r_schema = roi_vectors_schema(emb_dim)

    if overwrite:
        for tbl_name in (FRAME_VECTORS_TABLE, ROI_VECTORS_TABLE):
            if _table_exists(db, tbl_name):
                db.drop_table(tbl_name)
        completed_list = []
        completed_set = set()
        pending_scenes = list(scene_order)
        scenes_skipped = 0
    elif not can_resume or not completed_list:
        for tbl_name in (FRAME_VECTORS_TABLE, ROI_VECTORS_TABLE):
            if _table_exists(db, tbl_name):
                tbl = db.open_table(tbl_name)
                tbl.delete(version_pred)
        completed_list = []
        completed_set = set()
        pending_scenes = list(scene_order)
        scenes_skipped = 0

    frame_table = (
        db.open_table(FRAME_VECTORS_TABLE) if _table_exists(db, FRAME_VECTORS_TABLE) else None
    )
    roi_table = (
        db.open_table(ROI_VECTORS_TABLE) if _table_exists(db, ROI_VECTORS_TABLE) else None
    )

    pending_frames_total = sum(len(frames_by_scene[s]) for s in pending_scenes)
    pending_frames_done = 0
    ckpt_step = max(1, checkpoint_scenes)
    io_workers = max(1, num_io_workers)

    conn = duckdb.connect(str(safe_db_path), read_only=True)
    try:
        with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
            for g_start in range(0, len(pending_scenes), ckpt_step):
                scene_group = pending_scenes[g_start : g_start + ckpt_step]
                chunk_frames = [
                    row for sc_tok in scene_group for row in frames_by_scene[sc_tok]
                ]
                sd_tokens = [str(r[0]) for r in chunk_frames]
                placeholders = ", ".join(["?"] * len(sd_tokens))

                conflict_rows = conn.execute(
                    f"""
                    SELECT
                        conflict_id, sample_data_token, sample_token, scene_token,
                        camera_channel, conflict_type, class_name,
                        roi_x1, roi_y1, roi_x2, roi_y2,
                        range_m, speed_comp_mps, max_rcs, det_score,
                        cluster_point_count, valid_point_count, dominant_invalid_state
                    FROM projected_conflicts
                    WHERE dataset_version = ?
                      AND sample_data_token IN ({placeholders})
                      AND conflict_type IN (
                          'UNMATCHED_RADAR_IN_FRUSTUM',
                          'UNMATCHED_CAMERA_DETECTION'
                      )
                    ORDER BY sample_data_token, conflict_id;
                    """,
                    [version, *sd_tokens],
                ).fetchall()

                conflicts_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for cr in conflict_rows:
                    conflicts_by_frame[str(cr[1])].append(
                        {
                            "conflict_id": str(cr[0]),
                            "sample_data_token": str(cr[1]),
                            "sample_token": str(cr[2]),
                            "scene_token": str(cr[3]),
                            "camera_channel": str(cr[4]),
                            "conflict_type": str(cr[5]),
                            "class_name": str(cr[6]) if cr[6] is not None else None,
                            "roi_x1": float(cr[7]),
                            "roi_y1": float(cr[8]),
                            "roi_x2": float(cr[9]),
                            "roi_y2": float(cr[10]),
                            "range_m": float(cr[11]) if cr[11] is not None else None,
                            "speed_comp_mps": float(cr[12]) if cr[12] is not None else None,
                            "max_rcs": float(cr[13]) if cr[13] is not None else None,
                            "det_score": float(cr[14]) if cr[14] is not None else None,
                            "cluster_point_count": int(cr[15]) if cr[15] is not None else None,
                            "valid_point_count": int(cr[16]) if cr[16] is not None else None,
                            "dominant_invalid_state": int(cr[17]) if cr[17] is not None else None,
                        }
                    )

                img_paths = [extracted_root / str(r[5]) for r in chunk_frames]
                if io_workers > 1 and len(img_paths) > 1:
                    loaded_imgs = list(io_pool.map(_load_rgb_image, img_paths))
                else:
                    loaded_imgs = [_load_rgb_image(p) for p in img_paths]

                frame_items: list[tuple[dict[str, Any], Image.Image]] = []
                roi_items: list[tuple[dict[str, Any], Image.Image]] = []

                for (sd_tok, sample_tok, scene_tok, channel, ts, filename), rgb_img in zip(
                    chunk_frames, loaded_imgs, strict=True
                ):
                    sd_str = str(sd_tok)
                    frame_meta = {
                        "sample_data_token": sd_str,
                        "sample_token": str(sample_tok),
                        "scene_token": str(scene_tok),
                        "dataset_version": version,
                        "channel": str(channel),
                        "timestamp": int(ts),
                        "filename": str(filename),
                        "model_id": model_id,
                    }
                    frame_items.append((frame_meta, rgb_img))

                    top_conflicts = select_salient_conflicts(
                        conflicts_by_frame.get(sd_str, []),
                        max_rois_per_frame=max_rois_per_frame,
                    )
                    for cf in top_conflicts:
                        crop = crop_roi_image(
                            rgb_img,
                            float(cf["roi_x1"]),
                            float(cf["roi_y1"]),
                            float(cf["roi_x2"]),
                            float(cf["roi_y2"]),
                        )
                        if crop is None:
                            continue
                        roi_meta = {
                            "conflict_id": str(cf["conflict_id"]),
                            "sample_data_token": sd_str,
                            "sample_token": str(cf["sample_token"]),
                            "scene_token": str(cf["scene_token"]),
                            "dataset_version": version,
                            "camera_channel": str(cf["camera_channel"]),
                            "conflict_type": str(cf["conflict_type"]),
                            "class_name": cf["class_name"],
                            "salience_score": float(cf["salience_score"]),
                            "roi_x1": float(cf["roi_x1"]),
                            "roi_y1": float(cf["roi_y1"]),
                            "roi_x2": float(cf["roi_x2"]),
                            "roi_y2": float(cf["roi_y2"]),
                            "range_m": cf["range_m"],
                            "speed_comp_mps": cf["speed_comp_mps"],
                            "max_rcs": cf["max_rcs"],
                            "det_score": cf["det_score"],
                            "model_id": model_id,
                        }
                        roi_items.append((roi_meta, crop))

                encoded_frames = _encode_batched(active_encoder, frame_items, batch_size=batch_size)
                encoded_rois = _encode_batched(active_encoder, roi_items, batch_size=roi_batch_size)

                for _, im_obj in frame_items:
                    im_obj.close()
                for _, im_obj in roi_items:
                    im_obj.close()
                frame_items.clear()
                roi_items.clear()

                # Delete any partial rows for these scene tokens before appending (crash-safe).
                escaped_scenes = ", ".join(f"'{_sql_escape(s)}'" for s in scene_group)
                scene_pred = f"{version_pred} AND scene_token IN ({escaped_scenes})"
                if can_resume:
                    if frame_table is not None:
                        frame_table.delete(scene_pred)
                    if roi_table is not None:
                        roi_table.delete(scene_pred)

                if encoded_frames:
                    pa_frames = pa.Table.from_pylist(encoded_frames, schema=f_schema)
                    if frame_table is None:
                        frame_table = db.create_table(
                            FRAME_VECTORS_TABLE, data=pa_frames, schema=f_schema, mode="overwrite"
                        )
                    else:
                        frame_table.add(pa_frames)

                if encoded_rois:
                    pa_rois = pa.Table.from_pylist(encoded_rois, schema=r_schema)
                    if roi_table is None:
                        roi_table = db.create_table(
                            ROI_VECTORS_TABLE, data=pa_rois, schema=r_schema, mode="overwrite"
                        )
                    else:
                        roi_table.add(pa_rois)

                if max_frames is None:
                    for sc_tok in scene_group:
                        if sc_tok not in completed_set:
                            completed_set.add(sc_tok)
                            completed_list.append(sc_tok)
                    _write_index_checkpoint(
                        ckpt_path,
                        version=version,
                        model_id=model_id,
                        max_rois_per_frame=max_rois_per_frame,
                        completed_scenes=completed_list,
                    )

                pending_frames_done += len(chunk_frames)
                rss_now = proc.memory_info().rss / (1024.0 * 1024.0)
                if rss_now > peak_rss_mb:
                    peak_rss_mb = rss_now

                scenes_done_now = min(len(pending_scenes), g_start + len(scene_group))
                elapsed = max(1e-6, time.perf_counter() - t0)
                fps = pending_frames_done / elapsed
                eta_s = (pending_frames_total - pending_frames_done) / max(fps, 1e-6)
                print(
                    f"[index:{version}] scenes={scenes_done_now}/{len(pending_scenes)} "
                    f"(skipped={scenes_skipped}) "
                    f"frames={pending_frames_done}/{pending_frames_total} "
                    f"fps={fps:.1f} eta={eta_s:.0f}s rss={rss_now:.0f}MB",
                    file=sys.stderr,
                )
    finally:
        conn.close()

    if roi_table is None:
        empty_rois = pa.Table.from_pylist([], schema=r_schema)
        roi_table = db.create_table(
            ROI_VECTORS_TABLE, data=empty_rois, schema=r_schema, mode="overwrite"
        )

    for tbl in (frame_table, roi_table):
        if tbl is not None and hasattr(tbl, "optimize"):
            try:
                tbl.optimize()
            except Exception:  # noqa: BLE001
                pass

    frames_indexed = _count_version_rows(frame_table, version_pred)
    rois_indexed = _count_version_rows(roi_table, version_pred)

    use_cuda = owns_encoder and torch.cuda.is_available()
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )
    peak_vram_reserved_mb = (
        float(torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )
    device_str = active_encoder.device_str
    used_fp16 = bool(getattr(active_encoder, "fp16", False))

    if owns_encoder and hasattr(active_encoder, "close"):
        active_encoder.close()

    rss_end = proc.memory_info().rss / (1024.0 * 1024.0)
    if rss_end > peak_rss_mb:
        peak_rss_mb = rss_end

    return IndexingSummary(
        dataset_version=version,
        model_id=model_id,
        device=device_str,
        fp16=used_fp16,
        embedding_dim=emb_dim,
        max_rois_per_frame=max_rois_per_frame,
        frames_indexed=frames_indexed,
        rois_indexed=rois_indexed,
        total_observable_conflicts=total_observable_conflicts,
        excluded_cross_modal_matches=excluded_cross_modal,
        peak_vram_mb=round(peak_vram_mb, 2),
        peak_vram_reserved_mb=round(peak_vram_reserved_mb, 2),
        peak_rss_mb=round(peak_rss_mb, 2),
        elapsed_sec=round(time.perf_counter() - t0, 3),
        lance_dir=str(safe_lance_dir),
        scenes_skipped=scenes_skipped,
    )
