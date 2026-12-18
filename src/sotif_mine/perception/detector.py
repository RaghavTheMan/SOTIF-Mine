"""Stage 1 frozen RT-DETRv2 2D object detector for camera keyframes."""

from __future__ import annotations

import gc
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from sotif_mine.config import assert_runtime_path_allowed
from sotif_mine.ingest.schema import init_runtime_schema
from sotif_mine.taxonomy import map_coco_label

_DETECTOR_BOXES_SCHEMA = pa.schema(
    [
        pa.field("detection_id", pa.string()),
        pa.field("sample_data_token", pa.string()),
        pa.field("sample_token", pa.string()),
        pa.field("scene_token", pa.string()),
        pa.field("dataset_version", pa.string()),
        pa.field("channel", pa.string()),
        pa.field("model_id", pa.string()),
        pa.field("coco_label_id", pa.int32()),
        pa.field("coco_label", pa.string()),
        pa.field("class_name", pa.string(), nullable=True),
        pa.field("score", pa.float64()),
        pa.field("x1", pa.float64()),
        pa.field("y1", pa.float64()),
        pa.field("x2", pa.float64()),
        pa.field("y2", pa.float64()),
        pa.field("width_px", pa.float64()),
        pa.field("height_px", pa.float64()),
        pa.field("area_px", pa.float64()),
    ]
)


@dataclass(frozen=True)
class DetectionSummary:
    """Summary of Stage 1 frozen 2D object detection inference."""

    dataset_version: str
    model_id: str
    device: str
    fp16: bool
    frames_processed: int
    total_detections: int
    canonical_detections: int
    peak_vram_mb: float
    peak_vram_reserved_mb: float
    scenes_skipped: int = 0


def _bulk_insert_detections(
    conn: duckdb.DuckDBPyConnection,
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return
    tbl = pa.Table.from_pylist(rows, schema=_DETECTOR_BOXES_SCHEMA)
    conn.register("__batch_detector_boxes_2d", tbl)
    try:
        cols = ", ".join(tbl.column_names)
        conn.execute(
            f"INSERT INTO detector_boxes_2d ({cols}) SELECT {cols} FROM __batch_detector_boxes_2d;"
        )
    finally:
        conn.unregister("__batch_detector_boxes_2d")


def _load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _detect_scene_batch(
    *,
    scene_frames: list[tuple[Any, ...]],
    extracted_root: Path,
    version: str,
    model_id: str,
    processor: Any,
    model: Any,
    id2label: dict[int, str],
    device: torch.device,
    use_cuda: bool,
    fp16: bool,
    batch_size: int,
    score_threshold: float,
    io_pool: ThreadPoolExecutor | None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Run RT-DETRv2 inference over all frames of a single scene."""
    rows: list[dict[str, Any]] = []
    total_dets = 0
    canon_dets = 0
    step = max(1, batch_size)

    with torch.inference_mode():
        for start in range(0, len(scene_frames), step):
            batch = scene_frames[start : start + step]
            img_paths = [extracted_root / str(row[4]) for row in batch]
            if io_pool is not None and len(img_paths) > 1:
                images = list(io_pool.map(_load_rgb_image, img_paths))
            else:
                images = [_load_rgb_image(p) for p in img_paths]
            target_sizes = [(int(row[6]), int(row[5])) for row in batch]

            inputs = processor(images=images, return_tensors="pt")
            for im in images:
                im.close()
            inputs = {k: v.to(device) for k, v in inputs.items()}

            if use_cuda and fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = model(**inputs)
            else:
                outputs = model(**inputs)

            # Cast outputs to float32 before post-processing for numerical safety.
            if hasattr(outputs, "logits"):
                outputs.logits = outputs.logits.float()
            if hasattr(outputs, "pred_boxes"):
                outputs.pred_boxes = outputs.pred_boxes.float()

            results = processor.post_process_object_detection(
                outputs,
                threshold=score_threshold,
                target_sizes=target_sizes,
            )

            for row, res in zip(batch, results, strict=True):
                sd_tok = str(row[0])
                sample_tok = str(row[1])
                scene_tok = str(row[2])
                channel = str(row[3])
                img_w = float(row[5])
                img_h = float(row[6])

                scores_list = res["scores"].detach().cpu().tolist()
                labels_list = res["labels"].detach().cpu().tolist()
                boxes_list = res["boxes"].detach().cpu().tolist()

                frame_dets: list[dict[str, Any]] = []
                for sc, lbl_id, box in zip(scores_list, labels_list, boxes_list, strict=True):
                    x1 = float(max(0.0, min(img_w, box[0])))
                    y1 = float(max(0.0, min(img_h, box[1])))
                    x2 = float(max(0.0, min(img_w, box[2])))
                    y2 = float(max(0.0, min(img_h, box[3])))
                    w_px = x2 - x1
                    h_px = y2 - y1
                    if w_px <= 0.0 or h_px <= 0.0:
                        continue

                    lbl_int = int(lbl_id)
                    coco_lbl = id2label.get(lbl_int, str(lbl_int))
                    cls_name = map_coco_label(coco_lbl)
                    frame_dets.append(
                        {
                            "sample_data_token": sd_tok,
                            "sample_token": sample_tok,
                            "scene_token": scene_tok,
                            "dataset_version": version,
                            "channel": channel,
                            "model_id": model_id,
                            "coco_label_id": lbl_int,
                            "coco_label": coco_lbl,
                            "class_name": cls_name,
                            "score": float(sc),
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "width_px": w_px,
                            "height_px": h_px,
                            "area_px": w_px * h_px,
                        }
                    )

                frame_dets.sort(
                    key=lambda d: (
                        -float(d["score"]),
                        int(d["coco_label_id"]),
                        float(d["x1"]),
                        float(d["y1"]),
                    )
                )
                for idx, det in enumerate(frame_dets):
                    det["detection_id"] = f"{sd_tok}:d{idx:03d}"
                    rows.append(det)
                    total_dets += 1
                    if det["class_name"] is not None:
                        canon_dets += 1

    return rows, total_dets, canon_dets


def run_rtdetr_detection(
    extracted_root: Path,
    runtime_db_path: Path,
    version: str,
    model_id: str = "PekingU/rtdetr_v2_r50vd",
    batch_size: int = 8,
    score_threshold: float = 0.25,
    fp16: bool = True,
    max_frames: int | None = None,
    flush_interval_frames: int = 128,
    *,
    resume: bool = False,
    checkpoint_scenes: int = 1,
    num_io_workers: int = 4,
    detector_pair: tuple[Any, Any] | None = None,
) -> DetectionSummary:
    """Run frozen RT-DETRv2 inference over camera keyframes with optional scene checkpointing."""
    safe_db_path = assert_runtime_path_allowed(runtime_db_path)
    _ = flush_interval_frames

    conn = duckdb.connect(str(safe_db_path))
    try:
        init_runtime_schema(conn)
        frame_rows = conn.execute(
            """
            SELECT sample_data_token, sample_token, scene_token, channel, filename, width, height
            FROM camera_frames
            WHERE dataset_version = ?
            ORDER BY scene_token, timestamp, channel;
            """,
            [version],
        ).fetchall()

        completed_scenes: set[str] = set()
        if resume and max_frames is None:
            prog_rows = conn.execute(
                """
                SELECT scene_token
                FROM stage1_detect_progress
                WHERE dataset_version = ?
                  AND model_id = ?
                  AND ABS(score_threshold - ?) < 1e-9;
                """,
                [version, model_id, float(score_threshold)],
            ).fetchall()
            completed_scenes = {str(r[0]) for r in prog_rows}
    finally:
        conn.close()

    if max_frames is not None:
        frame_rows = frame_rows[: max(0, max_frames)]
        completed_scenes = set()

    if not frame_rows:
        return DetectionSummary(
            dataset_version=version,
            model_id=model_id,
            device="none",
            fp16=fp16,
            frames_processed=0,
            total_detections=0,
            canonical_detections=0,
            peak_vram_mb=0.0,
            peak_vram_reserved_mb=0.0,
            scenes_skipped=0,
        )

    frames_by_scene: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    scene_order: list[str] = []
    for row in frame_rows:
        sc_tok = str(row[2])
        if sc_tok not in frames_by_scene:
            scene_order.append(sc_tok)
        frames_by_scene[sc_tok].append(row)

    pending_scenes = [s for s in scene_order if s not in completed_scenes]
    scenes_skipped = len(scene_order) - len(pending_scenes)

    if not pending_scenes:
        conn = duckdb.connect(str(safe_db_path), read_only=True)
        try:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN class_name IS NOT NULL THEN 1 ELSE 0 END)
                FROM detector_boxes_2d
                WHERE dataset_version = ?;
                """,
                [version],
            ).fetchone()
        finally:
            conn.close()
        tot_d = int(agg[0] or 0) if agg else 0
        can_d = int(agg[1] or 0) if agg else 0
        return DetectionSummary(
            dataset_version=version,
            model_id=model_id,
            device="cached",
            fp16=fp16,
            frames_processed=len(frame_rows),
            total_detections=tot_d,
            canonical_detections=can_d,
            peak_vram_mb=0.0,
            peak_vram_reserved_mb=0.0,
            scenes_skipped=scenes_skipped,
        )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    owns_model = detector_pair is None
    if detector_pair is None:
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModelForObjectDetection.from_pretrained(model_id)
    else:
        processor, model = detector_pair

    model.eval()
    model.to(device)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}

    if not (resume and max_frames is None):
        conn = duckdb.connect(str(safe_db_path))
        try:
            init_runtime_schema(conn)
            conn.begin()
            conn.execute("DELETE FROM detector_boxes_2d WHERE dataset_version = ?;", [version])
            conn.execute("DELETE FROM stage1_detect_progress WHERE dataset_version = ?;", [version])
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    t0 = time.perf_counter()
    pending_frames_total = sum(len(frames_by_scene[s]) for s in pending_scenes)
    pending_frames_done = 0
    ckpt_step = max(1, checkpoint_scenes)
    io_workers = max(1, num_io_workers)

    conn = duckdb.connect(str(safe_db_path))
    try:
        init_runtime_schema(conn)
        with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
            for g_start in range(0, len(pending_scenes), ckpt_step):
                scene_group = pending_scenes[g_start : g_start + ckpt_step]
                conn.begin()
                try:
                    for sc_tok in scene_group:
                        sc_frames = frames_by_scene[sc_tok]
                        conn.execute(
                            "DELETE FROM detector_boxes_2d "
                            "WHERE dataset_version = ? AND scene_token = ?;",
                            [version, sc_tok],
                        )
                        sc_rows, sc_total_dets, _ = _detect_scene_batch(
                            scene_frames=sc_frames,
                            extracted_root=extracted_root,
                            version=version,
                            model_id=model_id,
                            processor=processor,
                            model=model,
                            id2label=id2label,
                            device=device,
                            use_cuda=use_cuda,
                            fp16=fp16,
                            batch_size=batch_size,
                            score_threshold=score_threshold,
                            io_pool=io_pool,
                        )
                        _bulk_insert_detections(conn, sc_rows)
                        if max_frames is None:
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO stage1_detect_progress (
                                    dataset_version, scene_token, model_id,
                                    score_threshold, frames_processed, detections_written
                                ) VALUES (?, ?, ?, ?, ?, ?);
                                """,
                                [
                                    version,
                                    sc_tok,
                                    model_id,
                                    float(score_threshold),
                                    len(sc_frames),
                                    sc_total_dets,
                                ],
                            )
                        pending_frames_done += len(sc_frames)
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise

                scenes_done_now = min(len(pending_scenes), g_start + len(scene_group))
                if scenes_done_now % 5 == 0 or scenes_done_now == len(pending_scenes):
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    fps = pending_frames_done / elapsed
                    eta_s = (pending_frames_total - pending_frames_done) / max(fps, 1e-6)
                    vram_mb = (
                        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                        if use_cuda
                        else 0.0
                    )
                    print(
                        f"[detect:{version}] scenes={scenes_done_now}/{len(pending_scenes)} "
                        f"(skipped={scenes_skipped}) "
                        f"frames={pending_frames_done}/{pending_frames_total} "
                        f"fps={fps:.1f} eta={eta_s:.0f}s peak_vram={vram_mb:.0f}MB",
                        file=sys.stderr,
                    )

        agg = conn.execute(
            """
            SELECT
                COUNT(*),
                SUM(CASE WHEN class_name IS NOT NULL THEN 1 ELSE 0 END)
            FROM detector_boxes_2d
            WHERE dataset_version = ?;
            """,
            [version],
        ).fetchone()
        total_detections = int(agg[0] or 0) if agg else 0
        canonical_detections = int(agg[1] or 0) if agg else 0
    finally:
        conn.close()

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )
    peak_vram_reserved_mb = (
        float(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )

    if owns_model:
        del model
        del processor
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return DetectionSummary(
        dataset_version=version,
        model_id=model_id,
        device=str(device),
        fp16=fp16 and use_cuda,
        frames_processed=len(frame_rows),
        total_detections=total_detections,
        canonical_detections=canonical_detections,
        peak_vram_mb=round(peak_vram_mb, 2),
        peak_vram_reserved_mb=round(peak_vram_reserved_mb, 2),
        scenes_skipped=scenes_skipped,
    )
