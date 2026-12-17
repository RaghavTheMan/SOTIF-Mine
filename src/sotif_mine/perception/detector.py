"""Stage 1 frozen RT-DETRv2 2D object detector for camera keyframes."""

from __future__ import annotations

import gc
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
) -> DetectionSummary:
    """Run frozen RT-DETRv2 inference over camera keyframes and store `detector_boxes_2d`."""
    safe_db_path = assert_runtime_path_allowed(runtime_db_path)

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
    finally:
        conn.close()

    if max_frames is not None:
        frame_rows = frame_rows[: max(0, max_frames)]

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
        )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForObjectDetection.from_pretrained(model_id)
    model.eval()
    model.to(device)
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}

    total_detections = 0
    canonical_detections = 0
    buffered_rows: list[dict[str, Any]] = []
    frames_since_flush = 0

    conn = duckdb.connect(str(safe_db_path))
    try:
        init_runtime_schema(conn)
        conn.begin()
        try:
            conn.execute("DELETE FROM detector_boxes_2d WHERE dataset_version = ?;", [version])

            step = max(1, batch_size)
            with torch.inference_mode():
                for start in range(0, len(frame_rows), step):
                    batch = frame_rows[start : start + step]
                    images: list[Image.Image] = []
                    target_sizes: list[tuple[int, int]] = []
                    for row in batch:
                        img_path = extracted_root / str(row[4])
                        with Image.open(img_path) as im:
                            images.append(im.convert("RGB"))
                        target_sizes.append((int(row[6]), int(row[5])))

                    inputs = processor(images=images, return_tensors="pt")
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
                        for sc, lbl_id, box in zip(
                            scores_list, labels_list, boxes_list, strict=True
                        ):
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
                            buffered_rows.append(det)
                            total_detections += 1
                            if det["class_name"] is not None:
                                canonical_detections += 1

                    frames_since_flush += len(batch)
                    if frames_since_flush >= flush_interval_frames:
                        _bulk_insert_detections(conn, buffered_rows)
                        buffered_rows.clear()
                        frames_since_flush = 0

            if buffered_rows:
                _bulk_insert_detections(conn, buffered_rows)
                buffered_rows.clear()

            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )
    peak_vram_reserved_mb = (
        float(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )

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
    )
