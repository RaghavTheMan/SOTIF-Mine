"""ROI #4B: Permissively licensed 2nd 2D detector audit (BSD-3 Faster R-CNN R50-FPN v2)."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.transforms.functional import to_tensor

from sotif_mine.config import PROJECT_ROOT, resolve_version_paths
from sotif_mine.geometry import NumPyGeometryBackend
from sotif_mine.taxonomy import map_coco_label


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    t0 = time.perf_counter()
    version = "v1.0-trainval"
    paths = resolve_version_paths(version)
    manifest_path = PROJECT_ROOT / "experiments" / "m6_heldout_test" / "balanced_diag_manifest.json"
    out_path = PROJECT_ROOT / "experiments" / "roi_upgrade" / "roi4_second_detector_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest(manifest_path)
    sd_tokens = [str(m["sample_data_token"]) for m in manifest]
    conflict_ids = [str(m["conflict_id"]) for m in manifest]

    # Fetch runtime frame paths + conflict geometry + RT-DETRv2 boxes.
    rt_conn = duckdb.connect(str(paths.runtime_db_path), read_only=True)
    try:
        ph_sd = ", ".join(["?"] * len(sd_tokens))
        ph_cf = ", ".join(["?"] * len(conflict_ids))
        frame_rows = rt_conn.execute(
            f"""
            SELECT sample_data_token, filename, width, height, mean_luma
            FROM camera_frames
            WHERE sample_data_token IN ({ph_sd});
            """,
            sd_tokens,
        ).fetchall()
        frame_map = {str(r[0]): r for r in frame_rows}

        cf_rows = rt_conn.execute(
            f"""
            SELECT conflict_id, sample_data_token, conflict_type, u, v,
                   roi_x1, roi_y1, roi_x2, roi_y2, detection_id, class_name, det_score
            FROM projected_conflicts
            WHERE conflict_id IN ({ph_cf});
            """,
            conflict_ids,
        ).fetchall()
        cf_map = {str(r[0]): r for r in cf_rows}
    finally:
        rt_conn.close()

    # Fetch isolated eval GT 2D boxes & scene condition flags ONLY for evaluation scoring.
    ev_conn = duckdb.connect(str(paths.eval_db_path), read_only=True)
    try:
        ph_cf = ", ".join(["?"] * len(conflict_ids))
        oracle_rows = ev_conn.execute(
            f"""
            SELECT eo.conflict_id, eo.oracle_label, eo.gt_canonical_class,
                   eo.matched_annotation_token, es.is_night, es.is_rain,
                   gb.x1, gb.y1, gb.x2, gb.y2
            FROM eval_conflict_oracle eo
            JOIN eval_scenes es
              ON es.scene_token = eo.scene_token AND es.dataset_version = eo.dataset_version
            LEFT JOIN gt_boxes_2d_proj gb
              ON gb.sample_data_token = eo.sample_data_token
             AND gb.annotation_token = eo.matched_annotation_token
            WHERE eo.conflict_id IN ({ph_cf});
            """,
            conflict_ids,
        ).fetchall()
        oracle_map = {str(r[0]): r for r in oracle_rows}
    finally:
        ev_conn.close()

    # Run Faster R-CNN ResNet50-FPN v2 (BSD-3-Clause, torchvision).
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    categories: list[str] = list(weights.meta["categories"])
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)
    model.eval()
    model.to(device)

    raw_preds_by_sd: dict[str, dict[str, np.ndarray]] = {}
    t_inf_start = time.perf_counter()
    with torch.inference_mode():
        for sd_tok in sd_tokens:
            fr = frame_map[sd_tok]
            img_path = paths.extracted_root / str(fr[1])
            if not img_path.is_file():
                img_path = paths.extracted_root / version / str(fr[1])
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            tensor = to_tensor(rgb).to(device)
            rgb.close()
            out = model([tensor])[0]
            raw_preds_by_sd[sd_tok] = {
                "boxes": out["boxes"].detach().cpu().numpy().astype(np.float64),
                "scores": out["scores"].detach().cpu().numpy().astype(np.float64),
                "labels": out["labels"].detach().cpu().numpy().astype(np.int64),
            }
    if use_cuda:
        torch.cuda.synchronize(device)
    inf_elapsed_s = time.perf_counter() - t_inf_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )
    peak_vram_reserved_mb = (
        float(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)) if use_cuda else 0.0
    )
    del model
    if use_cuda:
        torch.cuda.empty_cache()

    geom = NumPyGeometryBackend()
    thresholds = (0.30, 0.45, 0.50)
    per_threshold: dict[str, Any] = {}

    for thr in thresholds:
        cm_total = 0
        cm_also_missed = 0
        cm_detected_frcnn = 0
        cm_missed_by_cond: dict[str, int] = defaultdict(int)
        cm_det_by_cond: dict[str, int] = defaultdict(int)
        cm_missed_by_cls: dict[str, int] = defaultdict(int)
        cm_det_by_cls: dict[str, int] = defaultdict(int)
        cm_gt_iou_detected = 0

        ghost_total = 0
        ghost_unmatched_frcnn = 0
        ghost_matched_frcnn = 0

        rm_total = 0
        rm_agreed_iou50 = 0
        rm_class_agreed_iou50 = 0

        ca_total = 0
        ca_agreed_iou50 = 0
        ca_class_agreed_iou50 = 0

        details: list[dict[str, Any]] = []
        canon_box_counts: list[int] = []

        for m in manifest:
            cid = str(m["conflict_id"])
            sd_tok = str(m["sample_data_token"])
            cf = cf_map[cid]
            ora = oracle_map[cid]
            olbl = str(ora[1])
            gt_cls = str(ora[2]) if ora[2] is not None else None
            is_night = bool(ora[4])
            is_rain = bool(ora[5])
            cond = f"{'night' if is_night else 'day'}_{'rain' if is_rain else 'dry'}"
            gt_box = (
                np.array([[ora[6], ora[7], ora[8], ora[9]]], dtype=np.float64)
                if ora[6] is not None
                else np.empty((0, 4), dtype=np.float64)
            )
            rtdetr_box = np.array([[cf[5], cf[6], cf[7], cf[8]]], dtype=np.float64)
            rtdetr_cls = str(cf[10]) if cf[10] is not None else None
            cluster_uv = np.array([[float(cf[3]), float(cf[4])]], dtype=np.float64)

            pred = raw_preds_by_sd[sd_tok]
            keep_boxes: list[np.ndarray] = []
            keep_cls: list[str] = []
            keep_scores: list[float] = []
            for box, sc, lid in zip(pred["boxes"], pred["scores"], pred["labels"], strict=True):
                if float(sc) < thr:
                    continue
                coco_lbl = categories[int(lid)] if 0 <= int(lid) < len(categories) else ""
                can_cls = map_coco_label(coco_lbl)
                if can_cls is None:
                    continue
                keep_boxes.append(box)
                keep_cls.append(can_cls)
                keep_scores.append(float(sc))

            frcnn_boxes = (
                np.ascontiguousarray(np.vstack(keep_boxes), dtype=np.float64)
                if keep_boxes
                else np.empty((0, 4), dtype=np.float64)
            )
            canon_box_counts.append(int(frcnn_boxes.shape[0]))

            if olbl == "CAMERA_MISS_RADAR_CATCH":
                cm_total += 1
                mr = geom.match_clusters_to_boxes_2d(cluster_uv, frcnn_boxes, margin_px=20.0)
                matched_idx = int(mr.cluster_matched_box_idx[0])
                cluster_matched = matched_idx >= 0
                gt_iou_max = 0.0
                if frcnn_boxes.shape[0] > 0 and gt_box.shape[0] > 0:
                    ious = geom.compute_iou_matrix(frcnn_boxes, gt_box)[:, 0]
                    gt_iou_max = float(np.max(ious))
                    if gt_iou_max >= 0.50:
                        cm_gt_iou_detected += 1
                if cluster_matched:
                    cm_detected_frcnn += 1
                    cm_det_by_cond[cond] += 1
                    cm_det_by_cls[gt_cls or "unknown"] += 1
                else:
                    cm_also_missed += 1
                    cm_missed_by_cond[cond] += 1
                    cm_missed_by_cls[gt_cls or "unknown"] += 1
                if abs(thr - 0.45) < 1e-9:
                    details.append(
                        {
                            "conflict_id": cid,
                            "oracle_label": olbl,
                            "gt_canonical_class": gt_cls,
                            "condition": cond,
                            "frcnn_cluster_matched": cluster_matched,
                            "frcnn_gt_max_iou": round(gt_iou_max, 4),
                            "frcnn_matched_class": (
                                keep_cls[matched_idx] if cluster_matched else None
                            ),
                            "frcnn_matched_score": (
                                round(keep_scores[matched_idx], 4) if cluster_matched else None
                            ),
                        }
                    )

            elif olbl == "RADAR_GHOST_CLUTTER":
                ghost_total += 1
                mr = geom.match_clusters_to_boxes_2d(cluster_uv, frcnn_boxes, margin_px=20.0)
                if int(mr.cluster_matched_box_idx[0]) >= 0:
                    ghost_matched_frcnn += 1
                else:
                    ghost_unmatched_frcnn += 1

            elif olbl in ("RADAR_MISS_CAMERA_CATCH", "CONSISTENT_AGREEMENT"):
                if olbl == "RADAR_MISS_CAMERA_CATCH":
                    rm_total += 1
                else:
                    ca_total += 1
                max_iou = 0.0
                best_i = -1
                if frcnn_boxes.shape[0] > 0:
                    ious = geom.compute_iou_matrix(frcnn_boxes, rtdetr_box)[:, 0]
                    best_i = int(np.argmax(ious))
                    max_iou = float(ious[best_i])
                agreed = max_iou >= 0.50
                cls_agreed = agreed and best_i >= 0 and keep_cls[best_i] == rtdetr_cls
                if olbl == "RADAR_MISS_CAMERA_CATCH":
                    if agreed:
                        rm_agreed_iou50 += 1
                    if cls_agreed:
                        rm_class_agreed_iou50 += 1
                else:
                    if agreed:
                        ca_agreed_iou50 += 1
                    if cls_agreed:
                        ca_class_agreed_iou50 += 1

        entry: dict[str, Any] = {
            "score_threshold": thr,
            "mean_canonical_boxes_per_frame": round(float(np.mean(canon_box_counts)), 2),
            "camera_miss_radar_catch": {
                "total": cm_total,
                "also_missed_by_frcnn_cluster_match": cm_also_missed,
                "also_missed_rate": round(cm_also_missed / max(cm_total, 1), 4),
                "detected_by_frcnn_cluster_match": cm_detected_frcnn,
                "detected_by_frcnn_gt_iou50": cm_gt_iou_detected,
                "missed_by_condition": dict(sorted(cm_missed_by_cond.items())),
                "detected_by_condition": dict(sorted(cm_det_by_cond.items())),
                "missed_by_class": dict(sorted(cm_missed_by_cls.items())),
                "detected_by_class": dict(sorted(cm_det_by_cls.items())),
            },
            "radar_ghost_clutter": {
                "total": ghost_total,
                "remained_unmatched_by_frcnn": ghost_unmatched_frcnn,
                "remained_unmatched_rate": round(ghost_unmatched_frcnn / max(ghost_total, 1), 4),
                "matched_by_frcnn": ghost_matched_frcnn,
            },
            "radar_miss_camera_catch": {
                "total": rm_total,
                "cross_detector_agreed_iou50": rm_agreed_iou50,
                "cross_detector_agreement_rate": round(rm_agreed_iou50 / max(rm_total, 1), 4),
                "cross_detector_class_agreed_iou50": rm_class_agreed_iou50,
            },
            "consistent_agreement": {
                "total": ca_total,
                "cross_detector_agreed_iou50": ca_agreed_iou50,
                "cross_detector_agreement_rate": round(ca_agreed_iou50 / max(ca_total, 1), 4),
                "cross_detector_class_agreed_iou50": ca_class_agreed_iou50,
            },
        }
        if abs(thr - 0.45) < 1e-9:
            entry["camera_miss_details"] = details
        per_threshold[f"{thr:.2f}"] = entry

    cond_counts = Counter(
        f"{'night' if oracle_map[str(m['conflict_id'])][4] else 'day'}_"
        f"{'rain' if oracle_map[str(m['conflict_id'])][5] else 'dry'}"
        for m in manifest
    )
    payload = {
        "roi": "roi4b_second_detector_generalization_audit",
        "detector": {
            "model": "torchvision.models.detection.fasterrcnn_resnet50_fpn_v2",
            "weights": "FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT",
            "license": "BSD-3-Clause",
            "torchvision_version": torchvision.__version__,
            "torch_version": torch.__version__,
            "device": str(device),
        },
        "reference_detector": "PekingU/rtdetr_v2_r50vd (Apache-2.0)",
        "dataset": {
            "version": version,
            "split": "test",
            "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
            "unique_frames": len(sd_tokens),
            "condition_counts": dict(sorted(cond_counts.items())),
        },
        "hardware": {
            "peak_vram_mb": round(peak_vram_mb, 2),
            "peak_vram_reserved_mb": round(peak_vram_reserved_mb, 2),
            "inference_elapsed_s": round(inf_elapsed_s, 2),
            "fps": round(len(sd_tokens) / max(inf_elapsed_s, 1e-6), 2),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "thresholds": per_threshold,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    p45 = per_threshold["0.45"]
    print(f"Wrote {out_path} (peak_vram={peak_vram_mb:.1f} MiB, {payload['hardware']['fps']} fps)")
    print(
        f"  @0.45 CAMERA_MISS also missed by FasterRCNN-v2: "
        f"{p45['camera_miss_radar_catch']['also_missed_by_frcnn_cluster_match']}/"
        f"{p45['camera_miss_radar_catch']['total']} "
        f"({p45['camera_miss_radar_catch']['also_missed_rate'] * 100:.1f}%)"
    )
    print(
        f"  @0.45 GHOST remained unmatched: "
        f"{p45['radar_ghost_clutter']['remained_unmatched_by_frcnn']}/"
        f"{p45['radar_ghost_clutter']['total']}"
    )
    print(
        f"  @0.45 RADAR_MISS agreed IoU>=0.5: "
        f"{p45['radar_miss_camera_catch']['cross_detector_agreed_iou50']}/"
        f"{p45['radar_miss_camera_catch']['total']}"
    )
    print(
        f"  @0.45 CONSISTENT agreed IoU>=0.5: "
        f"{p45['consistent_agreement']['cross_detector_agreed_iou50']}/"
        f"{p45['consistent_agreement']['total']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
