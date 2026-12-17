"""Unit, integration, leakage, and 0-MB-VRAM tests for Milestone 3 indexing & retrieval."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import duckdb
import lancedb
import numpy as np
import pytest
from PIL import Image

from sotif_mine.config import EVAL_DB_PATH, EVAL_DIR, LANCE_DIR, PROJECT_ROOT, RUNTIME_DB_PATH
from sotif_mine.indexing import (
    FRAME_VECTORS_TABLE,
    ROI_VECTORS_TABLE,
    compute_conflict_salience,
    index_siglip_embeddings,
    select_salient_conflicts,
)
from sotif_mine.ingest.schema import init_runtime_schema
from sotif_mine.retrieval import (
    HybridRetriever,
    RRFConfig,
    SqlTelemetryRetriever,
    TelemetryFilter,
    VisualRetriever,
    fuse_reciprocal_rank,
)


class _StubImageEncoder:
    """Deterministic RGB-color-sensitive image encoder for synthetic unit tests."""

    embedding_dim = 8
    device_str = "cpu"
    fp16 = False

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        vecs: list[np.ndarray] = []
        for im in images:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            mean_rgb = arr.mean(axis=(0, 1)) / 255.0
            # Map [R, G, B, brightness, darkness, 0, 0, 1e-2] and normalize
            luma = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])
            v = np.array(
                [
                    mean_rgb[0],
                    mean_rgb[1],
                    mean_rgb[2],
                    luma,
                    1.0 - luma,
                    float(arr.std() / 128.0),
                    0.1,
                    0.1,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v) + 1e-12
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)


class _StubTextEncoder:
    """Deterministic text encoder matching `_StubImageEncoder` basis."""

    device_str = "cpu"

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self.encode_text(t) for t in texts]).astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        q = text.lower()
        if "red" in q:
            v = np.array([1.0, 0.0, 0.0, 0.3, 0.7, 0.0, 0.0, 0.0], dtype=np.float32)
        elif "green" in q:
            v = np.array([0.0, 1.0, 0.0, 0.6, 0.4, 0.0, 0.0, 0.0], dtype=np.float32)
        elif "night" in q or "dark" in q:
            v = np.array([0.05, 0.05, 0.05, 0.05, 0.95, 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            v = np.array([0.5, 0.5, 0.5, 0.8, 0.2, 0.0, 0.0, 0.0], dtype=np.float32)
        v /= np.linalg.norm(v) + 1e-12
        return v


def test_conflict_salience_scoring_and_cap_guardrail() -> None:
    """Verify CROSS_MODAL_MATCH exclusion, salience ranking, and per-frame ROI capping."""
    near_valid_moving_radar = {
        "conflict_id": "f1:cf000",
        "conflict_type": "UNMATCHED_RADAR_IN_FRUSTUM",
        "range_m": 12.0,
        "cluster_point_count": 3,
        "valid_point_count": 3,
        "dominant_invalid_state": 0,
        "speed_comp_mps": 4.5,
        "max_rcs": 14.0,
        "roi_x1": 100.0,
        "roi_y1": 100.0,
        "roi_x2": 180.0,
        "roi_y2": 180.0,
    }
    far_invalid_static_radar = {
        "conflict_id": "f1:cf001",
        "conflict_type": "UNMATCHED_RADAR_IN_FRUSTUM",
        "range_m": 75.0,
        "cluster_point_count": 1,
        "valid_point_count": 0,
        "dominant_invalid_state": 7,
        "speed_comp_mps": 0.0,
        "max_rcs": -8.0,
        "roi_x1": 200.0,
        "roi_y1": 200.0,
        "roi_x2": 260.0,
        "roi_y2": 260.0,
    }
    vru_unmatched_cam = {
        "conflict_id": "f1:cf002",
        "conflict_type": "UNMATCHED_CAMERA_DETECTION",
        "class_name": "pedestrian",
        "det_score": 0.88,
        "roi_x1": 300.0,
        "roi_y1": 200.0,
        "roi_x2": 390.0,
        "roi_y2": 420.0,
    }
    cross_modal = {
        "conflict_id": "f1:cf003",
        "conflict_type": "CROSS_MODAL_MATCH",
        "range_m": 8.0,
        "roi_x1": 400.0,
        "roi_y1": 200.0,
        "roi_x2": 500.0,
        "roi_y2": 350.0,
    }
    tiny_degenerate = {
        "conflict_id": "f1:cf004",
        "conflict_type": "UNMATCHED_RADAR_IN_FRUSTUM",
        "range_m": 10.0,
        "roi_x1": 10.0,
        "roi_y1": 10.0,
        "roi_x2": 12.0,
        "roi_y2": 12.0,
    }
    mid_radar_a = {
        "conflict_id": "f1:cf005",
        "conflict_type": "UNMATCHED_RADAR_IN_FRUSTUM",
        "range_m": 28.0,
        "cluster_point_count": 2,
        "valid_point_count": 2,
        "dominant_invalid_state": 0,
        "speed_comp_mps": 2.0,
        "max_rcs": 6.0,
        "roi_x1": 500.0,
        "roi_y1": 200.0,
        "roi_x2": 580.0,
        "roi_y2": 280.0,
    }
    mid_radar_b = {
        **mid_radar_a,
        "conflict_id": "f1:cf006",
    }

    assert compute_conflict_salience(cross_modal) == 0.0
    assert compute_conflict_salience(near_valid_moving_radar) > compute_conflict_salience(
        far_invalid_static_radar
    )
    assert compute_conflict_salience(vru_unmatched_cam) > compute_conflict_salience(
        far_invalid_static_radar
    )

    candidates = [
        far_invalid_static_radar,
        cross_modal,
        tiny_degenerate,
        mid_radar_b,
        near_valid_moving_radar,
        vru_unmatched_cam,
        mid_radar_a,
    ]
    top3 = select_salient_conflicts(candidates, max_rois_per_frame=3)
    assert len(top3) == 3
    assert all(r["conflict_type"] != "CROSS_MODAL_MATCH" for r in top3)
    assert "f1:cf004" not in {r["conflict_id"] for r in top3}
    # f1:cf000 and f1:cf002 are top-2, then tie-break cf005 < cf006
    assert top3[0]["conflict_id"] in {"f1:cf000", "f1:cf002"}
    assert top3[2]["conflict_id"] == "f1:cf005"

    top4 = select_salient_conflicts(candidates, max_rois_per_frame=4)
    assert len(top4) == 4
    top5 = select_salient_conflicts(candidates, max_rois_per_frame=5)
    assert len(top5) == 5


def _build_synthetic_workspace(
    tmp_path: Path,
) -> tuple[Path, Path, Path]:
    extracted = tmp_path / "extracted"
    img_dir = extracted / "samples" / "CAM_FRONT"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Frame f_dark_red: dark background with a bright red ROI patch at (100..220, 100..220)
    im1 = Image.new("RGB", (320, 240), (8, 8, 10))
    for x in range(100, 220):
        for y in range(100, 220):
            im1.putpixel((x, y), (240, 20, 20))
    im1.save(img_dir / "f1.jpg")

    # Frame f_bright_green: bright green scene
    im2 = Image.new("RGB", (320, 240), (30, 210, 40))
    im2.save(img_dir / "f2.jpg")

    # Frame f_dark_gray: dark scene with high-speed radar conflict
    im3 = Image.new("RGB", (320, 240), (15, 15, 18))
    im3.save(img_dir / "f3.jpg")

    rt_path = tmp_path / "runtime.duckdb"
    lance_path = tmp_path / "vectors.lance"
    conn = duckdb.connect(str(rt_path))
    try:
        init_runtime_schema(conn)
        conn.execute(
            """
            INSERT INTO scenes_runtime VALUES
            ('sc_a', 'syn1', 'scene-a', 'lg1', 'boston', '2026-01-01', 2, 's1', 's2'),
            ('sc_b', 'syn2', 'scene-b', 'lg2', 'singapore', '2026-01-02', 1, 's3', 's3');
            INSERT INTO samples VALUES
            ('s1', 'sc_a', 'syn1', 1000, NULL, 's2'),
            ('s2', 'sc_a', 'syn1', 2000, 's1', NULL),
            ('s3', 'sc_b', 'syn2', 3000, NULL, NULL);
            INSERT INTO ego_poses VALUES
            ('ep1', 's1', 'sc_a', 'syn1', 'CAM_FRONT', 1000, 0,0,0, 1,0,0,0, 12.0, 0.0, 0.01, -0.2),
            ('ep2', 's2', 'sc_a', 'syn1', 'CAM_FRONT', 2000, 10,0,0, 1,0,0,0, 2.0, 0.0, 0.25, -4.5),
            ('ep3', 's3', 'sc_b', 'syn2', 'CAM_FRONT', 3000, 20,0,0, 1,0,0,0, 15.0, 0.0, 0.02, 0.5);
            INSERT INTO camera_frames VALUES
            ('f1', 's1', 'sc_a', 'syn1', 'CAM_FRONT', 'ep1', 'cs1', 1000,
             'samples/CAM_FRONT/f1.jpg', 320, 240, 18.0, 0.02, 0.85, 40.0),
            ('f2', 's2', 'sc_a', 'syn1', 'CAM_FRONT', 'ep2', 'cs1', 2000,
             'samples/CAM_FRONT/f2.jpg', 320, 240, 145.0, 0.01, 0.02, 60.0),
            ('f3', 's3', 'sc_b', 'syn2', 'CAM_FRONT', 'ep3', 'cs1', 3000,
             'samples/CAM_FRONT/f3.jpg', 320, 240, 16.0, 0.08, 0.90, 35.0);
            """
        )

        # f1 gets 6 non-match conflicts + 1 CROSS_MODAL_MATCH to test cap=4 & exclusion
        for i in range(6):
            conn.execute(
                """
                INSERT INTO projected_conflicts VALUES
                (?, 'f1', 's1', 'sc_a', 'syn1', 'CAM_FRONT', 'UNMATCHED_RADAR_IN_FRUSTUM',
                 'cl', NULL, NULL, NULL, 160.0, 160.0, 100.0, 100.0, 220.0, 220.0,
                 ?, ?, 15.0, 0.0, 3.0, 0.0, 3.0, 2.5, 10.0, 8.0, 2, 2, 0, 0, 3, 1, 80.0);
                """,
                [f"f1:cf{i:03d}", 10.0 + i * 10.0, 10.0 + i * 10.0],
            )
        conn.execute(
            """
            INSERT INTO projected_conflicts VALUES
            ('f1:cf999', 'f1', 's1', 'sc_a', 'syn1', 'CAM_FRONT', 'CROSS_MODAL_MATCH',
             'cl', 'd1', 'car', 0.9, 160.0, 160.0, 100.0, 100.0, 220.0, 220.0,
             8.0, 8.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 15.0, 3, 3, 0, 0, 3, 1, 0.0),
            ('f2:cf000', 'f2', 's2', 'sc_a', 'syn1', 'CAM_FRONT', 'UNMATCHED_CAMERA_DETECTION',
             NULL, 'd2', 'pedestrian', 0.85, 150.0, 120.0, 110.0, 60.0, 190.0, 180.0,
             NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
             NULL, NULL, NULL, NULL, NULL, NULL, NULL),
            ('f3:cf000', 'f3', 's3', 'sc_b', 'syn2', 'CAM_FRONT', 'UNMATCHED_RADAR_IN_FRUSTUM',
             'cl3', NULL, NULL, NULL, 120.0, 120.0, 60.0, 60.0, 180.0, 180.0,
             18.0, 18.0, 18.0, 0.0, 8.0, 0.0, 8.0, 7.5, 12.0, 10.0, 3, 3, 0, 0, 3, 1, 120.0);
            """
        )
    finally:
        conn.close()
    return extracted, rt_path, lance_path


def test_streaming_siglip_indexer_synthetic_idempotent(tmp_path: Path) -> None:
    """Verify ROI cap, CROSS_MODAL_MATCH exclusion, unit norms, and version idempotency."""
    extracted, rt_path, lance_path = _build_synthetic_workspace(tmp_path)
    stub = _StubImageEncoder()

    s1 = index_siglip_embeddings(
        extracted,
        rt_path,
        lance_path,
        version="syn1",
        max_rois_per_frame=4,
        flush_interval_frames=1,
        encoder=stub,
    )
    assert s1.frames_indexed == 2
    # f1 capped at 4 ROIs + f2 has 1 ROI = 5
    assert s1.rois_indexed == 5
    assert s1.excluded_cross_modal_matches == 1

    # Add syn2 without touching syn1, then re-index syn1 idempotently.
    s2 = index_siglip_embeddings(
        extracted,
        rt_path,
        lance_path,
        version="syn2",
        max_rois_per_frame=4,
        encoder=stub,
    )
    assert s2.frames_indexed == 1
    assert s2.rois_indexed == 1

    s1_again = index_siglip_embeddings(
        extracted,
        rt_path,
        lance_path,
        version="syn1",
        max_rois_per_frame=3,
        encoder=stub,
    )
    assert s1_again.frames_indexed == 2
    # f1 capped at 3 ROIs + f2 has 1 ROI = 4
    assert s1_again.rois_indexed == 4

    db = lancedb.connect(str(lance_path))
    assert set(db.list_tables().tables) == {FRAME_VECTORS_TABLE, ROI_VECTORS_TABLE}
    f_tbl = db.open_table(FRAME_VECTORS_TABLE)
    r_tbl = db.open_table(ROI_VECTORS_TABLE)
    assert f_tbl.count_rows() == 3  # 2 (syn1) + 1 (syn2)
    assert r_tbl.count_rows() == 5  # 4 (syn1) + 1 (syn2)

    roi_rows = r_tbl.to_arrow().to_pylist()
    assert all(r["conflict_type"] != "CROSS_MODAL_MATCH" for r in roi_rows)
    for r in roi_rows:
        norm = float(np.linalg.norm(np.array(r["vector"], dtype=np.float32)))
        assert norm == pytest.approx(1.0, abs=1e-4)


def test_visual_sql_and_hybrid_rrf_synthetic_determinism(tmp_path: Path) -> None:
    """Verify Visual, SQL, and Hybrid RRF retrieval modes and deterministic ranking."""
    extracted, rt_path, lance_path = _build_synthetic_workspace(tmp_path)
    img_enc = _StubImageEncoder()
    txt_enc = _StubTextEncoder()

    for ver in ("syn1", "syn2"):
        index_siglip_embeddings(
            extracted, rt_path, lance_path, version=ver, max_rois_per_frame=4, encoder=img_enc
        )

    vis = VisualRetriever(lance_path, rt_path, text_encoder=txt_enc)
    sql = SqlTelemetryRetriever(rt_path)
    hyb = HybridRetriever(rt_path, lance_path, text_encoder=txt_enc)

    # Visual ROI query for "red" finds the red ROI inside dark frame f1.
    roi_hits = vis.search_rois("red object", top_k=5, deduplicate_frames=True)
    assert roi_hits[0].sample_data_token == "f1"
    assert roi_hits[0].top_conflict_type == "UNMATCHED_RADAR_IN_FRUSTUM"

    # Visual frame query for "green" finds f2.
    frame_hits = vis.search_frames("bright green", top_k=5)
    assert frame_hits[0].sample_data_token == "f2"

    # SQL-only filter: dark frames with valid moving radar
    sql_hits = sql.search(
        TelemetryFilter(
            max_mean_luma=30.0,
            conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
            require_valid_radar=True,
            min_speed_comp_mps=5.0,
        ),
        top_k=10,
    )
    assert [h.sample_data_token for h in sql_hits] == ["f3"]
    assert sql_hits[0].telemetry["ego_speed_mps"] == pytest.approx(15.0)

    # Pure ego-kinematic query (hardest braking) without conflict constraints
    brake_hits = sql.search(TelemetryFilter(sort_by="hardest_braking"), top_k=3)
    assert brake_hits[0].sample_data_token == "f2"

    # Hybrid RRF with require_telemetry_match=True hard-filters to SQL matches
    hyb_hits_1 = hyb.search(
        visual_query="dark night road",
        telemetry_filter=TelemetryFilter(
            max_mean_luma=40.0,
            conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
        ),
        top_k=5,
        rrf_config=RRFConfig(require_telemetry_match=True),
    )
    hyb_hits_2 = hyb.search(
        visual_query="dark night road",
        telemetry_filter=TelemetryFilter(
            max_mean_luma=40.0,
            conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
        ),
        top_k=5,
        rrf_config=RRFConfig(require_telemetry_match=True),
    )
    assert {h.sample_data_token for h in hyb_hits_1} == {"f1", "f3"}
    assert [h.model_dump() for h in hyb_hits_1] == [h.model_dump() for h in hyb_hits_2]

    # Pure RRF unit check
    fused = fuse_reciprocal_rank(
        {"a": frame_hits, "b": roi_hits},
        {"a": 1.0, "b": 1.0},
        rrf_k=60,
    )
    assert len(fused) >= 2


def test_indexing_and_retrieval_runtime_leakage_guards(tmp_path: Path) -> None:
    """Verify eval/ paths are blocked and indexing/retrieval modules have zero eval references."""
    with pytest.raises(PermissionError):
        index_siglip_embeddings(tmp_path, EVAL_DB_PATH, tmp_path / "l.lance", "v1.0-mini")
    with pytest.raises(PermissionError):
        index_siglip_embeddings(tmp_path, RUNTIME_DB_PATH, EVAL_DIR / "bad.lance", "v1.0-mini")
    with pytest.raises(PermissionError):
        VisualRetriever(EVAL_DIR / "bad.lance", text_encoder=_StubTextEncoder())
    with pytest.raises(PermissionError):
        SqlTelemetryRetriever(EVAL_DB_PATH)
    with pytest.raises(PermissionError):
        HybridRetriever(EVAL_DB_PATH, tmp_path / "l.lance", text_encoder=_StubTextEncoder())

    pkg_root = PROJECT_ROOT / "src" / "sotif_mine"
    for sub in ("indexing", "retrieval"):
        for py_file in (pkg_root / sub).rglob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            assert "eval_db_path" not in src
            assert "sotif_eval.duckdb" not in src
            assert "sotif_mine.eval" not in src


def test_real_v1_0_mini_lance_index_invariants_and_retrieval() -> None:
    """Verify real v1.0-mini LanceDB index invariants and semantic/hybrid retrieval."""
    assert RUNTIME_DB_PATH.is_file()
    assert LANCE_DIR.exists()

    db = lancedb.connect(str(LANCE_DIR))
    assert set(db.list_tables().tables) >= {FRAME_VECTORS_TABLE, ROI_VECTORS_TABLE}

    f_tbl = db.open_table(FRAME_VECTORS_TABLE)
    r_tbl = db.open_table(ROI_VECTORS_TABLE)

    f_arrow = f_tbl.to_arrow()
    r_arrow = r_tbl.to_arrow()
    assert f_arrow.num_rows == 2424
    assert r_arrow.num_rows > 0
    assert r_arrow.num_rows <= 2424 * 4

    # Verify zero forbidden eval columns in LanceDB tables.
    forbidden = {"description", "is_night", "is_rain", "split", "oracle_label", "gt_category_name"}
    assert forbidden.isdisjoint(f_arrow.column_names)
    assert forbidden.isdisjoint(r_arrow.column_names)

    # Verify CROSS_MODAL_MATCH exclusion and per-frame ROI cap <= 4.
    r_types = r_arrow["conflict_type"].to_pylist()
    assert "CROSS_MODAL_MATCH" not in set(r_types)
    assert set(r_types) <= {"UNMATCHED_RADAR_IN_FRUSTUM", "UNMATCHED_CAMERA_DETECTION"}

    per_frame_counts: dict[str, int] = {}
    for tok in r_arrow["sample_data_token"].to_pylist():
        per_frame_counts[tok] = per_frame_counts.get(tok, 0) + 1
    assert max(per_frame_counts.values()) <= 4

    # Verify embedding dimension (768) and unit L2 norms on sample vectors.
    sample_vecs = np.asarray(f_arrow["vector"].slice(0, 16).to_pylist(), dtype=np.float32)
    assert sample_vecs.shape == (16, 768)
    norms = np.linalg.norm(sample_vecs, axis=1)
    np.testing.assert_allclose(norms, np.ones(16, dtype=np.float32), atol=1e-4)

    # SQL retrieval on real v1.0-mini
    sql = SqlTelemetryRetriever(RUNTIME_DB_PATH)
    sql_hits = sql.search(
        TelemetryFilter(
            dataset_version="v1.0-mini",
            conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
            require_valid_radar=True,
            max_range_m=30.0,
            min_speed_comp_mps=1.0,
        ),
        top_k=10,
    )
    assert len(sql_hits) > 0
    assert all(h.telemetry["range_m"] <= 30.0 for h in sql_hits)

    # Semantic vision-text alignment sanity check (night vs bright day luma separation)
    hyb = HybridRetriever(RUNTIME_DB_PATH, LANCE_DIR)
    night_hits = hyb.visual.search_frames(
        "dark night urban street with car headlights",
        top_k=10,
        dataset_version="v1.0-mini",
    )
    day_hits = hyb.visual.search_frames(
        "bright sunny daytime city road",
        top_k=10,
        dataset_version="v1.0-mini",
    )
    meta = sql.fetch_frame_metadata(
        [h.sample_data_token for h in night_hits + day_hits]
    )
    night_luma = float(
        np.mean([meta[h.sample_data_token]["telemetry"]["mean_luma"] for h in night_hits])
    )
    day_luma = float(
        np.mean([meta[h.sample_data_token]["telemetry"]["mean_luma"] for h in day_hits])
    )
    assert night_luma < day_luma, (
        f"Expected night query mean_luma ({night_luma:.2f}) < day query ({day_luma:.2f})"
    )

    # Hybrid determinism check
    h1 = hyb.search(
        visual_query="pedestrian crossing street at night",
        telemetry_filter=TelemetryFilter(
            dataset_version="v1.0-mini",
            conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
            max_range_m=40.0,
        ),
        top_k=5,
    )
    h2 = hyb.search(
        visual_query="pedestrian crossing street at night",
        telemetry_filter=TelemetryFilter(
            dataset_version="v1.0-mini",
            conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
            max_range_m=40.0,
        ),
        top_k=5,
    )
    assert len(h1) == 5
    assert [x.sample_data_token for x in h1] == [x.sample_data_token for x in h2]


def test_stage2_cpu_siglip_text_encoder_zero_vram_subprocess() -> None:
    """Verify Stage 2 CPU-only SigLIP2 text encoding allocates 0 MB CUDA VRAM in a clean process."""
    script = """
import json
import numpy as np
import torch
from sotif_mine.config import LANCE_DIR, RUNTIME_DB_PATH
from sotif_mine.retrieval import CpuSiglipTextEncoder, HybridRetriever, TelemetryFilter

enc = CpuSiglipTextEncoder()
vec = enc.encode_text("pedestrian crossing dark street at night")
assert vec.shape == (768,)
assert vec.dtype == np.float32
assert np.isfinite(vec).all()
assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

hyb = HybridRetriever(RUNTIME_DB_PATH, LANCE_DIR, text_encoder=enc)
hits = hyb.search(
    visual_query="pedestrian crossing dark street at night",
    telemetry_filter=TelemetryFilter(
        dataset_version="v1.0-mini",
        conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
    ),
    top_k=5,
)
assert len(hits) == 5

report = {
    "cuda_available": torch.cuda.is_available(),
    "cuda_initialized": torch.cuda.is_initialized(),
    "memory_allocated_bytes": (
        torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    ),
    "max_memory_allocated_bytes": (
        torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    ),
    "num_hits": len(hits),
}
print(json.dumps(report))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    last_line = proc.stdout.strip().splitlines()[-1]
    report = json.loads(last_line)
    assert report["cuda_initialized"] is False, f"Stage 2 initialized CUDA! {report}"
    assert report["memory_allocated_bytes"] == 0, f"Non-zero VRAM allocated: {report}"
    assert report["max_memory_allocated_bytes"] == 0, f"Non-zero peak VRAM: {report}"
    assert report["num_hits"] == 5
