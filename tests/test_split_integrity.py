"""Milestone 5 tests: version-scoped isolation, splits, checkpointing, queries, and spotcheck."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import duckdb
import lancedb
import numpy as np
import pytest
import torch
from PIL import Image

from sotif_mine.config import (
    EVAL_DB_PATH,
    EVAL_DIR,
    LANCE_DIR,
    RUNTIME_DB_PATH,
    assert_runtime_path_allowed,
    resolve_version_paths,
)
from sotif_mine.eval import validate_oracle_spotcheck
from sotif_mine.indexing import (
    FRAME_VECTORS_TABLE,
    ROI_VECTORS_TABLE,
    index_siglip_embeddings,
)
from sotif_mine.ingest.schema import init_runtime_schema
from sotif_mine.perception.detector import run_rtdetr_detection

_FORBIDDEN_RUNTIME_TABLES: frozenset[str] = frozenset(
    {
        "eval_scenes",
        "gt_boxes_3d",
        "gt_boxes_2d_proj",
        "eval_conflict_oracle",
    }
)
_FORBIDDEN_RUNTIME_COLUMNS: frozenset[str] = frozenset(
    {
        "description",
        "is_night",
        "is_rain",
        "split",
        "visibility_level",
        "num_lidar_pts",
        "num_radar_pts",
        "canonical_class",
        "is_exclusion_mask",
        "annotation_token",
    }
)


class _StubImageEncoder:
    """Minimal RGB image encoder stub for synthetic resume unit tests."""

    embedding_dim = 8
    device_str = "cpu"
    fp16 = False

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        vecs: list[np.ndarray] = []
        for im in images:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            mean_rgb = arr.mean(axis=(0, 1)) / 255.0
            v = np.array(
                [mean_rgb[0], mean_rgb[1], mean_rgb[2], 0.5, 0.2, 0.1, 0.1, 0.1],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v) + 1e-12
            vecs.append(v)
        return np.vstack(vecs).astype(np.float32)


class _StubProcessor:
    """Minimal deterministic RT-DETRv2 processor stub for synthetic resume unit tests."""

    def __call__(
        self,
        images: list[Image.Image],
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        _ = return_tensors
        return {"pixel_values": torch.zeros((len(images), 3, 32, 32), dtype=torch.float32)}

    def post_process_object_detection(
        self,
        outputs: object,
        threshold: float = 0.25,
        target_sizes: list[tuple[int, int]] | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        _ = outputs
        _ = threshold
        sizes = target_sizes or []
        results: list[dict[str, torch.Tensor]] = []
        for h, w in sizes:
            results.append(
                {
                    "scores": torch.tensor([0.91], dtype=torch.float32),
                    "labels": torch.tensor([2], dtype=torch.int64),
                    "boxes": torch.tensor(
                        [[10.0, 10.0, min(float(w), 90.0), min(float(h), 90.0)]],
                        dtype=torch.float32,
                    ),
                }
            )
        return results


class _StubDetectorModel:
    """Minimal deterministic RT-DETRv2 model stub that can fail once on a target call."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.config = SimpleNamespace(id2label={0: "person", 2: "car"})
        self.calls = 0
        self.fail_on_call = fail_on_call

    def eval(self) -> _StubDetectorModel:
        return self

    def to(self, _device: object) -> _StubDetectorModel:
        return self

    def __call__(self, **kwargs: torch.Tensor) -> SimpleNamespace:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("Simulated mid-run detector interruption")
        n = int(kwargs["pixel_values"].shape[0])
        return SimpleNamespace(
            logits=torch.zeros((n, 1, 3), dtype=torch.float32),
            pred_boxes=torch.zeros((n, 1, 4), dtype=torch.float32),
        )


class _InterruptingImageEncoder(_StubImageEncoder):
    """Image encoder stub that raises once to simulate an interrupted Stage 1 index run."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("Simulated mid-run SigLIP indexing interruption")
        return super().encode_images(images)


def test_version_scoped_paths_preserve_mini_and_block_eval_trainval() -> None:
    """Verify mini paths stay untouched while trainval uses isolated version-scoped dirs."""
    mini = resolve_version_paths("v1.0-mini")
    assert mini.runtime_db_path == RUNTIME_DB_PATH
    assert mini.lance_dir == LANCE_DIR
    assert mini.eval_db_path == EVAL_DB_PATH

    tv = resolve_version_paths("v1.0-trainval")
    assert tv.scope == "trainval"
    assert tv.runtime_db_path != RUNTIME_DB_PATH
    assert tv.lance_dir != LANCE_DIR
    assert tv.eval_db_path != EVAL_DB_PATH
    assert tv.runtime_db_path.parent.name == "trainval"
    assert tv.eval_db_path.parent.name == "trainval"

    assert_runtime_path_allowed(tv.runtime_db_path)
    assert_runtime_path_allowed(tv.lance_dir)
    with pytest.raises(PermissionError):
        assert_runtime_path_allowed(tv.eval_db_path)
    with pytest.raises(PermissionError):
        assert_runtime_path_allowed(EVAL_DIR / "trainval" / "splits.json")


def _build_two_scene_synthetic_store(tmp_path: Path) -> tuple[Path, Path, Path]:
    extracted = tmp_path / "extracted"
    cam_dir = extracted / "samples" / "CAM_FRONT"
    cam_dir.mkdir(parents=True, exist_ok=True)
    for idx, color in enumerate([(30, 60, 90), (200, 40, 40)], start=1):
        im = Image.new("RGB", (160, 120), color)
        im.save(cam_dir / f"f{idx}.jpg")

    rt_path = tmp_path / "runtime.duckdb"
    lance_path = tmp_path / "vectors.lance"
    conn = duckdb.connect(str(rt_path))
    try:
        init_runtime_schema(conn)
        conn.execute(
            """
            INSERT INTO scenes_runtime VALUES
            ('sc1', 'syn_ckpt', 'scene-1', 'l1', 'boston', '2026-01-01', 1, 's1', 's1'),
            ('sc2', 'syn_ckpt', 'scene-2', 'l2', 'singapore', '2026-01-01', 1, 's2', 's2');
            INSERT INTO samples VALUES
            ('s1', 'sc1', 'syn_ckpt', 1000, NULL, NULL),
            ('s2', 'sc2', 'syn_ckpt', 2000, NULL, NULL);
            INSERT INTO ego_poses VALUES
            ('ep1', 's1', 'sc1', 'syn_ckpt', 'CAM_FRONT', 1000, 0,0,0, 1,0,0,0, 5.0, 0,0,0),
            ('ep2', 's2', 'sc2', 'syn_ckpt', 'CAM_FRONT', 2000, 5,0,0, 1,0,0,0, 6.0, 0,0,0);
            INSERT INTO camera_frames VALUES
            ('f1', 's1', 'sc1', 'syn_ckpt', 'CAM_FRONT', 'ep1', 'cs1', 1000,
             'samples/CAM_FRONT/f1.jpg', 160, 120, 60.0, 0.0, 0.1, 45.0),
            ('f2', 's2', 'sc2', 'syn_ckpt', 'CAM_FRONT', 'ep2', 'cs1', 2000,
             'samples/CAM_FRONT/f2.jpg', 160, 120, 80.0, 0.0, 0.1, 55.0);
            INSERT INTO projected_conflicts VALUES
            ('f1:cf000', 'f1', 's1', 'sc1', 'syn_ckpt', 'CAM_FRONT', 'UNMATCHED_RADAR_IN_FRUSTUM',
             'cl1', NULL, NULL, NULL, 80.0, 60.0, 40.0, 20.0, 120.0, 100.0,
             15.0, 15.0, 15.0, 0.0, 3.0, 0.0, 3.0, 2.0, 10.0, 10.0, 2, 2, 0, 0, 3, 1, 80.0),
            ('f2:cf000', 'f2', 's2', 'sc2', 'syn_ckpt', 'CAM_FRONT', 'UNMATCHED_RADAR_IN_FRUSTUM',
             'cl2', NULL, NULL, NULL, 80.0, 60.0, 40.0, 20.0, 120.0, 100.0,
             18.0, 18.0, 18.0, 0.0, 4.0, 0.0, 4.0, 3.0, 12.0, 12.0, 2, 2, 0, 0, 3, 1, 80.0);
            """
        )
    finally:
        conn.close()
    return extracted, rt_path, lance_path


def test_stage1_detect_and_index_resume_are_crash_safe(tmp_path: Path) -> None:
    """Verify interrupted detect/index runs resume cleanly with zero duplicate rows."""
    extracted, rt_path, lance_path = _build_two_scene_synthetic_store(tmp_path)

    proc = _StubProcessor()
    failing_model = _StubDetectorModel(fail_on_call=2)
    with pytest.raises(RuntimeError, match="Simulated mid-run detector interruption"):
        run_rtdetr_detection(
            extracted,
            rt_path,
            version="syn_ckpt",
            model_id="stub/rtdetr",
            batch_size=1,
            fp16=False,
            resume=True,
            checkpoint_scenes=1,
            detector_pair=(proc, failing_model),
        )

    # First scene committed; resume completes second scene and skips first.
    resumed_model = _StubDetectorModel(fail_on_call=None)
    det_summary = run_rtdetr_detection(
        extracted,
        rt_path,
        version="syn_ckpt",
        model_id="stub/rtdetr",
        batch_size=1,
        fp16=False,
        resume=True,
        checkpoint_scenes=1,
        detector_pair=(proc, resumed_model),
    )
    assert det_summary.scenes_skipped == 1
    assert det_summary.frames_processed == 2
    assert det_summary.total_detections == 2
    assert resumed_model.calls == 1

    # Re-running with resume=True skips all scenes (0 model calls).
    cached_summary = run_rtdetr_detection(
        extracted,
        rt_path,
        version="syn_ckpt",
        model_id="stub/rtdetr",
        batch_size=1,
        fp16=False,
        resume=True,
        detector_pair=(proc, _StubDetectorModel(fail_on_call=1)),
    )
    assert cached_summary.scenes_skipped == 2
    assert cached_summary.total_detections == 2

    # SigLIP indexing interruption during scene 2 (call 3 = frames of scene 2).
    fail_enc = _InterruptingImageEncoder(fail_on_call=3)
    with pytest.raises(RuntimeError, match="Simulated mid-run SigLIP indexing interruption"):
        index_siglip_embeddings(
            extracted,
            rt_path,
            lance_path,
            version="syn_ckpt",
            max_rois_per_frame=4,
            resume=True,
            checkpoint_scenes=1,
            encoder=fail_enc,
        )

    ok_enc = _InterruptingImageEncoder(fail_on_call=None)
    idx_summary = index_siglip_embeddings(
        extracted,
        rt_path,
        lance_path,
        version="syn_ckpt",
        max_rois_per_frame=4,
        resume=True,
        checkpoint_scenes=1,
        encoder=ok_enc,
    )
    assert idx_summary.scenes_skipped == 1
    assert idx_summary.frames_indexed == 2
    assert idx_summary.rois_indexed == 2

    db = lancedb.connect(str(lance_path))
    assert db.open_table(FRAME_VECTORS_TABLE).count_rows() == 2
    assert db.open_table(ROI_VECTORS_TABLE).count_rows() == 2


def test_trainval_meta_analysis_and_runtime_isolation() -> None:
    """Verify meta_blob_analysis.json and zero GT leakage in trainval runtime DB."""
    tv = resolve_version_paths("v1.0-trainval")
    meta_json = tv.eval_dir / "meta_blob_analysis.json"
    assert meta_json.is_file(), f"Missing {meta_json}"
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    assert meta["total_scenes_in_meta"] == 850
    assert len(meta["parts"]) == 10
    rec = meta["recommended_pair"]
    assert sorted(rec["parts"]) == [6, 10]
    assert rec["night_scenes"] == 85
    assert rec["rain_scenes"] == 72

    assert tv.runtime_db_path.is_file()
    assert tv.eval_db_path.is_file()
    rt_conn = duckdb.connect(str(tv.runtime_db_path), read_only=True)
    ev_conn = duckdb.connect(str(tv.eval_db_path), read_only=True)
    try:
        tables = {row[0] for row in rt_conn.execute("SHOW TABLES;").fetchall()}
        assert tables.isdisjoint(_FORBIDDEN_RUNTIME_TABLES)
        for tbl in tables:
            cols = {row[0] for row in rt_conn.execute(f"DESCRIBE {tbl};").fetchall()}
            assert cols.isdisjoint(_FORBIDDEN_RUNTIME_COLUMNS)

        descriptions = [
            row[0] for row in ev_conn.execute("SELECT description FROM eval_scenes;").fetchall()
        ]
        assert len(descriptions) == 170
        rt_rows = rt_conn.execute("SELECT * FROM scenes_runtime;").fetchall()
        rt_blob = " ".join(str(cell) for row in rt_rows for cell in row)
        for desc in descriptions:
            assert desc not in rt_blob
    finally:
        rt_conn.close()
        ev_conn.close()


def test_trainval_splits_are_scene_disjoint_and_stratified() -> None:
    """Verify zero scene/frame overlap, mini-in-dev pinning, and night/rain in both splits."""
    tv = resolve_version_paths("v1.0-trainval")
    splits_path = tv.eval_dir / "splits.json"
    assert splits_path.is_file()
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    dev_tokens = set(splits["dev_scene_tokens"])
    test_tokens = set(splits["test_scene_tokens"])
    assert len(dev_tokens) + len(test_tokens) == 170
    assert dev_tokens.isdisjoint(test_tokens)

    for cond in ("day_dry", "day_rain", "night_dry", "night_rain"):
        assert splits["dev_summary"]["conditions"][cond] > 0
        assert splits["test_summary"]["conditions"][cond] > 0

    ev_conn = duckdb.connect(str(tv.eval_db_path), read_only=True)
    mini_conn = duckdb.connect(str(EVAL_DB_PATH), read_only=True)
    rt_conn = duckdb.connect(str(tv.runtime_db_path), read_only=True)
    try:
        db_splits = ev_conn.execute(
            "SELECT scene_token, scene_name, split FROM eval_scenes WHERE dataset_version = ?;",
            ["v1.0-trainval"],
        ).fetchall()
        assert len(db_splits) == 170
        db_dev = {str(r[0]) for r in db_splits if r[2] == "dev"}
        db_test = {str(r[0]) for r in db_splits if r[2] == "test"}
        assert db_dev == dev_tokens
        assert db_test == test_tokens

        mini_names = {
            str(r[0])
            for r in mini_conn.execute("SELECT scene_name FROM eval_scenes;").fetchall()
        }
        test_names = {str(r[1]) for r in db_splits if r[2] == "test"}
        assert mini_names.isdisjoint(test_names), (
            f"v1.0-mini scene leaked into trainval test split: {mini_names & test_names}"
        )

        # Verify zero sample/frame overlap across dev/test in runtime DB.
        dev_list = sorted(dev_tokens)
        test_list = sorted(test_tokens)
        d_ph = ", ".join(["?"] * len(dev_list))
        t_ph = ", ".join(["?"] * len(test_list))
        dev_frames = {
            str(r[0])
            for r in rt_conn.execute(
                f"SELECT sample_data_token FROM camera_frames WHERE scene_token IN ({d_ph});",
                dev_list,
            ).fetchall()
        }
        test_frames = {
            str(r[0])
            for r in rt_conn.execute(
                f"SELECT sample_data_token FROM camera_frames WHERE scene_token IN ({t_ph});",
                test_list,
            ).fetchall()
        }
        assert dev_frames.isdisjoint(test_frames)
        assert len(dev_frames) + len(test_frames) > 35_000
    finally:
        ev_conn.close()
        mini_conn.close()
        rt_conn.close()


def test_trainval_scale_lance_and_queries_and_spotcheck() -> None:
    """Verify trainval scale invariants, 80-query suite, and 50-frame spot-check HTML."""
    tv = resolve_version_paths("v1.0-trainval")
    rt_conn = duckdb.connect(str(tv.runtime_db_path), read_only=True)
    try:
        n_scenes = rt_conn.execute("SELECT COUNT(*) FROM scenes_runtime;").fetchone()[0]
        n_frames = rt_conn.execute("SELECT COUNT(*) FROM camera_frames;").fetchone()[0]
        n_pts = rt_conn.execute("SELECT COUNT(*) FROM radar_points;").fetchone()[0]
        assert n_scenes == 170
        assert n_frames == 41_184
        assert n_pts > 2_500_000
    finally:
        rt_conn.close()

    db = lancedb.connect(str(tv.lance_dir))
    f_tbl = db.open_table(FRAME_VECTORS_TABLE)
    r_tbl = db.open_table(ROI_VECTORS_TABLE)
    assert f_tbl.count_rows() == 41_184
    r_cnt = r_tbl.count_rows()
    assert 0 < r_cnt <= 41_184 * 4
    assert r_tbl.search().where("conflict_type = 'CROSS_MODAL_MATCH'").limit(1).to_list() == []

    # 80-query suite check
    q_path = tv.eval_dir / "benchmark_queries.json"
    assert q_path.is_file()
    suite = json.loads(q_path.read_text(encoding="utf-8"))
    assert suite["total_queries"] == 80
    assert suite["regime_counts"] == {
        "cross_modal_conflict": 20,
        "kinematic_radar": 20,
        "unanswerable_abstention": 20,
        "visual_semantic": 20,
    }
    for q in suite["queries"]:
        if q["regime"] == "unanswerable_abstention":
            assert q["expected_abstain"] is True
        else:
            assert q["expected_abstain"] is False
            assert q["dev_gt_frame_count"] >= 5
            assert q["test_gt_frame_count"] >= 1

    # 50-frame interactive spotcheck HTML + manifest + human export validation
    manifest_path = tv.eval_dir / "oracle_spotcheck_manifest.json"
    html_path = tv.eval_dir / "oracle_spotcheck_review.html"
    spotcheck_path = tv.eval_dir / "oracle_spotcheck_50.json"
    assert manifest_path.is_file()
    assert html_path.is_file()
    assert spotcheck_path.is_file()

    audit = validate_oracle_spotcheck(spotcheck_path, manifest_path)
    assert audit["total"] == 50
    assert audit["reviewed"] == 50
    assert audit["reviewer"] == "human"
    assert audit["correct"] == 39
    assert audit["incorrect"] == 4
    assert audit["uncertain"] == 7
    assert audit["decided_precision"] >= 0.85
    assert audit["passes_85pct_gate"] is True
    assert 0.0 <= audit["decided_wilson_95_ci"][0] <= audit["decided_precision"]
    assert audit["decided_precision"] <= audit["decided_wilson_95_ci"][1] <= 1.0
    assert 0.0 <= audit["strict_wilson_95_ci"][0] <= audit["strict_all_frame_rate"]
    assert audit["strict_all_frame_rate"] <= audit["strict_wilson_95_ci"][1] <= 1.0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_items"] == 50
    assert manifest["unique_frames"] == 50
    assert manifest["label_counts"] == {
        "CAMERA_MISS_RADAR_CATCH": 15,
        "CONSISTENT_AGREEMENT": 5,
        "EXCLUDED_UNMAPPED_OBJECT": 5,
        "RADAR_GHOST_CLUTTER": 15,
        "RADAR_MISS_CAMERA_CATCH": 10,
    }

    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in html_text
    assert "Export oracle_spotcheck_50.json" in html_text
    assert "http://" not in html_text and "https://" not in html_text
