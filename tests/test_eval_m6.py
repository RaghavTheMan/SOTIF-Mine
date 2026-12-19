"""Milestone 6 tests: specialized schemas, split-scoped retrieval, metrics, plots, and audit."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sotif_mine.agent import (
    CriticAssessment,
    CrossModalMatchCriticAssessment,
    UnmatchedCameraCriticAssessment,
    UnmatchedRadarCriticAssessment,
    get_critic_schema_for_conflict_type,
    inline_json_schema,
)
from sotif_mine.config import PROJECT_ROOT, resolve_version_paths
from sotif_mine.eval import (
    compute_abstention_metrics,
    compute_attribution_metrics,
    compute_faithfulness_metrics,
    compute_file_sha256,
    compute_query_retrieval_metrics,
    generate_eval_plots,
    is_label_physically_admissible,
    paired_bootstrap_delta,
)
from sotif_mine.retrieval import (
    HybridRetriever,
    RRFConfig,
    SqlTelemetryRetriever,
    TelemetryFilter,
    VisualRetriever,
)


class _DummyTextEncoder:
    """Fast deterministic unit-norm text encoder for split-isolation tests."""

    device_str = "cpu"

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.encode_text(t) for t in texts]).astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.standard_normal(768).astype(np.float32)
        v /= np.linalg.norm(v) + 1e-12
        return v


def test_conflict_specialized_schemas_enforce_physical_admissibility() -> None:
    """Verify M4 carry-forward conflict-type-specialized Pydantic schemas and GBNF inlining."""
    s_radar = get_critic_schema_for_conflict_type("UNMATCHED_RADAR_IN_FRUSTUM", specialize=True)
    s_cam = get_critic_schema_for_conflict_type("UNMATCHED_CAMERA_DETECTION", specialize=True)
    s_match = get_critic_schema_for_conflict_type("CROSS_MODAL_MATCH", specialize=True)
    s_gen = get_critic_schema_for_conflict_type("UNMATCHED_RADAR_IN_FRUSTUM", specialize=False)

    assert s_radar is UnmatchedRadarCriticAssessment
    assert s_cam is UnmatchedCameraCriticAssessment
    assert s_match is CrossModalMatchCriticAssessment
    assert s_gen is CriticAssessment

    for schema_cls, expected_enum in (
        (
            s_radar,
            {
                "CAMERA_MISS_RADAR_CATCH",
                "RADAR_GHOST_CLUTTER",
                "CONSISTENT_AGREEMENT",
                "ABSTAIN_INSUFFICIENT_EVIDENCE",
            },
        ),
        (
            s_cam,
            {
                "RADAR_MISS_CAMERA_CATCH",
                "CONSISTENT_AGREEMENT",
                "ABSTAIN_INSUFFICIENT_EVIDENCE",
            },
        ),
        (
            s_match,
            {"CONSISTENT_AGREEMENT", "ABSTAIN_INSUFFICIENT_EVIDENCE"},
        ),
    ):
        inlined = inline_json_schema(schema_cls.model_json_schema())
        assert "$defs" not in inlined
        assert "$ref" not in str(inlined)
        attr_enum = set(inlined["properties"]["attribution_label"]["enum"])
        assert attr_enum == expected_enum

    base_payload = {
        "abstained": False,
        "abstention_reason": "NONE",
        "confidence": 0.8,
        "suspected_object_class": "car",
        "cited_telemetry": {},
        "visual_evidence": "test",
        "root_cause_summary": "test",
        "sotif_triggering_condition": "test",
    }
    with pytest.raises(ValidationError):
        UnmatchedRadarCriticAssessment(
            attribution_label="RADAR_MISS_CAMERA_CATCH",  # type: ignore[arg-type]
            **base_payload,
        )
    with pytest.raises(ValidationError):
        UnmatchedCameraCriticAssessment(
            attribution_label="CAMERA_MISS_RADAR_CATCH",  # type: ignore[arg-type]
            **base_payload,
        )
    with pytest.raises(ValidationError):
        CrossModalMatchCriticAssessment(
            attribution_label="RADAR_GHOST_CLUTTER",  # type: ignore[arg-type]
            **base_payload,
        )


def test_split_scoped_retrieval_prevents_cross_split_leakage() -> None:
    """Verify LanceDB (frame/ROI), DuckDB SQL, and Hybrid RRF obey allowed_scene_tokens."""
    tv = resolve_version_paths("v1.0-trainval")
    splits = json.loads((tv.eval_dir / "splits.json").read_text(encoding="utf-8"))
    dev_scenes = list(splits["dev_scene_tokens"])
    test_scenes = list(splits["test_scene_tokens"])
    dev_set = set(dev_scenes)
    test_set = set(test_scenes)
    assert dev_set.isdisjoint(test_set)

    enc = _DummyTextEncoder()
    vis = VisualRetriever(tv.lance_dir, tv.runtime_db_path, text_encoder=enc)
    sql = SqlTelemetryRetriever(tv.runtime_db_path)
    hyb = HybridRetriever(tv.runtime_db_path, tv.lance_dir, text_encoder=enc)

    for label, allowed, allowed_set in (
        ("dev", dev_scenes, dev_set),
        ("test", test_scenes, test_set),
    ):
        f_hits = vis.search_frames(
            "pedestrian at night",
            top_k=15,
            dataset_version="v1.0-trainval",
            allowed_scene_tokens=allowed,
        )
        r_hits = vis.search_rois(
            "pedestrian at night",
            top_k=15,
            dataset_version="v1.0-trainval",
            allowed_scene_tokens=allowed,
            deduplicate_frames=True,
        )
        s_hits = sql.search(
            TelemetryFilter(
                dataset_version="v1.0-trainval",
                allowed_scene_tokens=allowed,
                conflict_types=["UNMATCHED_RADAR_IN_FRUSTUM"],
                sort_by="closest_range",
            ),
            top_k=15,
        )
        s_frame_hits = sql.search(
            TelemetryFilter(
                dataset_version="v1.0-trainval",
                allowed_scene_tokens=allowed,
                sort_by="darkest",
            ),
            top_k=15,
        )
        h_hits = hyb.search(
            visual_query="night pedestrian",
            telemetry_filter=TelemetryFilter(
                dataset_version="v1.0-trainval",
                allowed_scene_tokens=allowed,
            ),
            top_k=15,
            rrf_config=RRFConfig(force_sql=True),
        )
        for name, lst in (
            ("vis_frame", f_hits),
            ("vis_roi", r_hits),
            ("sql_conflict", s_hits),
            ("sql_frame", s_frame_hits),
            ("hybrid", h_hits),
        ):
            assert len(lst) == 15, f"{label}:{name} returned {len(lst)} hits"
            assert all(h.scene_token in allowed_set for h in lst), (
                f"Cross-split leakage detected in {label}:{name}"
            )


def test_eval_metrics_and_plots_smoke(tmp_path: Path) -> None:
    """Verify deterministic retrieval, attribution, abstention, faithfulness metrics & plots."""
    ret = compute_query_retrieval_metrics(["a", "b", "c", "d"], {"b", "d", "e"}, ks=(2, 4))
    assert ret["recall@2"] == pytest.approx(0.5)
    assert ret["recall@4"] == pytest.approx(2.0 / 3.0)
    assert ret["hit@2"] == 1.0
    assert ret["mrr@20"] == pytest.approx(0.5)
    # Hits at rank 2 (P@2=1/2) and rank 4 (P@4=2/4) over min(20, 3)=3
    assert ret["ap@20"] == pytest.approx((0.5 + 0.5) / 3.0)

    assert is_label_physically_admissible("UNMATCHED_RADAR_IN_FRUSTUM", "CAMERA_MISS_RADAR_CATCH")
    assert not is_label_physically_admissible(
        "UNMATCHED_RADAR_IN_FRUSTUM", "RADAR_MISS_CAMERA_CATCH"
    )
    assert not is_label_physically_admissible("CROSS_MODAL_MATCH", "RADAR_GHOST_CLUTTER")

    attr = compute_attribution_metrics(
        [
            {
                "conflict_type": "UNMATCHED_RADAR_IN_FRUSTUM",
                "oracle_label": "CAMERA_MISS_RADAR_CATCH",
                "raw_label": "CAMERA_MISS_RADAR_CATCH",
                "effective_label": "CAMERA_MISS_RADAR_CATCH",
            },
            {
                "conflict_type": "UNMATCHED_CAMERA_DETECTION",
                "oracle_label": "RADAR_MISS_CAMERA_CATCH",
                "raw_label": "CAMERA_MISS_RADAR_CATCH",
                "effective_label": "ABSTAIN_INSUFFICIENT_EVIDENCE",
                "calibrated_abstained": True,
            },
        ],
        n_bootstrap=100,
    )
    assert attr["physically_admissible_rate"]["mean"] == pytest.approx(0.5)
    assert attr["coverage"] == pytest.approx(0.5)

    abs_m = compute_abstention_metrics(
        [
            {
                "regime": "unanswerable_abstention",
                "expected_abstain": True,
                "expected_abstention_reasons": ["BEYOND_RELIABLE_RANGE"],
                "abstained": True,
                "abstention_reason": "BEYOND_RELIABLE_RANGE",
            },
            {
                "regime": "cross_modal_conflict",
                "expected_abstain": False,
                "abstained": False,
                "abstention_reason": "NONE",
            },
        ],
        n_bootstrap=100,
    )
    assert abs_m["accuracy"]["mean"] == 1.0
    assert abs_m["true_conflict_recall"]["mean"] == 1.0
    assert abs_m["reason_match_rate"]["mean"] == 1.0

    faith_m = compute_faithfulness_metrics(
        [
            {
                "faithfulness": {
                    "passed": True,
                    "score": 1.0,
                    "matched_count": 5,
                    "mismatched_count": 0,
                    "fabricated_count": 0,
                    "missing_core_citation": False,
                }
            }
        ],
        n_bootstrap=100,
    )
    assert faith_m["pass_rate"]["mean"] == 1.0

    delta = paired_bootstrap_delta([1.0, 1.0, 1.0, 0.8], [0.0, 0.1, 0.0, 0.2], n_bootstrap=200)
    assert delta["mean_delta"] > 0.7
    assert delta["ci95"][0] > 0.0

    # Smoke test plotting on real summary.json into tmp_path
    summary = json.loads(
        (PROJECT_ROOT / "experiments" / "m6_heldout_test" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    plots = generate_eval_plots(summary, tmp_path / "plots")
    assert len(plots) >= 4
    assert all(p.is_file() and p.stat().st_size > 1000 for p in plots)


def test_m6_heldout_test_freeze_audit_and_report_integrity() -> None:
    """Verify frozen config SHA-256, zero split leakage, Ollama unload, and eval report."""
    frozen_cfg = PROJECT_ROOT / "configs" / "frozen_test.yaml"
    exp_dir = PROJECT_ROOT / "experiments" / "m6_heldout_test"
    manifest_path = exp_dir / "run_manifest.json"
    summary_path = exp_dir / "summary.json"
    report_path = PROJECT_ROOT / "research" / "eval_report.md"

    assert frozen_cfg.is_file()
    assert manifest_path.is_file()
    assert summary_path.is_file()
    assert report_path.is_file()

    cfg_sha = compute_file_sha256(frozen_cfg)
    copy_sha = compute_file_sha256(exp_dir / "frozen_config.yaml")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert cfg_sha == copy_sha == manifest["config_sha256"] == summary["config_sha256"]
    assert summary["split"] == "test"
    assert summary["split_audit"]["active_split_scene_count"] == 102
    assert summary["split_audit"]["total_split_leakage_violations"] == 0
    assert summary["hardware_audit"]["stage2_torch_cuda_bytes"] == 0
    assert summary["hardware_audit"]["ollama_unloaded_ok"] is True
    assert summary["hardware_audit"]["peak_nvidia_vram_mb"] <= 11776.0
    assert set(summary["systems"].keys()) == {"B1", "B2", "B3", "S4"}
    assert set(summary["balanced_diagnostic"].keys()) == {"B1", "B3", "S4"}

    for plot_rel in summary["plots"]:
        assert (PROJECT_ROOT / plot_rel).is_file(), f"Missing plot {plot_rel}"

    report_text = report_path.read_text(encoding="utf-8")
    assert cfg_sha in report_text
    failure_rows = re.findall(r"^\|\s*\*\*\d+\*\*\s*\|", report_text, flags=re.MULTILINE)
    assert len(failure_rows) >= 10, f"Expected >= 10 failure cases, found {len(failure_rows)}"
