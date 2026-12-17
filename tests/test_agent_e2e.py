"""Unit and live E2E smoke tests for Milestone 4 agentic triage & calibrated abstention."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
import torch

from sotif_mine.agent import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    AbstentionConfig,
    AgenticTriagePipeline,
    CitedMeasurement,
    CriticAssessment,
    DeterministicGeometricVerifier,
    FrameQualitySignals,
    MeasuredRadarTelemetry,
    OllamaClient,
    VerificationPacket,
    apply_calibrated_abstention,
    deterministic_plan_query,
    inline_json_schema,
)
from sotif_mine.config import get_settings
from sotif_mine.eval.faithfulness import score_faithfulness, summarize_faithfulness_batch


def _make_dummy_packet(
    *,
    range_m: float | None = 18.4,
    speed_comp_mps: float | None = 3.2,
    max_rcs_dbsm: float | None = 7.5,
    conflict_type: str = "UNMATCHED_RADAR_IN_FRUSTUM",
    mean_luma: float = 42.0,
    dark_pixel_ratio: float = 0.45,
    glare_ratio: float = 0.01,
    blur_laplacian: float = 35.0,
    valid_point_count: int | None = 2,
    abstention_triggers: list[str] | None = None,
) -> VerificationPacket:
    return VerificationPacket(
        sample_data_token="dummy_sd",
        sample_token="dummy_sample",
        scene_token="dummy_scene",
        dataset_version="v1.0-mini",
        channel="CAM_FRONT",
        image_width=1600,
        image_height=900,
        raw_image_path="raw.jpg",
        overlay_image_path="overlay.jpg",
        roi_crop_image_path="roi.jpg",
        frame_quality=FrameQualitySignals(
            mean_luma=mean_luma,
            glare_ratio=glare_ratio,
            dark_pixel_ratio=dark_pixel_ratio,
            blur_laplacian=blur_laplacian,
            ego_speed_mps=6.5,
            ego_yaw_rate_rad_s=0.02,
            ego_accel_mps2=-0.1,
        ),
        target_conflict=MeasuredRadarTelemetry(
            conflict_id="dummy_sd:cf000",
            conflict_type=conflict_type,  # type: ignore[arg-type]
            cluster_id="cl_0" if range_m is not None else None,
            detection_id="det_0" if conflict_type != "UNMATCHED_RADAR_IN_FRUSTUM" else None,
            detected_class="pedestrian" if conflict_type != "UNMATCHED_RADAR_IN_FRUSTUM" else None,
            det_score=0.82 if conflict_type != "UNMATCHED_RADAR_IN_FRUSTUM" else None,
            u_px=812.5,
            v_px=490.0,
            roi_xyxy=(760.0, 420.0, 860.0, 560.0),
            range_m=range_m,
            depth_m=range_m,
            ego_x_m=range_m,
            ego_y_m=-0.4 if range_m is not None else None,
            vx_comp_mps=1.2 if speed_comp_mps is not None else None,
            vy_comp_mps=3.0 if speed_comp_mps is not None else None,
            speed_comp_mps=speed_comp_mps,
            radial_vel_mps=-1.1 if speed_comp_mps is not None else None,
            max_rcs_dbsm=max_rcs_dbsm,
            mean_rcs_dbsm=max_rcs_dbsm,
            cluster_point_count=3 if range_m is not None else None,
            valid_point_count=valid_point_count,
            invalid_point_count=1 if range_m is not None else None,
            dominant_invalid_state=0 if range_m is not None else None,
            dominant_ambig_state=3 if range_m is not None else None,
            dominant_dyn_prop=0 if range_m is not None else None,
            nearest_det_dist_px=125.0 if conflict_type == "UNMATCHED_RADAR_IN_FRUSTUM" else None,
        ),
        detector_boxes_count=2,
        projected_radar_points_count=6,
        abstention_triggers=abstention_triggers or [],  # type: ignore[arg-type]
    )


def test_inline_json_schema_resolves_all_defs() -> None:
    """Ensure CriticAssessment JSON schema has no leftover $defs or $ref for Ollama GBNF."""
    inlined = inline_json_schema(CriticAssessment.model_json_schema())
    assert "$defs" not in inlined
    blob = str(inlined)
    assert "$ref" not in blob


def test_deterministic_planner_handles_cross_modal_and_unsupported() -> None:
    """Verify query planner decomposes cross-modal queries and flags unsupported modalities."""
    plan = deterministic_plan_query("Dark night camera misses caught by moving radar within 35 m")
    assert plan.query_intent == "cross_modal_conflict"
    assert plan.telemetry_filter.conflict_types == ["UNMATCHED_RADAR_IN_FRUSTUM"]
    assert plan.telemetry_filter.max_mean_luma == 70.0
    assert plan.telemetry_filter.min_speed_comp_mps == 1.0
    assert plan.telemetry_filter.max_range_m == 35.0
    assert plan.telemetry_filter.class_names is None

    unans_lidar = deterministic_plan_query(
        "Find pedestrians with low LiDAR point cloud intensity in heavy snowstorm"
    )
    assert unans_lidar.query_intent == "unanswerable_or_out_of_corpus"
    assert unans_lidar.unsupported_reason is not None

    unans_speed = deterministic_plan_query("Cars moving faster than 120 m/s in thermal IR")
    assert unans_speed.query_intent == "unanswerable_or_out_of_corpus"


def test_faithfulness_scorer_exact_tolerances_and_fabrication_detection() -> None:
    """Verify +-0.2 m, +-0.2 m/s, +-0.5 dBsm bounds and fabrication rejection."""
    pkt = _make_dummy_packet(range_m=18.4, speed_comp_mps=3.2, max_rcs_dbsm=7.5)

    good = CriticAssessment(
        attribution_label="CAMERA_MISS_RADAR_CATCH",
        abstained=False,
        abstention_reason="NONE",
        confidence=0.88,
        suspected_object_class="pedestrian",
        cited_telemetry=CitedMeasurement(
            range_m=18.55,  # within +-0.2 m
            speed_comp_mps=3.35,  # within +-0.2 m/s
            max_rcs_dbsm=7.1,  # within +-0.5 dBsm
        ),
        visual_evidence="Zoomed crop at yellow crosshair shows a pedestrian at 18.4 m.",
        root_cause_summary=(
            "Low-light camera miss caught by radar moving at 3.2 m/s with 7.5 dBsm RCS."
        ),
        sotif_triggering_condition="Low-light pedestrian camera miss.",
    )
    rep_good = score_faithfulness(good, pkt)
    assert rep_good.passed is True
    assert rep_good.fabricated_count == 0
    assert rep_good.mismatched_count == 0

    bad_range = good.model_copy(
        update={
            "cited_telemetry": CitedMeasurement(
                range_m=18.9,  # 0.5 m off (> 0.2 m)
                speed_comp_mps=3.2,
                max_rcs_dbsm=7.5,
            )
        }
    )
    rep_bad_range = score_faithfulness(bad_range, pkt)
    assert rep_bad_range.passed is False
    assert rep_bad_range.mismatched_count >= 1

    # Camera-only conflict has no radar range/RCS; citing radar values must be flagged fabricated.
    cam_only_pkt = _make_dummy_packet(
        range_m=None,
        speed_comp_mps=None,
        max_rcs_dbsm=None,
        conflict_type="UNMATCHED_CAMERA_DETECTION",
    )
    fabricated_cam = CriticAssessment(
        attribution_label="RADAR_MISS_CAMERA_CATCH",
        abstained=False,
        abstention_reason="NONE",
        confidence=0.80,
        suspected_object_class="pedestrian",
        cited_telemetry=CitedMeasurement(range_m=22.0),
        visual_evidence="Pedestrian detected in camera box.",
        root_cause_summary="Radar missed pedestrian at 22.0 m.",
        sotif_triggering_condition="Low-RCS VRU missed by radar.",
    )
    rep_fab = score_faithfulness(fabricated_cam, cam_only_pkt)
    assert rep_fab.passed is False
    assert rep_fab.fabricated_count >= 2

    batch_summary = summarize_faithfulness_batch([rep_good, rep_bad_range])
    assert batch_summary["count"] == 2
    assert batch_summary["pass_rate"] == 0.5


def test_calibrated_abstention_triggers_and_verifier_overlay_rendering(tmp_path: Path) -> None:
    """Verify DeterministicGeometricVerifier renders overlay+ROI and abstention rules fire."""
    settings = get_settings()
    verifier = DeterministicGeometricVerifier(
        runtime_db_path=settings.runtime_db_path,
        extracted_root=settings.data_extracted_dir / "v1.0-mini",
        output_dir=tmp_path / "verifier_cache",
    )

    conn = duckdb.connect(str(settings.runtime_db_path), read_only=True)
    try:
        row = conn.execute(
            """
            SELECT sample_data_token, conflict_id
            FROM projected_conflicts
            WHERE dataset_version = 'v1.0-mini'
              AND conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM'
              AND range_m > 55.0
            ORDER BY conflict_id
            LIMIT 1;
            """
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    pkt = verifier.verify(str(row[0]), target_conflict_id=str(row[1]), render_images=True)
    assert Path(pkt.overlay_image_path).is_file()
    assert Path(pkt.roi_crop_image_path).is_file()
    assert "BEYOND_RELIABLE_RANGE" in pkt.abstention_triggers

    # Even if critic tried not to abstain, calibrated abstention must enforce it.
    non_abst_critic = CriticAssessment(
        attribution_label="RADAR_GHOST_CLUTTER",
        abstained=False,
        abstention_reason="NONE",
        confidence=0.90,
        suspected_object_class="infrastructure_or_clutter",
        cited_telemetry=CitedMeasurement(range_m=pkt.target_conflict.range_m),
        visual_evidence="Far target.",
        root_cause_summary="Far return.",
        sotif_triggering_condition="Long range.",
    )
    eff_label, cal_abst, reasons = apply_calibrated_abstention(
        pkt, non_abst_critic, AbstentionConfig()
    )
    assert cal_abst is True
    assert eff_label == "ABSTAIN_INSUFFICIENT_EVIDENCE"
    assert "BEYOND_RELIABLE_RANGE" in reasons

    # Low critic confidence must also trigger abstention on an otherwise clean packet.
    clean_pkt = _make_dummy_packet()
    low_conf = non_abst_critic.model_copy(update={"confidence": 0.30})
    eff2, cal2, reasons2 = apply_calibrated_abstention(clean_pkt, low_conf, AbstentionConfig())
    assert cal2 is True
    assert eff2 == "ABSTAIN_INSUFFICIENT_EVIDENCE"
    assert "HEAVY_OCCLUSION_OR_AMBIGUOUS" in reasons2


def test_verifier_blocks_eval_paths(tmp_path: Path) -> None:
    """Verify runtime verifier refuses eval/ paths via assert_runtime_path_allowed."""
    settings = get_settings()
    with pytest.raises(PermissionError):
        DeterministicGeometricVerifier(
            runtime_db_path=settings.eval_db_path,
            extracted_root=settings.data_extracted_dir / "v1.0-mini",
            output_dir=tmp_path,
        )


def test_agentic_pipeline_e2e_live_ollama(tmp_path: Path) -> None:
    """Live E2E smoke test: CPU SigLIP2 + DuckDB + Geometric Verifier + Locked Ollama VLM."""
    settings = get_settings()
    client = OllamaClient(base_url=settings.ollama_base_url)
    installed = {str(m.get("name") or "") for m in client.list_models()}
    assert DEFAULT_VLM_MODEL in installed, (
        f"Locked VLM {DEFAULT_VLM_MODEL!r} not pulled in Ollama; installed={sorted(installed)}"
    )

    client.unload_all_models()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pipeline = AgenticTriagePipeline(
        runtime_db_path=settings.runtime_db_path,
        lance_dir=settings.lance_dir,
        extracted_root=settings.data_extracted_dir / "v1.0-mini",
        verifier_cache_dir=tmp_path / "e2e_cache",
        model=DEFAULT_VLM_MODEL,
        think=DEFAULT_VLM_THINK,
        ollama_base_url=settings.ollama_base_url,
    )

    try:
        # 1) Cross-modal moving radar catch in low-light frame.
        res_radar = pipeline.run(
            "Find dark low-light scenes where camera missed a moving object caught by radar",
            dataset_version="v1.0-mini",
            top_k=6,
            verify_top_n=2,
        )
        assert 1 <= len(res_radar.candidates) <= 2
        for cand in res_radar.candidates:
            faith = score_faithfulness(cand.critic, cand.verification)
            assert faith.passed, f"Faithfulness failed: {faith.summary}"

        # 2) Unmatched camera detection (no radar telemetry fabrication allowed).
        res_cam = pipeline.run(
            "Find pedestrians detected by camera that radar missed",
            dataset_version="v1.0-mini",
            top_k=6,
            verify_top_n=1,
        )
        assert len(res_cam.candidates) == 1
        faith_cam = score_faithfulness(
            res_cam.candidates[0].critic, res_cam.candidates[0].verification
        )
        assert faith_cam.fabricated_count == 0
        assert faith_cam.passed, f"Camera-only faithfulness failed: {faith_cam.summary}"

        # 3) Negative / out-of-corpus queries must trigger calibrated abstention.
        res_neg_sensor = pipeline.run(
            "Show frames with low LiDAR point cloud intensity in a heavy snowstorm",
            dataset_version="v1.0-mini",
            top_k=5,
            verify_top_n=1,
        )
        assert res_neg_sensor.abstained is True
        assert res_neg_sensor.abstention_reason == "OUT_OF_CORPUS_OR_NO_EVIDENCE"

        res_neg_visual = pipeline.run(
            "polar bear on snowy road",
            dataset_version="v1.0-mini",
            top_k=5,
            verify_top_n=1,
        )
        assert res_neg_visual.abstained is True
        assert res_neg_visual.abstention_reason in {
            "OUT_OF_CORPUS_OR_NO_EVIDENCE",
            "LOW_RETRIEVAL_CONFIDENCE",
        }

        # Hardware discipline check: Stage 2 PyTorch CUDA VRAM = 0 and total GPU VRAM <= 11.5 GiB.
        if torch.cuda.is_available():
            assert torch.cuda.max_memory_allocated() == 0
        vram_used_mb = client.sample_gpu_vram_mb()
        if vram_used_mb is not None:
            assert vram_used_mb <= 11776.0, (
                f"Total GPU VRAM {vram_used_mb} MB exceeded 11.5 GiB"
            )
    finally:
        client.unload_model(DEFAULT_VLM_MODEL)
