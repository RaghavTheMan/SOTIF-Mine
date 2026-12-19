"""Unit tests for ROI Upgrade Package (ROI #1 stats, ROI #2 Hybrid S5, ROI #3 blinding)."""

from __future__ import annotations

import json
import re

import pytest

from sotif_mine.agent.hybrid_s5 import (
    HybridS5Config,
    apply_hybrid_s5_decision,
    compute_b3_prior_label,
)
from sotif_mine.agent.schemas import (
    AbstentionConfig,
    CitedMeasurement,
    CriticAssessment,
    FrameQualitySignals,
    MeasuredRadarTelemetry,
    VerificationPacket,
)
from sotif_mine.config import PROJECT_ROOT
from sotif_mine.eval.metrics import (
    CANONICAL_ORACLE_LABELS,
    holm_bonferroni_adjust,
    paired_bootstrap_macro_f1_delta,
    scene_clustered_bootstrap_ci,
    scene_clustered_bootstrap_macro_f1,
)


def _make_packet(
    *,
    conflict_type: str = "UNMATCHED_RADAR_IN_FRUSTUM",
    valid_pts: int = 2,
    inv_state: int = 0,
    speed: float = 3.5,
    rcs: float = 12.0,
    triggers: list[str] | None = None,
) -> VerificationPacket:
    tc = MeasuredRadarTelemetry(
        conflict_id="sd:cf000",
        conflict_type=conflict_type,  # type: ignore[arg-type]
        u_px=500.0,
        v_px=400.0,
        roi_xyxy=(480.0, 380.0, 520.0, 420.0),
        range_m=15.0 if conflict_type != "UNMATCHED_CAMERA_DETECTION" else None,
        speed_comp_mps=speed if conflict_type != "UNMATCHED_CAMERA_DETECTION" else None,
        max_rcs_dbsm=rcs if conflict_type != "UNMATCHED_CAMERA_DETECTION" else None,
        valid_point_count=valid_pts if conflict_type != "UNMATCHED_CAMERA_DETECTION" else None,
        dominant_invalid_state=inv_state if conflict_type != "UNMATCHED_CAMERA_DETECTION" else None,
    )
    fq = FrameQualitySignals(
        mean_luma=50.0,
        glare_ratio=0.01,
        dark_pixel_ratio=0.1,
        blur_laplacian=100.0,
        ego_speed_mps=5.0,
        ego_yaw_rate_rad_s=0.0,
        ego_accel_mps2=0.0,
    )
    return VerificationPacket(
        sample_data_token="sd",
        sample_token="st",
        scene_token="sc",
        dataset_version="v1.0-trainval",
        channel="CAM_FRONT",
        image_width=1600,
        image_height=900,
        raw_image_path="raw.jpg",
        overlay_image_path="ov.jpg",
        roi_crop_image_path="roi.jpg",
        frame_quality=fq,
        target_conflict=tc,
        detector_boxes_count=2,
        projected_radar_points_count=12,
        abstention_triggers=list(triggers or []),  # type: ignore[arg-type]
    )


def _make_critic(
    label: str = "RADAR_GHOST_CLUTTER",
    *,
    confidence: float = 0.75,
    abstained: bool = False,
    reason: str = "NONE",
) -> CriticAssessment:
    return CriticAssessment(
        attribution_label=label,  # type: ignore[arg-type]
        abstained=abstained,
        abstention_reason=reason,  # type: ignore[arg-type]
        confidence=confidence,
        suspected_object_class="none_or_unknown",
        cited_telemetry=CitedMeasurement(u_px=500.0, v_px=400.0),
        visual_evidence="test evidence",
        root_cause_summary="test summary",
        sotif_triggering_condition="test condition",
    )


def test_holm_bonferroni_adjust_exact_step_down() -> None:
    raw = {"a": 0.01, "b": 0.02, "c": 0.04}
    adj = holm_bonferroni_adjust(raw)
    # m=3: rank 0 -> 0.01*3=0.03; rank 1 -> max(0.03, 0.02*2)=0.04; rank 2 -> max(0.04, 0.04*1)=0.04
    assert adj["a"] == pytest.approx(0.03)
    assert adj["b"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.04)
    assert adj["a"] <= adj["b"] <= adj["c"]


def test_scene_clustered_bootstrap_ci_and_macro_f1() -> None:
    recs = [
        {
            "scene_token": "s1",
            "oracle_label": "CAMERA_MISS_RADAR_CATCH",
            "effective_label": "CAMERA_MISS_RADAR_CATCH",
            "v": 1.0,
        },
        {
            "scene_token": "s1",
            "oracle_label": "RADAR_GHOST_CLUTTER",
            "effective_label": "RADAR_GHOST_CLUTTER",
            "v": 1.0,
        },
        {
            "scene_token": "s2",
            "oracle_label": "CAMERA_MISS_RADAR_CATCH",
            "effective_label": "RADAR_GHOST_CLUTTER",
            "v": 0.0,
        },
        {
            "scene_token": "s2",
            "oracle_label": "RADAR_GHOST_CLUTTER",
            "effective_label": "RADAR_GHOST_CLUTTER",
            "v": 0.0,
        },
        {
            "scene_token": "s3",
            "oracle_label": "RADAR_MISS_CAMERA_CATCH",
            "effective_label": "RADAR_MISS_CAMERA_CATCH",
            "v": 1.0,
        },
        {
            "scene_token": "s4",
            "oracle_label": "CONSISTENT_AGREEMENT",
            "effective_label": "CONSISTENT_AGREEMENT",
            "v": 1.0,
        },
    ]
    ci = scene_clustered_bootstrap_ci(recs, lambda r: float(r["v"]), n_bootstrap=300, seed=7)
    assert ci["n_records"] == 6
    assert ci["n_scenes"] == 4
    assert ci["ci95"][0] <= ci["mean"] <= ci["ci95"][1]

    mf1 = scene_clustered_bootstrap_macro_f1(recs, CANONICAL_ORACLE_LABELS, n_bootstrap=300, seed=7)
    assert mf1["n_records"] == 6
    assert mf1["n_scenes"] == 4
    assert 0.0 <= mf1["ci95"][0] <= mf1["mean"] <= mf1["ci95"][1] <= 1.0

    delta = paired_bootstrap_macro_f1_delta(
        [r["oracle_label"] for r in recs],
        [r["oracle_label"] for r in recs],
        [r["effective_label"] for r in recs],
        CANONICAL_ORACLE_LABELS,
        n_bootstrap=200,
        seed=7,
    )
    assert delta["f1_a"] == 1.0
    assert delta["mean_delta"] >= 0.0


def test_apply_hybrid_s5_decision_precedence() -> None:
    abs_cfg = AbstentionConfig(min_critic_confidence=0.55)
    s5_cfg = HybridS5Config(mode="confidence_fusion", override_conf_threshold=0.85)

    # 1) Deterministic trigger ALWAYS wins over prior and VLM.
    pkt_trig = _make_packet(triggers=["BEYOND_RELIABLE_RANGE"])
    prior = compute_b3_prior_label(pkt_trig, s5_cfg)
    assert prior == "CAMERA_MISS_RADAR_CATCH"
    lbl, is_abs, reasons = apply_hybrid_s5_decision(
        pkt_trig, _make_critic("CAMERA_MISS_RADAR_CATCH", confidence=0.95), prior, abs_cfg, s5_cfg
    )
    assert lbl == "ABSTAIN_INSUFFICIENT_EVIDENCE"
    assert is_abs is True
    assert reasons == ["BEYOND_RELIABLE_RANGE"]

    # 2) Moderate-confidence VLM ghost override preserves CAMERA_MISS prior.
    pkt_clean = _make_packet(triggers=[])
    lbl, is_abs, reasons = apply_hybrid_s5_decision(
        pkt_clean, _make_critic("RADAR_GHOST_CLUTTER", confidence=0.75), prior, abs_cfg, s5_cfg
    )
    assert lbl == "CAMERA_MISS_RADAR_CATCH"
    assert is_abs is False
    assert reasons == []

    # 3) High-confidence VLM ghost override is respected.
    lbl, is_abs, reasons = apply_hybrid_s5_decision(
        pkt_clean, _make_critic("RADAR_GHOST_CLUTTER", confidence=0.90), prior, abs_cfg, s5_cfg
    )
    assert lbl == "RADAR_GHOST_CLUTTER"
    assert is_abs is False

    # 4) Explicit VLM abstention is never overridden.
    lbl, is_abs, reasons = apply_hybrid_s5_decision(
        pkt_clean,
        _make_critic(
            "ABSTAIN_INSUFFICIENT_EVIDENCE",
            confidence=0.40,
            abstained=True,
            reason="HEAVY_OCCLUSION_OR_AMBIGUOUS",
        ),
        prior,
        abs_cfg,
        s5_cfg,
    )
    assert lbl == "ABSTAIN_INSUFFICIENT_EVIDENCE"
    assert is_abs is True


def test_blinded_spotcheck_r2_has_zero_gt_leakage() -> None:
    html_path = PROJECT_ROOT / "eval" / "trainval" / "oracle_spotcheck_blinded_r2.html"
    if not html_path.is_file():
        pytest.skip("Blinded R2 HTML not generated")
    raw_html = html_path.read_text(encoding="utf-8")
    m = re.search(r"const ITEMS = (\[.*?\]);\nconst STORAGE_KEY", raw_html, flags=re.S)
    assert m is not None, "Could not parse ITEMS JSON from blinded HTML"
    items = json.loads(m.group(1).replace("<\\/", "</"))
    assert len(items) == 50

    banned_keys = {
        "oracle_label",
        "oracle_reason",
        "gt_category_name",
        "gt_canonical_class",
        "matched_annotation_token",
        "is_exclusion_mask",
        "gt_visibility_level",
        "gt_num_lidar_pts",
        "gt_num_radar_pts",
        "det_gt_iou",
        "cluster_gt_bev_dist_m",
        "scene_description",
        "split",
    }
    for it in items:
        assert banned_keys.isdisjoint(it.keys())
        assert str(it["full_overlay_data_uri"]).startswith("data:image/jpeg;base64,")
        assert str(it["crop_overlay_data_uri"]).startswith("data:image/jpeg;base64,")

    # Verify zero leaked oracle_reason strings anywhere in embedded JSON payload.
    payload_str = m.group(1)
    for leaked in (
        "visible_canonical_gt_missed_by_camera",
        "no_gt_object_within_eval_radius",
        "visible_canonical_gt_missed_by_radar",
        "cross_modal_verified_canonical_gt",
        "barrier_cone_exclusion_mask",
        "radar_present_in_bev_margin",
        "human.pedestrian",
        "vehicle.car",
    ):
        assert leaked not in payload_str
