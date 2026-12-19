"""API, leakage-isolation, and static SPA tests for the M8 FastAPI inspector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import httpx
from fastapi.testclient import TestClient

from sotif_mine.agent.schemas import (
    CriticAssessment,
    FrameQualitySignals,
    MeasuredRadarTelemetry,
    QueryPlan,
    TriageCandidateResult,
    TriageResponse,
    VerificationPacket,
)
from sotif_mine.api import create_app
from sotif_mine.config import PROJECT_ROOT, RUNTIME_DB_PATH
from sotif_mine.retrieval.types import RetrievalHit

FORBIDDEN_RESPONSE_KEYS: frozenset[str] = frozenset(
    {
        "oracle_label",
        "oracle_reason",
        "gt_canonical_class",
        "expected_abstain",
        "expected_abstention_reasons",
        "gt_count",
        "allowed_scene_tokens",
        "gt_boxes_3d",
        "eval_scenes",
        "description",
    }
)


def _assert_no_forbidden_keys(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in FORBIDDEN_RESPONSE_KEYS, (
                f"Forbidden non-runtime key {k!r} leaked at {path}.{k}"
            )
            _assert_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f"{path}[{i}]")


def _sample_mini_conflict() -> tuple[str, str, str, str, float, float, float]:
    conn = duckdb.connect(str(RUNTIME_DB_PATH), read_only=True)
    try:
        row = conn.execute(
            """
            SELECT sample_data_token, sample_token, scene_token, conflict_id,
                   u, v, COALESCE(range_m, 12.5)
            FROM projected_conflicts
            WHERE conflict_type = 'UNMATCHED_RADAR_IN_FRUSTUM'
              AND range_m IS NOT NULL
            ORDER BY conflict_id
            LIMIT 1;
            """
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    return (
        str(row[0]),
        str(row[1]),
        str(row[2]),
        str(row[3]),
        float(row[4]),
        float(row[5]),
        float(row[6]),
    )


class _MockPipeline:
    def __init__(self, *, fail_connect: bool = False) -> None:
        self.fail_connect = fail_connect

    def run(
        self,
        query: str,
        *,
        dataset_version: str = "v1.0-mini",
        allowed_scene_tokens: list[str] | None = None,
        top_k: int = 10,
        verify_top_n: int = 3,
        keep_alive: str | int = "5m",
    ) -> TriageResponse:
        del allowed_scene_tokens, top_k, verify_top_n, keep_alive
        if self.fail_connect:
            raise httpx.ConnectError("mock ollama offline")

        sdt, st, scn, cid, u, v, rng = _sample_mini_conflict()
        target = MeasuredRadarTelemetry(
            conflict_id=cid,
            conflict_type="UNMATCHED_RADAR_IN_FRUSTUM",
            u_px=u,
            v_px=v,
            roi_xyxy=(max(0.0, u - 20.0), max(0.0, v - 20.0), u + 20.0, v + 20.0),
            range_m=rng,
            speed_comp_mps=3.2,
            vx_comp_mps=2.0,
            vy_comp_mps=2.5,
            max_rcs_dbsm=8.0,
        )
        fq = FrameQualitySignals(
            mean_luma=62.0,
            glare_ratio=0.01,
            dark_pixel_ratio=0.1,
            blur_laplacian=120.0,
            ego_speed_mps=4.5,
            ego_yaw_rate_rad_s=0.02,
            ego_accel_mps2=-0.1,
        )
        ver = VerificationPacket(
            sample_data_token=sdt,
            sample_token=st,
            scene_token=scn,
            dataset_version=dataset_version,
            channel="CAM_FRONT",
            image_width=1600,
            image_height=900,
            raw_image_path="mock.jpg",
            overlay_image_path="mock_ov.jpg",
            roi_crop_image_path="mock_roi.jpg",
            frame_quality=fq,
            target_conflict=target,
            detector_boxes_count=2,
            projected_radar_points_count=10,
        )
        critic = CriticAssessment(
            attribution_label="CAMERA_MISS_RADAR_CATCH",
            abstained=False,
            abstention_reason="NONE",
            confidence=0.88,
            suspected_object_class="pedestrian",
            cited_telemetry={
                "range_m": rng,
                "speed_comp_mps": 3.2,
                "vx_comp_mps": 2.0,
                "vy_comp_mps": 2.5,
                "max_rcs_dbsm": 8.0,
                "u_px": u,
                "v_px": v,
            },
            visual_evidence="Mock visual evidence matching crosshair.",
            root_cause_summary="Mock camera miss caught by radar.",
            sotif_triggering_condition="Low contrast target.",
        )
        hit = RetrievalHit(
            sample_data_token=sdt,
            sample_token=st,
            scene_token=scn,
            dataset_version=dataset_version,
            channel="CAM_FRONT",
            filename="mock.jpg",
            score=0.91,
            rank=1,
            retrieval_mode="hybrid_rrf",
            source_ranks={"visual_frame": 1, "telemetry_sql": 1},
            source_scores={"visual_frame": 0.25},
            top_conflict_id=cid,
        )
        plan = QueryPlan(
            original_query=query,
            query_intent="cross_modal_conflict",
            visual_query=query,
        )
        cand = TriageCandidateResult(
            rank=1,
            retrieval_hit=hit,
            verification=ver,
            critic=critic,
            effective_label="CAMERA_MISS_RADAR_CATCH",
            calibrated_abstained=False,
            calibrated_abstention_reasons=[],
            latency_ms=42.0,
        )
        return TriageResponse(
            query=query,
            model_id="mock-vlm",
            think_enabled=None,
            query_plan=plan,
            abstained=False,
            abstention_reason="NONE",
            summary="Mock verified 1 candidate.",
            retrieval_hits=[hit],
            candidates=[cand],
            total_latency_ms=55.0,
            stage_latencies_ms={
                "planner_ms": 5.0,
                "retrieval_ms": 8.0,
                "verifier_ms": 12.0,
                "critic_ms": 30.0,
            },
        )


def test_health_and_showcase_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    health_data = h.json()
    assert health_data["status"] == "ok"
    assert "v1.0-mini" in health_data["available_versions"]

    sc_resp = client.get("/api/showcase")
    assert sc_resp.status_code == 200
    items = sc_resp.json()
    assert len(items) == 6
    categories = {item["category"] for item in items}
    assert {
        "camera_miss",
        "radar_ghost",
        "radar_miss",
        "consistent_agreement",
        "abstain",
    }.issubset(categories)

    for item in items:
        detail = client.get(f"/api/showcase/{item['case_id']}")
        assert detail.status_code == 200, f"Failed for {item['case_id']}: {detail.text}"
        body = detail.json()
        _assert_no_forbidden_keys(body)
        assert body["source"] == "precomputed_heldout_test"
        if item["candidate_count"] > 0:
            assert len(body["candidates"]) == item["candidate_count"]
            frame = body["candidates"][0]["frame"]
            assert frame["image_width"] > 0
            assert frame["image_height"] > 0
            assert frame["raw_image_url"].endswith("/image")
            assert len(frame["projected_conflicts"]) >= 1
        else:
            assert body["abstained"] is True

    missing = client.get("/api/showcase/does_not_exist")
    assert missing.status_code == 404


def test_frame_and_image_endpoints() -> None:
    sdt, _st, _scn, cid, _u, _v, _rng = _sample_mini_conflict()
    app = create_app()
    client = TestClient(app)

    r = client.get(f"/api/frames/v1.0-mini/{sdt}", params={"selected_conflict_id": cid})
    assert r.status_code == 200
    payload = r.json()
    _assert_no_forbidden_keys(payload)
    assert payload["sample_data_token"] == sdt
    assert payload["selected_conflict_id"] == cid
    assert len(payload["radar_clusters"]) >= 1
    assert payload["camera_fov"]["hfov_rad"] > 0.0

    img = client.get(f"/api/frames/v1.0-mini/{sdt}/image")
    assert img.status_code == 200
    assert img.headers["content-type"].startswith("image/jpeg")
    assert len(img.content) > 1000

    assert client.get("/api/frames/v1.0-mini/nonexistent_token").status_code == 404
    assert client.get("/api/frames/v1.0-mini/nonexistent_token/image").status_code == 404


def test_live_query_with_mock_pipeline_and_error_handling() -> None:
    app = create_app(
        default_version="v1.0-mini",
        pipeline_factory=lambda _v: _MockPipeline(fail_connect=False),  # type: ignore[arg-type,return-value]
    )
    client = TestClient(app)

    bad = client.post("/api/query", json={"query": ""})
    assert bad.status_code == 422

    ok = client.post(
        "/api/query",
        json={"query": "camera misses night object", "version": "v1.0-mini"},
    )
    assert ok.status_code == 200
    data = ok.json()
    _assert_no_forbidden_keys(data)
    assert data["source"] == "live_s4"
    assert len(data["candidates"]) == 1
    faith = data["candidates"][0]["faithfulness"]
    assert faith is not None
    assert faith["passed"] is True
    assert faith["matched_count"] == 7
    assert faith["fabricated_count"] == 0

    app_down = create_app(
        default_version="v1.0-mini",
        pipeline_factory=lambda _v: _MockPipeline(fail_connect=True),  # type: ignore[arg-type,return-value]
    )
    client_down = TestClient(app_down)
    down = client_down.post(
        "/api/query",
        json={"query": "camera misses night object", "version": "v1.0-mini"},
    )
    assert down.status_code == 503


def test_static_ui_served_when_built(tmp_path: Path) -> None:
    # Verify against real web/dist if built, otherwise use a temp bundle.
    real_dist = PROJECT_ROOT / "web" / "dist"
    if (real_dist / "index.html").is_file():
        app = create_app(static_dir=real_dist)
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "SOTIF-Mine" in resp.text
        assert client.get("/api/nonexistent").status_code == 404
    else:
        fake_dist = tmp_path / "dist"
        fake_dist.mkdir()
        (fake_dist / "index.html").write_text("<html><title>SOTIF-Mine</title></html>")
        app = create_app(static_dir=fake_dist)
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        assert "SOTIF-Mine" in resp.text
        # Also ensure showcase missing dir degrades cleanly.
        empty_app = create_app(showcase_dir=tmp_path / "no_showcase", static_dir=fake_dist)
        empty_client = TestClient(empty_app)
        assert json.loads(empty_client.get("/api/showcase").text) == []
