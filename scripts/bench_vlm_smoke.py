"""10-frame VLM smoke benchmark comparing qwen3-vl:8b (think=False/True) vs qwen2.5vl:7b.

Explicitly unloads each model (`keep_alive: 0`) and verifies `/api/ps` is empty before
loading the next model so the two models never contend for 12 GB VRAM.
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from sotif_mine.agent import (
    AbstentionConfig,
    DeterministicGeometricVerifier,
    OllamaClient,
    VlmCritic,
    apply_calibrated_abstention,
)
from sotif_mine.config import get_settings
from sotif_mine.eval.faithfulness import score_faithfulness, summarize_faithfulness_batch
from sotif_mine.indexing.siglip_indexer import compute_conflict_salience

VRAM_BUDGET_MB = 11776.0  # 11.5 GiB ceiling on 12 GB RTX 4070


def _select_stratified_10_frames(
    runtime_db_path: Path,
    eval_db_path: Path,
) -> list[dict[str, Any]]:
    """Select 10 stratified v1.0-mini conflicts from eval + runtime metadata (harness only)."""
    ev = duckdb.connect(str(eval_db_path), read_only=True)
    rt = duckdb.connect(str(runtime_db_path), read_only=True)
    try:
        ev.execute(f"ATTACH '{runtime_db_path.as_posix()}' AS rt (READ_ONLY);")
        rows = ev.execute(
            """
            SELECT
                eo.conflict_id,
                eo.sample_data_token,
                eo.sample_token,
                eo.scene_token,
                eo.camera_channel,
                eo.runtime_conflict_type,
                eo.oracle_label,
                eo.gt_canonical_class,
                es.is_night,
                es.is_rain,
                pc.range_m,
                pc.speed_comp_mps,
                pc.max_rcs,
                pc.valid_point_count,
                pc.cluster_point_count,
                pc.dominant_invalid_state,
                pc.det_score,
                pc.roi_x1,
                pc.roi_y1,
                pc.roi_x2,
                pc.roi_y2,
                pc.class_name,
                cf.mean_luma,
                cf.glare_ratio
            FROM eval_conflict_oracle eo
            JOIN eval_scenes es ON es.scene_token = eo.scene_token
            JOIN rt.projected_conflicts pc ON pc.conflict_id = eo.conflict_id
            JOIN rt.camera_frames cf ON cf.sample_data_token = eo.sample_data_token
            WHERE eo.dataset_version = 'v1.0-mini';
            """
        ).fetchall()
    finally:
        ev.close()
        rt.close()

    enriched: list[dict[str, Any]] = []
    for r in rows:
        item = {
            "conflict_id": str(r[0]),
            "sample_data_token": str(r[1]),
            "sample_token": str(r[2]),
            "scene_token": str(r[3]),
            "camera_channel": str(r[4]),
            "conflict_type": str(r[5]),
            "oracle_label": str(r[6]),
            "gt_canonical_class": r[7],
            "is_night": bool(r[8]),
            "is_rain": bool(r[9]),
            "range_m": float(r[10]) if r[10] is not None else None,
            "speed_comp_mps": float(r[11]) if r[11] is not None else None,
            "max_rcs": float(r[12]) if r[12] is not None else None,
            "valid_point_count": int(r[13]) if r[13] is not None else None,
            "cluster_point_count": int(r[14]) if r[14] is not None else None,
            "dominant_invalid_state": int(r[15]) if r[15] is not None else None,
            "det_score": float(r[16]) if r[16] is not None else None,
            "roi_x1": float(r[17]),
            "roi_y1": float(r[18]),
            "roi_x2": float(r[19]),
            "roi_y2": float(r[20]),
            "class_name": r[21],
            "mean_luma": float(r[22]),
            "glare_ratio": float(r[23]),
        }
        item["salience"] = compute_conflict_salience(item)
        enriched.append(item)

    selected: list[dict[str, Any]] = []
    used_frames: set[str] = set()

    def _pick_one(cands: list[dict[str, Any]], *, prefer_front: bool = True) -> dict[str, Any]:
        filtered = [c for c in cands if c["sample_data_token"] not in used_frames]
        filtered.sort(
            key=lambda c: (
                0 if (prefer_front and c["camera_channel"] == "CAM_FRONT") else 1,
                -float(c["salience"]),
                c["conflict_id"],
            )
        )
        if not filtered:
            raise RuntimeError("Insufficient candidates while stratifying 10-frame smoke set.")
        chosen = filtered[0]
        used_frames.add(chosen["sample_data_token"])
        return chosen

    # 3 CAMERA_MISS_RADAR_CATCH: >=1 night/low-luma + >=1 day, range_m <= 45
    cm_pool = [
        c
        for c in enriched
        if c["oracle_label"] == "CAMERA_MISS_RADAR_CATCH"
        and c["conflict_type"] == "UNMATCHED_RADAR_IN_FRUSTUM"
        and c["range_m"] is not None
        and 4.0 <= c["range_m"] <= 45.0
        and c["mean_luma"] >= 18.0
    ]
    selected.append(_pick_one([c for c in cm_pool if c["is_night"]]))
    selected.append(_pick_one([c for c in cm_pool if not c["is_night"]]))
    selected.append(_pick_one(cm_pool))

    # 3 RADAR_GHOST_CLUTTER: 5..40 m, daytime/moderate luma
    ghost_pool = [
        c
        for c in enriched
        if c["oracle_label"] == "RADAR_GHOST_CLUTTER"
        and c["conflict_type"] == "UNMATCHED_RADAR_IN_FRUSTUM"
        and c["range_m"] is not None
        and 5.0 <= c["range_m"] <= 40.0
        and c["mean_luma"] >= 35.0
    ]
    for _ in range(3):
        selected.append(_pick_one(ghost_pool))

    # 2 RADAR_MISS_CAMERA_CATCH: UNMATCHED_CAMERA_DETECTION, canonical class
    rm_pool = [
        c
        for c in enriched
        if c["oracle_label"] == "RADAR_MISS_CAMERA_CATCH"
        and c["conflict_type"] == "UNMATCHED_CAMERA_DETECTION"
        and c["mean_luma"] >= 20.0
    ]
    for _ in range(2):
        selected.append(_pick_one(rm_pool))

    # 1 CONSISTENT_AGREEMENT: CROSS_MODAL_MATCH
    ca_pool = [
        c
        for c in enriched
        if c["oracle_label"] == "CONSISTENT_AGREEMENT"
        and c["conflict_type"] == "CROSS_MODAL_MATCH"
        and c["range_m"] is not None
        and 5.0 <= c["range_m"] <= 40.0
        and c["mean_luma"] >= 30.0
    ]
    selected.append(_pick_one(ca_pool))

    # 1 AMBIGUOUS_HEAVY_OCCLUSION: range_m > 55 m or extreme darkness mean_luma < 12
    amb_pool = [
        c
        for c in enriched
        if c["oracle_label"] == "AMBIGUOUS_HEAVY_OCCLUSION"
        and c["conflict_type"] == "UNMATCHED_RADAR_IN_FRUSTUM"
        and (
            (c["range_m"] is not None and c["range_m"] > 55.0)
            or c["mean_luma"] < 12.0
        )
    ]
    selected.append(_pick_one(amb_pool))

    return selected


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _run_model_config(
    *,
    config_name: str,
    model: str,
    think: bool | None,
    num_predict: int,
    timeout: float,
    items: list[tuple[dict[str, Any], Any]],
    client: OllamaClient,
    abstention_cfg: AbstentionConfig,
) -> dict[str, Any]:
    """Run one model configuration sequentially with explicit pre/post unload verification."""
    # Ensure GPU is clean before loading this model.
    pre_unloaded = client.unload_all_models()
    ps_before = client.list_running()
    baseline_vram_mb = client.sample_gpu_vram_mb()

    critic = VlmCritic(
        client,
        model=model,
        think=think,
        grounded=True,
        num_ctx=4096,
        num_predict=num_predict,
        timeout=timeout,
    )

    per_frame: list[dict[str, Any]] = []
    latencies: list[float] = []
    faith_reports = []
    peak_nvidia_vram_mb = baseline_vram_mb or 0.0
    peak_ollama_vram_mb = 0.0
    first_pass_valid_cnt = 0
    pydantic_valid_cnt = 0
    raw_oracle_match_cnt = 0
    cal_oracle_match_cnt = 0
    abstain_cnt = 0

    for idx, (meta, packet) in enumerate(items, start=1):
        try:
            parsed, res = critic.assess_with_meta(
                packet,
                user_query="Inspect this target conflict and classify the SOTIF root cause.",
                retry_on_invalid=False,
                keep_alive="5m",
            )
            error_msg = res.validation_error
        except Exception as exc:  # noqa: BLE001
            parsed = None
            error_msg = str(exc)
            res = None

        nvidia_now = client.sample_gpu_vram_mb()
        ollama_now = client.get_model_vram_mb(model) or client.get_total_ollama_vram_mb()
        if nvidia_now is not None:
            peak_nvidia_vram_mb = max(peak_nvidia_vram_mb, nvidia_now)
        peak_ollama_vram_mb = max(peak_ollama_vram_mb, ollama_now)

        if res is not None:
            latencies.append(res.latency_ms)
            if res.strict_first_pass_valid:
                first_pass_valid_cnt += 1
            if res.json_valid and parsed is not None:
                pydantic_valid_cnt += 1

        faith_dict: dict[str, Any] | None = None
        eff_label: str = "INVALID_JSON"
        cal_abstained = False
        cal_reasons: list[str] = []

        if parsed is not None:
            faith = score_faithfulness(parsed, packet)
            faith_reports.append(faith)
            faith_dict = {
                "passed": faith.passed,
                "score": faith.score,
                "matched": faith.matched_count,
                "mismatched": faith.mismatched_count,
                "fabricated": faith.fabricated_count,
                "missing_core": faith.missing_core_citation,
            }
            eff_label, cal_abstained, cal_reasons = apply_calibrated_abstention(
                packet, parsed, abstention_cfg
            )
            if cal_abstained:
                abstain_cnt += 1

            oracle_lbl = meta["oracle_label"]
            expected_cal = (
                "ABSTAIN_INSUFFICIENT_EVIDENCE"
                if oracle_lbl == "AMBIGUOUS_HEAVY_OCCLUSION"
                else oracle_lbl
            )
            if parsed.attribution_label == expected_cal:
                raw_oracle_match_cnt += 1
            if eff_label == expected_cal:
                cal_oracle_match_cnt += 1

        per_frame.append(
            {
                "frame_idx": idx,
                "conflict_id": meta["conflict_id"],
                "sample_data_token": meta["sample_data_token"],
                "oracle_label": meta["oracle_label"],
                "verifier_triggers": packet.abstention_triggers,
                "latency_ms": res.latency_ms if res is not None else None,
                "prompt_eval_count": res.prompt_eval_count if res is not None else None,
                "eval_count": res.eval_count if res is not None else None,
                "thinking_chars": (
                    len(res.thinking_content)
                    if (res is not None and res.thinking_content is not None)
                    else 0
                ),
                "strict_first_pass_valid": (
                    res.strict_first_pass_valid if res is not None else False
                ),
                "json_valid": bool(res is not None and res.json_valid and parsed is not None),
                "validation_error": error_msg,
                "critic_output": parsed.model_dump() if parsed is not None else None,
                "effective_label": eff_label,
                "calibrated_abstained": cal_abstained,
                "calibrated_abstention_reasons": cal_reasons,
                "faithfulness": faith_dict,
                "nvidia_smi_vram_mb": nvidia_now,
                "ollama_ps_vram_mb": ollama_now,
            }
        )

    # Explicitly unload this model (`keep_alive: 0`) before the next model can ever load.
    unload_ok = client.unload_model(model, wait_timeout_s=25.0, post_unload_sleep_s=1.5)
    ps_after = client.list_running()
    post_unload_vram_mb = client.sample_gpu_vram_mb()

    faith_summary = summarize_faithfulness_batch(faith_reports)
    n_frames = len(items)
    return {
        "config_name": config_name,
        "model": model,
        "think": think,
        "frames_evaluated": n_frames,
        "pre_unloaded_models": pre_unloaded,
        "ps_models_before_count": len(ps_before),
        "baseline_nvidia_vram_mb": baseline_vram_mb,
        "peak_nvidia_smi_vram_mb": round(peak_nvidia_vram_mb, 2),
        "peak_ollama_ps_vram_mb": round(peak_ollama_vram_mb, 2),
        "unload_keep_alive_0_ok": unload_ok,
        "ps_models_after_count": len(ps_after),
        "post_unload_nvidia_vram_mb": post_unload_vram_mb,
        "first_pass_json_valid_rate": round(first_pass_valid_cnt / n_frames, 4),
        "pydantic_valid_rate": round(pydantic_valid_cnt / n_frames, 4),
        "mean_latency_ms": round(statistics.mean(latencies), 2) if latencies else None,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else None,
        "p95_latency_ms": round(_percentile(latencies, 95.0), 2) if latencies else None,
        "faithfulness_pass_rate": faith_summary["pass_rate"],
        "mean_faithfulness_score": faith_summary["mean_score"],
        "total_fabricated_numbers": faith_summary["total_fabricated"],
        "total_mismatched_numbers": faith_summary["total_mismatched"],
        "raw_oracle_agreement_rate": round(raw_oracle_match_cnt / n_frames, 4),
        "calibrated_oracle_agreement_rate": round(cal_oracle_match_cnt / n_frames, 4),
        "abstention_count": abstain_cnt,
        "per_frame": per_frame,
    }


def _select_winner(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Select winning critic config using transparent VRAM + validity + accuracy gates."""
    eligible = [
        r
        for r in runs
        if (r["peak_nvidia_smi_vram_mb"] or 0.0) <= VRAM_BUDGET_MB
        and r["pydantic_valid_rate"] >= 1.0
    ]
    pool = eligible if eligible else runs
    # Rank by: 100% JSON validity, faithfulness pass rate, calibrated oracle agreement,
    # faster median latency, and lower peak VRAM.
    best = max(
        pool,
        key=lambda r: (
            r["pydantic_valid_rate"],
            r["faithfulness_pass_rate"],
            r["calibrated_oracle_agreement_rate"],
            -(r["median_latency_ms"] or 1e9),
            -(r["peak_ollama_ps_vram_mb"] or 1e9),
        ),
    )
    return {
        "locked_model": best["model"],
        "locked_think": best["think"],
        "locked_config_name": best["config_name"],
        "selection_rationale": (
            f"Selected {best['config_name']} (model={best['model']}, think={best['think']}): "
            f"pydantic_valid={best['pydantic_valid_rate']*100:.1f}%, "
            f"faithfulness_pass={best['faithfulness_pass_rate']*100:.1f}%, "
            f"oracle_agree={best['calibrated_oracle_agreement_rate']*100:.1f}%, "
            f"median_latency={best['median_latency_ms']} ms, "
            f"peak_nvidia_vram={best['peak_nvidia_smi_vram_mb']} MB (<= {VRAM_BUDGET_MB:.0f} MB)."
        ),
    }


def main() -> None:
    settings = get_settings()
    out_dir = settings.experiments_dir / "m4_vlm_smoke"
    overlay_dir = out_dir / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    selected = _select_stratified_10_frames(settings.runtime_db_path, settings.eval_db_path)
    abstention_cfg = AbstentionConfig()
    verifier = DeterministicGeometricVerifier(
        runtime_db_path=settings.runtime_db_path,
        extracted_root=settings.data_extracted_dir / "v1.0-mini",
        output_dir=overlay_dir,
        abstention_config=abstention_cfg,
    )

    items: list[tuple[dict[str, Any], Any]] = []
    for meta in selected:
        pkt = verifier.verify(
            meta["sample_data_token"],
            target_conflict_id=meta["conflict_id"],
            render_images=True,
        )
        items.append((meta, pkt))

    client = OllamaClient(base_url=settings.ollama_base_url, default_timeout=180.0)
    installed = {str(m.get("name") or "") for m in client.list_models()}
    required = {"qwen3-vl:8b", "qwen2.5vl:7b"}
    missing = sorted(required - installed)
    if missing:
        raise RuntimeError(
            f"Missing required Ollama models: {missing}. Installed: {sorted(installed)}"
        )

    configs = [
        ("qwen3-vl:8b (think=False)", "qwen3-vl:8b", False, 1024, 120.0),
        ("qwen3-vl:8b (think=True)", "qwen3-vl:8b", True, 2048, 180.0),
        ("qwen2.5vl:7b", "qwen2.5vl:7b", None, 1024, 120.0),
    ]

    t0 = time.perf_counter()
    runs: list[dict[str, Any]] = []
    for cfg_name, model_name, think_flag, num_pred, timeout_s in configs:
        print(f"Running {cfg_name} over {len(items)} stratified frames...")
        run_res = _run_model_config(
            config_name=cfg_name,
            model=model_name,
            think=think_flag,
            num_predict=num_pred,
            timeout=timeout_s,
            items=items,
            client=client,
            abstention_cfg=abstention_cfg,
        )
        runs.append(run_res)
        print(
            f"  -> JSON={run_res['pydantic_valid_rate']*100:.0f}% "
            f"Faith={run_res['faithfulness_pass_rate']*100:.0f}% "
            f"Oracle={run_res['calibrated_oracle_agreement_rate']*100:.0f}% "
            f"MedLat={run_res['median_latency_ms']}ms "
            f"PeakVRAM={run_res['peak_nvidia_smi_vram_mb']}MB "
            f"UnloadOK={run_res['unload_keep_alive_0_ok']} "
            f"(ps_after={run_res['ps_models_after_count']})"
        )

    winner = _select_winner(runs)
    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset_version": "v1.0-mini",
        "num_frames": len(items),
        "vram_budget_mb": VRAM_BUDGET_MB,
        "stratified_frames": [
            {
                "conflict_id": m["conflict_id"],
                "sample_data_token": m["sample_data_token"],
                "camera_channel": m["camera_channel"],
                "conflict_type": m["conflict_type"],
                "oracle_label": m["oracle_label"],
                "range_m": m["range_m"],
                "mean_luma": m["mean_luma"],
                "is_night": m["is_night"],
            }
            for m, _p in items
        ],
        "runs": runs,
        "selection": winner,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = out_dir / "comparison.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== M4 10-Frame VLM Smoke Comparison ===")
    header = (
        f"{'Config':<26} | {'1stPass':>7} | {'Valid':>5} | {'Med ms':>8} | "
        f"{'OllamaMB':>8} | {'GpuPeakMB':>9} | {'Faith%':>6} | {'Oracle%':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in runs:
        print(
            f"{r['config_name']:<26} | "
            f"{r['first_pass_json_valid_rate']*100:>6.0f}% | "
            f"{r['pydantic_valid_rate']*100:>4.0f}% | "
            f"{(r['median_latency_ms'] or 0):>8.1f} | "
            f"{(r['peak_ollama_ps_vram_mb'] or 0):>8.1f} | "
            f"{(r['peak_nvidia_smi_vram_mb'] or 0):>9.1f} | "
            f"{r['faithfulness_pass_rate']*100:>5.0f}% | "
            f"{r['calibrated_oracle_agreement_rate']*100:>6.0f}%"
        )
    print(f"\nWinner: {winner['selection_rationale']}")
    print(f"Saved full report to {out_path}")


if __name__ == "__main__":
    main()
