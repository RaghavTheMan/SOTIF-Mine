"""ROI #2: Second local VLM smoke gate, dev-only Hybrid S5 tuning, freeze, and one-shot test."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import torch
import yaml

from sotif_mine.agent import (
    GROUNDED_CRITIC_SYSTEM_PROMPT,
    DeterministicGeometricVerifier,
    OllamaClient,
    VlmCritic,
    apply_calibrated_abstention,
)
from sotif_mine.agent.hybrid_s5 import (
    HYBRID_S5_SYSTEM_PROMPT,
    HybridS5Config,
    apply_hybrid_s5_decision,
    compute_b3_prior_label,
    format_hybrid_s5_prompt,
)
from sotif_mine.agent.ollama_client import encode_image_base64
from sotif_mine.agent.schemas import (
    AbstentionConfig,
    CriticAssessment,
    VerificationPacket,
    get_critic_schema_for_conflict_type,
)
from sotif_mine.config import PROJECT_ROOT, resolve_version_paths
from sotif_mine.eval.faithfulness import score_faithfulness
from sotif_mine.eval.metrics import (
    CANONICAL_ORACLE_LABELS,
    compute_abstention_metrics,
    compute_attribution_metrics,
    compute_faithfulness_metrics,
    paired_bootstrap_delta,
    paired_bootstrap_macro_f1_delta,
    scene_clustered_bootstrap_ci,
    scene_clustered_bootstrap_macro_f1,
)
from sotif_mine.eval.runner import (
    _load_split_tokens,
    compute_file_sha256,
    deterministic_conflict_rule,
    load_eval_config,
    sample_balanced_conflicts,
)

ROI_DIR = PROJECT_ROOT / "experiments" / "roi_upgrade"
FROZEN_V1_PATH = PROJECT_ROOT / "configs" / "frozen_test.yaml"
FROZEN_V2_PATH = PROJECT_ROOT / "configs" / "frozen_test_v2.yaml"
FROZEN_V2_SHA_LOG = PROJECT_ROOT / "logs" / "frozen_test_v2_sha256.txt"
DEFAULT_CANDIDATES = ("gemma3:12b", "minicpm-v:8b", "gemma3:4b")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_jsonl_map(path: Path, expected_sha: str | None = None) -> dict[str, dict[str, Any]]:
    recs = _load_jsonl(path)
    out: dict[str, dict[str, Any]] = {}
    for r in recs:
        if expected_sha is not None and r.get("config_sha256") != expected_sha:
            raise ValueError(
                f"Resume SHA mismatch in {path}: {r.get('config_sha256')} != {expected_sha}"
            )
        out[str(r["conflict_id"])] = r
    return out


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def _ensure_model_pulled(client: OllamaClient, model: str) -> bool:
    installed = {str(m.get("name") or m.get("model") or "") for m in client.list_models()}
    if model in installed:
        return True
    log_path = PROJECT_ROOT / "logs" / f"ollama_pull_{model.replace(':', '_')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[pull] Pulling {model} -> {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            ["ollama", "pull", model],
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if proc.returncode != 0:
        print(f"[pull] FAILED {model} (rc={proc.returncode})", flush=True)
        return False
    print(f"[pull] OK {model}", flush=True)
    return True


def _sample_vram_peak(client: OllamaClient, current: float) -> float:
    val = client.sample_gpu_vram_mb()
    return max(current, float(val)) if val is not None else current


def _assess_s5_critic(
    client: OllamaClient,
    *,
    model: str,
    packet: VerificationPacket,
    b3_prior: str,
    user_query: str,
    num_ctx: int = 4096,
    num_predict: int = 1024,
    keep_alive: str | int = "5m",
    timeout: float = 150.0,
) -> tuple[CriticAssessment, float, bool]:
    """Run grounded VLM critic with Hybrid S5 kinematic prior prompt and specialized schema."""
    from sotif_mine.agent.critic import fallback_abstained_assessment

    images = [
        encode_image_base64(Path(packet.overlay_image_path)),
        encode_image_base64(Path(packet.roi_crop_image_path)),
    ]
    user_prompt = format_hybrid_s5_prompt(packet, b3_prior, user_query=user_query)  # type: ignore[arg-type]
    schema = get_critic_schema_for_conflict_type(
        packet.target_conflict.conflict_type,
        specialize=True,
    )
    messages = [
        {"role": "system", "content": HYBRID_S5_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    res = client.chat_structured(
        model,
        messages,
        schema,
        images_b64=images,
        think=None,
        temperature=0.0,
        seed=42,
        num_ctx=num_ctx,
        num_predict=num_predict,
        keep_alive=keep_alive,
        timeout=timeout,
    )
    if res.parsed is None:
        retry_messages = list(messages) + [
            {"role": "assistant", "content": res.raw_content},
            {
                "role": "user",
                "content": (
                    f"JSON validation failed: {res.validation_error}. "
                    "Return ONLY valid JSON conforming strictly to the schema."
                ),
            },
        ]
        res2 = client.chat_structured(
            model,
            retry_messages,
            schema,
            images_b64=images,
            think=None,
            temperature=0.0,
            seed=42,
            num_ctx=num_ctx,
            num_predict=num_predict,
            keep_alive=keep_alive,
            timeout=timeout,
        )
        if res2.parsed is not None:
            return (
                CriticAssessment.model_validate(res2.parsed.model_dump()),
                res2.latency_ms,
                True,
            )
        return (
            fallback_abstained_assessment(packet, res2.validation_error or "invalid_json"),
            res2.latency_ms,
            False,
        )
    return CriticAssessment.model_validate(res.parsed.model_dump()), res.latency_ms, True


def _run_smoke_for_model(
    client: OllamaClient,
    verifier: DeterministicGeometricVerifier,
    cfg_abs: AbstentionConfig,
    f_tols: Any,
    model: str,
    smoke_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
    if not _ensure_model_pulled(client, model):
        return {"model": model, "passed": False, "error": "pull_failed"}

    critic = VlmCritic(
        client,
        model=model,
        think=None,
        grounded=True,
        use_specialized_schemas=True,
        system_prompt_override=GROUNDED_CRITIC_SYSTEM_PROMPT,
        num_ctx=4096,
        num_predict=1024,
        timeout=150.0,
    )
    peak_vram = _sample_vram_peak(client, 0.0)
    valid_cnt = 0
    latencies: list[float] = []
    recs: list[dict[str, Any]] = []
    errors: list[str] = []

    try:
        for idx, ds in enumerate(smoke_samples, start=1):
            pkt = verifier.verify(
                ds["sample_data_token"],
                target_conflict_id=ds["conflict_id"],
                render_images=True,
            )
            try:
                parsed, res = critic.assess_with_meta(
                    pkt,
                    user_query="Classify this sensor conflict accurately.",
                    retry_on_invalid=True,
                    keep_alive="5m",
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{ds['conflict_id']}: {type(exc).__name__}: {exc}")
                print(f"[smoke:{model}] {idx}/{len(smoke_samples)} ERROR {exc}", flush=True)
                break
            peak_vram = _sample_vram_peak(client, peak_vram)
            latencies.append(res.latency_ms)
            if parsed is not None:
                valid_cnt += 1
                eff_lbl, cal_abs, cal_reasons = apply_calibrated_abstention(pkt, parsed, cfg_abs)
                faith = score_faithfulness(
                    parsed,
                    pkt,
                    range_tol_m=f_tols.range_tol_m,
                    velocity_tol_mps=f_tols.velocity_tol_mps,
                    rcs_tol_dbsm=f_tols.rcs_tol_dbsm,
                    pixel_tol_px=f_tols.pixel_tol_px,
                )
                recs.append(
                    {
                        "conflict_id": ds["conflict_id"],
                        "scene_token": ds["scene_token"],
                        "conflict_type": pkt.target_conflict.conflict_type,
                        "oracle_label": ds["oracle_label"],
                        "raw_label": parsed.attribution_label,
                        "effective_label": eff_lbl,
                        "calibrated_abstained": cal_abs,
                        "calibrated_abstention_reasons": cal_reasons,
                        "confidence": parsed.confidence,
                        "faithfulness": faith.model_dump(),
                        "latency_ms": res.latency_ms,
                    }
                )
            print(
                f"[smoke:{model}] {idx}/{len(smoke_samples)} "
                f"valid={parsed is not None} ms={res.latency_ms:.0f} vram={peak_vram:.0f}MiB",
                flush=True,
            )
    finally:
        client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
        unloaded_ok = len(client.list_running()) == 0

    n_done = len(latencies)
    json_valid_rate = (valid_cnt / float(len(smoke_samples))) if smoke_samples else 0.0
    lat_sorted = sorted(latencies)
    median_ms = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 999999.0
    attr = compute_attribution_metrics(recs, n_bootstrap=500, seed=42) if recs else {}
    adm_rate = float(attr.get("physically_admissible_rate", {}).get("mean", 0.0))
    faith_m = compute_faithfulness_metrics(recs, n_bootstrap=500, seed=42) if recs else {}

    passed = (
        not errors
        and n_done == len(smoke_samples)
        and json_valid_rate >= 0.90
        and adm_rate == 1.0
        and peak_vram <= 11776.0
        and median_ms <= 45000.0
        and unloaded_ok
    )
    return {
        "model": model,
        "passed": passed,
        "n_samples": len(smoke_samples),
        "valid_json_count": valid_cnt,
        "json_valid_rate": round(json_valid_rate, 4),
        "physically_admissible_rate": adm_rate,
        "median_latency_ms": round(median_ms, 2),
        "peak_nvidia_vram_mb": peak_vram,
        "ollama_unloaded_ok": unloaded_ok,
        "macro_f1": float(attr.get("full_coverage_macro_f1", {}).get("mean", 0.0)),
        "faithfulness_pass_rate": float(faith_m.get("pass_rate", {}).get("mean", 0.0)),
        "errors": errors,
    }


def _stage_smoke(candidates: tuple[str, ...]) -> int:
    ROI_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_eval_config(FROZEN_V1_PATH)
    paths = resolve_version_paths(cfg.dataset_version)
    dev_scenes = set(_load_split_tokens(paths.eval_dir / "splits.json", "dev"))

    smoke_samples = sample_balanced_conflicts(
        paths.eval_db_path,
        paths.runtime_db_path,
        version=cfg.dataset_version,
        split="dev",
        per_class=2,
        ambiguous_count=2,
        seed=101,
        max_reliable_range_m=cfg.abstention.max_reliable_radar_range_m,
    )
    for ds in smoke_samples:
        if ds["scene_token"] not in dev_scenes:
            raise RuntimeError(f"Smoke split leakage: {ds['scene_token']}")

    verifier = DeterministicGeometricVerifier(
        runtime_db_path=paths.runtime_db_path,
        extracted_root=paths.extracted_root,
        output_dir=paths.verifier_cache_dir / "roi2_smoke",
        abstention_config=cfg.abstention,
    )
    client = OllamaClient()
    results: list[dict[str, Any]] = []
    selected: str | None = None

    for model in candidates:
        res = _run_smoke_for_model(
            client, verifier, cfg.abstention, cfg.faithfulness_tolerances, model, smoke_samples
        )
        results.append(res)
        print(
            f"[smoke summary] {model}: passed={res['passed']} "
            f"json={res.get('json_valid_rate')} adm={res.get('physically_admissible_rate')} "
            f"med={res.get('median_latency_ms')}ms vram={res.get('peak_nvidia_vram_mb')}MiB",
            flush=True,
        )
        if res["passed"]:
            selected = model
            break

    payload = {
        "stage": "vlm2_dev_smoke",
        "split": "dev",
        "candidates_tested": [r["model"] for r in results],
        "selected_vlm2": selected,
        "results": results,
    }
    out_path = ROI_DIR / "vlm2_dev_smoke.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}; selected_vlm2={selected}", flush=True)
    return 0 if selected is not None else 2


def _eval_balanced_model(
    client: OllamaClient,
    verifier: DeterministicGeometricVerifier,
    cfg: Any,
    samples: list[dict[str, Any]],
    *,
    model: str,
    mode: str,
    out_jsonl: Path,
    tag: str,
) -> tuple[list[dict[str, Any]], float]:
    """Run S4 or S5 (raw VLM pass) on `samples` with JSONL checkpoint resume."""
    existing = _load_jsonl_map(out_jsonl)
    recs: list[dict[str, Any]] = []
    peak_vram = _sample_vram_peak(client, 0.0)
    s5_base = HybridS5Config(
        mode="prompt_prior",
        moving_speed_threshold_mps=cfg.b3_deterministic_rule.moving_speed_threshold_mps,
        high_rcs_threshold_dbsm=cfg.b3_deterministic_rule.high_rcs_threshold_dbsm,
        require_valid_point_for_camera_miss=(
            cfg.b3_deterministic_rule.require_valid_point_for_camera_miss
        ),
    )
    critic_s4 = (
        VlmCritic(
            client,
            model=model,
            think=None,
            grounded=True,
            use_specialized_schemas=True,
            system_prompt_override=GROUNDED_CRITIC_SYSTEM_PROMPT,
            num_ctx=cfg.vlm.num_ctx,
            num_predict=cfg.vlm.num_predict,
            timeout=150.0,
        )
        if mode == "s4"
        else None
    )

    for idx, ds in enumerate(samples, start=1):
        cid = str(ds["conflict_id"])
        if cid in existing:
            recs.append(existing[cid])
            continue
        pkt = verifier.verify(
            ds["sample_data_token"],
            target_conflict_id=cid,
            render_images=True,
        )
        b3_prior = compute_b3_prior_label(pkt, s5_base)
        if mode == "s4":
            assert critic_s4 is not None
            assessment, c_ms = critic_s4.assess(
                pkt,
                user_query="Classify this sensor conflict accurately.",
                keep_alive="5m",
            )
            json_ok = True
        else:
            assessment, c_ms, json_ok = _assess_s5_critic(
                client,
                model=model,
                packet=pkt,
                b3_prior=b3_prior,
                user_query="Classify this sensor conflict accurately.",
                num_ctx=cfg.vlm.num_ctx,
                num_predict=cfg.vlm.num_predict,
                keep_alive="5m",
            )
        peak_vram = _sample_vram_peak(client, peak_vram)
        eff_lbl, cal_abs, cal_reasons = apply_calibrated_abstention(pkt, assessment, cfg.abstention)
        faith = score_faithfulness(
            assessment,
            pkt,
            range_tol_m=cfg.faithfulness_tolerances.range_tol_m,
            velocity_tol_mps=cfg.faithfulness_tolerances.velocity_tol_mps,
            rcs_tol_dbsm=cfg.faithfulness_tolerances.rcs_tol_dbsm,
            pixel_tol_px=cfg.faithfulness_tolerances.pixel_tol_px,
        )
        rec = {
            "system": tag,
            "model": model,
            "conflict_id": cid,
            "sample_data_token": ds["sample_data_token"],
            "scene_token": ds["scene_token"],
            "conflict_type": pkt.target_conflict.conflict_type,
            "oracle_label": ds["oracle_label"],
            "oracle_reason": ds["oracle_reason"],
            "b3_prior_label": b3_prior,
            "det_triggers": list(pkt.abstention_triggers),
            "raw_label": assessment.attribution_label,
            "raw_abstained": bool(assessment.abstained),
            "raw_abstention_reason": assessment.abstention_reason,
            "effective_label": eff_lbl,
            "calibrated_abstained": cal_abs,
            "calibrated_abstention_reasons": cal_reasons,
            "confidence": float(assessment.confidence),
            "json_valid": json_ok,
            "cited_telemetry": assessment.cited_telemetry.model_dump(),
            "visual_evidence": assessment.visual_evidence,
            "root_cause_summary": assessment.root_cause_summary,
            "faithfulness": faith.model_dump(),
            "critic_ms": c_ms,
        }
        recs.append(rec)
        _append_jsonl(out_jsonl, rec)
        if idx % 15 == 0 or idx == len(samples):
            print(f"[{tag}] {idx}/{len(samples)} done (vram={peak_vram:.0f}MiB)", flush=True)
    return recs, peak_vram


def _apply_fusion_posthoc(
    raw_recs: list[dict[str, Any]],
    *,
    mode: str,
    override_conf_threshold: float,
    tag: str,
) -> list[dict[str, Any]]:
    """Deterministic post-hoc application of `apply_hybrid_s5_decision` on cached raw outputs."""
    out: list[dict[str, Any]] = []
    for r in raw_recs:
        triggers = list(r.get("det_triggers") or [])
        if triggers:
            eff_lbl = "ABSTAIN_INSUFFICIENT_EVIDENCE"
            cal_abs = True
            cal_reasons = triggers
        elif (
            mode == "confidence_fusion"
            and r.get("conflict_type") == "UNMATCHED_RADAR_IN_FRUSTUM"
            and r.get("b3_prior_label") == "CAMERA_MISS_RADAR_CATCH"
            and not bool(r.get("raw_abstained"))
            and r.get("raw_label") == "RADAR_GHOST_CLUTTER"
            and float(r.get("confidence", 0.0)) < override_conf_threshold
        ):
            eff_lbl = "CAMERA_MISS_RADAR_CATCH"
            cal_abs = False
            cal_reasons = []
        else:
            eff_lbl = r["effective_label"]
            cal_abs = bool(r["calibrated_abstained"])
            cal_reasons = list(r.get("calibrated_abstention_reasons") or [])
        out.append(
            {
                **r,
                "system": tag,
                "effective_label": eff_lbl,
                "calibrated_abstained": cal_abs,
                "calibrated_abstention_reasons": cal_reasons,
            }
        )
    return out


def _compute_struct_mismatch_and_fab(recs: list[dict[str, Any]]) -> tuple[int, int]:
    sm = 0
    sf = 0
    for r in recs:
        f = r.get("faithfulness") or {}
        for sc in f.get("structured_checks") or []:
            if sc.get("status") == "mismatched":
                sm += 1
            elif sc.get("status") == "fabricated":
                sf += 1
    return sm, sf


def _stage_tune_dev() -> int:
    smoke_path = ROI_DIR / "vlm2_dev_smoke.json"
    if not smoke_path.is_file():
        raise FileNotFoundError("Run --stage smoke first.")
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    vlm2 = smoke["selected_vlm2"]
    if not vlm2:
        raise RuntimeError("No passing vlm2 found in vlm2_dev_smoke.json")

    cfg = load_eval_config(FROZEN_V1_PATH)
    paths = resolve_version_paths(cfg.dataset_version)
    dev_scenes = set(_load_split_tokens(paths.eval_dir / "splits.json", "dev"))
    test_scenes = set(_load_split_tokens(paths.eval_dir / "splits.json", "test"))

    dev_samples = sample_balanced_conflicts(
        paths.eval_db_path,
        paths.runtime_db_path,
        version=cfg.dataset_version,
        split="dev",
        per_class=15,
        ambiguous_count=15,
        seed=42,
        max_reliable_range_m=cfg.abstention.max_reliable_radar_range_m,
    )
    for ds in dev_samples:
        st = ds["scene_token"]
        if st not in dev_scenes or st in test_scenes:
            raise RuntimeError(f"DEV tuning split leakage: {st}")

    tune_dir = ROI_DIR / "dev_s5_cache"
    tune_dir.mkdir(parents=True, exist_ok=True)
    (tune_dir / "dev_balanced_manifest.json").write_text(
        json.dumps(dev_samples, indent=2), encoding="utf-8"
    )

    verifier = DeterministicGeometricVerifier(
        runtime_db_path=paths.runtime_db_path,
        extracted_root=paths.extracted_root,
        output_dir=paths.verifier_cache_dir / "roi2_dev_tune",
        abstention_config=cfg.abstention,
    )

    # B3 & B3+Gates on dev balanced set
    b3_dev: list[dict[str, Any]] = []
    b3g_dev: list[dict[str, Any]] = []
    for ds in dev_samples:
        pkt = verifier.verify(
            ds["sample_data_token"], target_conflict_id=ds["conflict_id"], render_images=False
        )
        tc = pkt.target_conflict
        lbl = deterministic_conflict_rule(
            tc.conflict_type,
            valid_point_count=tc.valid_point_count,
            dominant_invalid_state=tc.dominant_invalid_state,
            speed_comp_mps=tc.speed_comp_mps,
            max_rcs_dbsm=tc.max_rcs_dbsm,
            cfg=cfg.b3_deterministic_rule,
        )
        base = {
            "conflict_id": ds["conflict_id"],
            "scene_token": ds["scene_token"],
            "conflict_type": tc.conflict_type,
            "oracle_label": ds["oracle_label"],
            "raw_label": lbl,
        }
        b3_dev.append(
            {
                **base,
                "system": "B3",
                "effective_label": lbl,
                "calibrated_abstained": False,
                "calibrated_abstention_reasons": [],
            }
        )
        trigs = list(pkt.abstention_triggers)
        b3g_dev.append(
            {
                **base,
                "system": "B3+Gates",
                "effective_label": "ABSTAIN_INSUFFICIENT_EVIDENCE" if trigs else lbl,
                "calibrated_abstained": bool(trigs),
                "calibrated_abstention_reasons": trigs,
            }
        )

    client = OllamaClient()
    peak_vram_all = 0.0
    try:
        # Qwen2.5-VL 7B: S4 & S5
        qwen_model = cfg.vlm.model
        client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
        s4_q_recs, pv = _eval_balanced_model(
            client,
            verifier,
            cfg,
            dev_samples,
            model=qwen_model,
            mode="s4",
            out_jsonl=tune_dir / "dev_S4_qwen.jsonl",
            tag="S4_qwen",
        )
        peak_vram_all = max(peak_vram_all, pv)
        s5_q_recs, pv = _eval_balanced_model(
            client,
            verifier,
            cfg,
            dev_samples,
            model=qwen_model,
            mode="s5",
            out_jsonl=tune_dir / "dev_S5_qwen.jsonl",
            tag="S5_qwen",
        )
        peak_vram_all = max(peak_vram_all, pv)

        # Unload strictly between models!
        client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)

        # VLM2: S4 & S5
        s4_v2_recs, pv = _eval_balanced_model(
            client,
            verifier,
            cfg,
            dev_samples,
            model=vlm2,
            mode="s4",
            out_jsonl=tune_dir / "dev_S4_vlm2.jsonl",
            tag=f"S4_{vlm2}",
        )
        peak_vram_all = max(peak_vram_all, pv)
        s5_v2_recs, pv = _eval_balanced_model(
            client,
            verifier,
            cfg,
            dev_samples,
            model=vlm2,
            mode="s5",
            out_jsonl=tune_dir / "dev_S5_vlm2.jsonl",
            tag=f"S5_{vlm2}",
        )
        peak_vram_all = max(peak_vram_all, pv)
    finally:
        client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
        unloaded_ok = len(client.list_running()) == 0

    def _score(recs: list[dict[str, Any]]) -> dict[str, Any]:
        attr = compute_attribution_metrics(recs, n_bootstrap=1000, seed=42)
        faith = compute_faithfulness_metrics(recs, n_bootstrap=1000, seed=42)
        sm, sf = _compute_struct_mismatch_and_fab(recs)
        lats = sorted(float(r["critic_ms"]) for r in recs if r.get("critic_ms"))
        med_ms = lats[len(lats) // 2] if lats else 0.0
        return {
            "full_macro_f1": attr["full_coverage_macro_f1"]["mean"],
            "sel_macro_f1": attr["selective_macro_f1"]["mean"],
            "coverage": attr["coverage"],
            "admissible_rate": attr["physically_admissible_rate"]["mean"],
            "ambig_abstain_rate": attr["ambiguous_abstention_rate"]["mean"],
            "cm_f1": attr["per_class"]["CAMERA_MISS_RADAR_CATCH"]["f1"],
            "ghost_f1": attr["per_class"]["RADAR_GHOST_CLUTTER"]["f1"],
            "faithfulness_pass_rate": faith["pass_rate"]["mean"],
            "struct_mismatches": sm,
            "struct_fabricated": sf,
            "median_critic_ms": round(med_ms, 2),
        }

    thresholds = (0.75, 0.80, 0.85, 0.90, 0.95)
    sweep_table: list[dict[str, Any]] = []
    for label, raw_recs, model_name in (
        ("S5_qwen", s5_q_recs, qwen_model),
        ("S5_vlm2", s5_v2_recs, vlm2),
    ):
        for mode_cand, thr_list in (
            ("prompt_prior", (0.0,)),
            ("confidence_fusion", thresholds),
        ):
            for thr in thr_list:
                scored_recs = _apply_fusion_posthoc(
                    raw_recs, mode=mode_cand, override_conf_threshold=thr, tag=label
                )
                sc = _score(scored_recs)
                eligible = (
                    sc["ambig_abstain_rate"] >= 0.70
                    and sc["admissible_rate"] == 1.0
                    and sc["struct_mismatches"] == 0
                    and sc["struct_fabricated"] == 0
                )
                sweep_table.append(
                    {
                        "family": label,
                        "model": model_name,
                        "mode": mode_cand,
                        "override_conf_threshold": thr,
                        "eligible": eligible,
                        **sc,
                    }
                )

    eligible_rows = [r for r in sweep_table if r["eligible"]]
    if not eligible_rows:
        # Relax to admissible==1.0 and ambig_abstain>=0.70 if needed, still logged honestly.
        eligible_rows = [
            r
            for r in sweep_table
            if r["admissible_rate"] == 1.0 and r["ambig_abstain_rate"] >= 0.70
        ]
    if not eligible_rows:
        eligible_rows = list(sweep_table)
    # Pick best S5 hyperparameter config strictly on dev.
    winner = max(
        eligible_rows,
        key=lambda r: (r["full_macro_f1"], r["sel_macro_f1"], r["ambig_abstain_rate"]),
    )
        # Also record per-model best threshold so S5_qwen vs S5_vlm2 share identical locked
        # hyperparams chosen strictly on dev (winner's mode + override_conf_threshold).

    payload = {
        "stage": "dev_s5_tuning",
        "split": "dev",
        "dev_balanced_count": len(dev_samples),
        "vlm1": qwen_model,
        "vlm2": vlm2,
        "peak_nvidia_vram_mb": peak_vram_all,
        "ollama_unloaded_ok": unloaded_ok,
        "references": {
            "B3": _score(b3_dev),
            "B3+Gates": _score(b3g_dev),
            "S4_qwen": _score(s4_q_recs),
            "S4_vlm2": _score(s4_v2_recs),
        },
        "s5_sweep": sweep_table,
        "selected_winner": winner,
    }
    (ROI_DIR / "dev_s5_tuning.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    # Freeze configs/frozen_test_v2.yaml BEFORE touching Held-Out test!
    v1_raw = yaml.safe_load(FROZEN_V1_PATH.read_text(encoding="utf-8"))
    v2_raw = dict(v1_raw)
    v2_raw["vlm2"] = {
        "model": vlm2,
        "think": None,
        "temperature": 0.0,
        "seed": 42,
        "num_ctx": int(cfg.vlm.num_ctx),
        "num_predict": int(cfg.vlm.num_predict),
        "keep_alive": "5m",
        "use_specialized_schemas": True,
        "critic_prompt_variant": "m4",
    }
    v2_raw["s5_hybrid"] = {
        "mode": winner["mode"],
        "override_conf_threshold": float(winner["override_conf_threshold"]),
        "camera_miss_min_conf": float(cfg.abstention.min_critic_confidence),
        "winning_dev_model": winner["model"],
        "winning_dev_family": winner["family"],
        "selected_on_split": "dev",
        "dev_full_macro_f1": float(winner["full_macro_f1"]),
        "dev_ambig_abstain_rate": float(winner["ambig_abstain_rate"]),
    }
    header = (
        "# Frozen ROI #2 Evaluation Configuration for Held-Out `test` (v2)\n"
        "# Derived from configs/frozen_test.yaml + dev-only S5 selection (68 dev scenes).\n"
        "# DO NOT MODIFY after SHA-256 hash is logged before running Held-Out `test`.\n\n"
    )
    FROZEN_V2_PATH.write_text(header + yaml.safe_dump(v2_raw, sort_keys=False), encoding="utf-8")
    v2_sha = compute_file_sha256(FROZEN_V2_PATH)
    FROZEN_V2_SHA_LOG.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_V2_SHA_LOG.write_text(f"{v2_sha}  configs/frozen_test_v2.yaml\n", encoding="utf-8")

    print(f"Wrote {ROI_DIR / 'dev_s5_tuning.json'}", flush=True)
    print(f"Froze {FROZEN_V2_PATH} (SHA-256: {v2_sha})", flush=True)
    print(f"Winner on dev: {winner}", flush=True)
    return 0


def _stage_eval_test() -> int:
    if not FROZEN_V2_PATH.is_file() or not FROZEN_V2_SHA_LOG.is_file():
        raise FileNotFoundError("Run --stage tune_dev first to freeze configs/frozen_test_v2.yaml.")
    actual_sha = compute_file_sha256(FROZEN_V2_PATH)
    logged_sha = FROZEN_V2_SHA_LOG.read_text(encoding="utf-8").strip().split()[0]
    if actual_sha != logged_sha:
        raise RuntimeError(f"Frozen v2 SHA mismatch: {actual_sha} != {logged_sha}")

    v2_raw = yaml.safe_load(FROZEN_V2_PATH.read_text(encoding="utf-8"))
    cfg = load_eval_config(FROZEN_V1_PATH)
    vlm1 = str(v2_raw["vlm"]["model"])
    vlm2 = str(v2_raw["vlm2"]["model"])
    s5_mode = str(v2_raw["s5_hybrid"]["mode"])
    s5_thr = float(v2_raw["s5_hybrid"]["override_conf_threshold"])
    winning_model = str(v2_raw["s5_hybrid"]["winning_dev_model"])
    winning_family = str(v2_raw["s5_hybrid"]["winning_dev_family"])

    paths = resolve_version_paths(cfg.dataset_version)
    test_scenes = set(_load_split_tokens(paths.eval_dir / "splits.json", "test"))
    dev_scenes = set(_load_split_tokens(paths.eval_dir / "splits.json", "dev"))

    m6_dir = PROJECT_ROOT / "experiments" / "m6_heldout_test"
    manifest = json.loads((m6_dir / "balanced_diag_manifest.json").read_text(encoding="utf-8"))
    for ds in manifest:
        st = ds["scene_token"]
        if st not in test_scenes or st in dev_scenes:
            raise RuntimeError(f"TEST split leakage in manifest: {st}")

    out_dir = ROI_DIR / "heldout_test_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "frozen_config_v2.yaml").write_text(
        FROZEN_V2_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )

    verifier = DeterministicGeometricVerifier(
        runtime_db_path=paths.runtime_db_path,
        extracted_root=paths.extracted_root,
        output_dir=paths.verifier_cache_dir / "roi2_heldout_test_v2",
        abstention_config=cfg.abstention,
    )

    client = OllamaClient()
    peak_vram_all = 0.0
    s5_q_win_preds: list[dict[str, Any]] = []
    q_s4_in = _load_jsonl(m6_dir / "predictions_S4.jsonl")
    q_s4_by_id = {str(r["query_id"]): r for r in q_s4_in}
    s5_base = HybridS5Config(
        mode=s5_mode,  # type: ignore[arg-type]
        override_conf_threshold=s5_thr,
        moving_speed_threshold_mps=cfg.b3_deterministic_rule.moving_speed_threshold_mps,
        high_rcs_threshold_dbsm=cfg.b3_deterministic_rule.high_rcs_threshold_dbsm,
        require_valid_point_for_camera_miss=(
            cfg.b3_deterministic_rule.require_valid_point_for_camera_miss
        ),
    )

    try:
        # 1) Balanced diagnostic: S5_qwen
        client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
        s5_q_raw, pv = _eval_balanced_model(
            client,
            verifier,
            cfg,
            manifest,
            model=vlm1,
            mode="s5",
            out_jsonl=out_dir / "balanced_diag_S5_qwen_raw.jsonl",
            tag="S5_qwen",
        )
        peak_vram_all = max(peak_vram_all, pv)

        # If winning model is vlm1 (qwen2.5vl:7b), run 80-query check before switching model.
        q_model_for_80 = winning_model
        q_tag_for_80 = winning_family
        if q_model_for_80 == vlm1:
            s5_q_win_preds, pv_q = _run_80_query_check(
                client,
                verifier,
                cfg,
                s5_base,
                q_s4_in,
                model=vlm1,
                tag=q_tag_for_80,
                out_jsonl=out_dir / "predictions_S5_winner.jsonl",
                expected_sha=actual_sha,
            )
            peak_vram_all = max(peak_vram_all, pv_q)

        # Strictly unload between models!
        client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)

        # 2) Balanced diagnostic: S4_vlm2 and S5_vlm2
        s4_v2_recs, pv = _eval_balanced_model(
            client,
            verifier,
            cfg,
            manifest,
            model=vlm2,
            mode="s4",
            out_jsonl=out_dir / "balanced_diag_S4_vlm2.jsonl",
            tag="S4_vlm2",
        )
        peak_vram_all = max(peak_vram_all, pv)

        s5_v2_raw, pv = _eval_balanced_model(
            client,
            verifier,
            cfg,
            manifest,
            model=vlm2,
            mode="s5",
            out_jsonl=out_dir / "balanced_diag_S5_vlm2_raw.jsonl",
            tag="S5_vlm2",
        )
        peak_vram_all = max(peak_vram_all, pv)

        # Use winning model for 80-query check if median latency <= 15s/conflict, else S5_qwen.
        if q_model_for_80 != vlm1:
            v2_lats = sorted(float(r["critic_ms"]) for r in s5_v2_raw if r.get("critic_ms"))
            v2_med_ms = v2_lats[len(v2_lats) // 2] if v2_lats else 999999.0
            if v2_med_ms <= 15000.0:
                s5_q_win_preds, pv_q = _run_80_query_check(
                    client,
                    verifier,
                    cfg,
                    s5_base,
                    q_s4_in,
                    model=vlm2,
                    tag="S5_vlm2",
                    out_jsonl=out_dir / "predictions_S5_winner.jsonl",
                    expected_sha=actual_sha,
                )
                peak_vram_all = max(peak_vram_all, pv_q)
            else:
                print(
                    f"[eval_test] S5_vlm2 median latency {v2_med_ms:.0f}ms > 15s; "
                    f"running 80-query check with S5_qwen ({vlm1}).",
                    flush=True,
                )
                q_model_for_80 = vlm1
                q_tag_for_80 = "S5_qwen"
                client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
                s5_q_win_preds, pv_q = _run_80_query_check(
                    client,
                    verifier,
                    cfg,
                    s5_base,
                    q_s4_in,
                    model=vlm1,
                    tag="S5_qwen",
                    out_jsonl=out_dir / "predictions_S5_winner.jsonl",
                    expected_sha=actual_sha,
                )
                peak_vram_all = max(peak_vram_all, pv_q)
    finally:
        client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
        unloaded_ok = len(client.list_running()) == 0
        post_vram = client.sample_gpu_vram_mb()

    # Apply locked S5 rule deterministically.
    s5_q_final = _apply_fusion_posthoc(
        s5_q_raw, mode=s5_mode, override_conf_threshold=s5_thr, tag="S5_qwen"
    )
    s5_v2_final = _apply_fusion_posthoc(
        s5_v2_raw, mode=s5_mode, override_conf_threshold=s5_thr, tag="S5_vlm2"
    )
    (out_dir / "balanced_diag_S5_qwen.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in s5_q_final), encoding="utf-8"
    )
    (out_dir / "balanced_diag_S5_vlm2.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in s5_v2_final), encoding="utf-8"
    )

    # Load comparison baselines from M6 & ROI #1.
    b3_diag = _load_jsonl(m6_dir / "balanced_diag_B3.jsonl")
    b3g_diag = _load_jsonl(ROI_DIR / "balanced_diag_B3_gates.jsonl")
    s4_q_diag = _load_jsonl(m6_dir / "balanced_diag_S4.jsonl")

    n_boot = cfg.eval.n_bootstrap
    b_seed = cfg.eval.bootstrap_seed

    def _summarize_diag(recs: list[dict[str, Any]], offset: int) -> dict[str, Any]:
        attr = compute_attribution_metrics(recs, n_bootstrap=n_boot, seed=b_seed + offset)
        faith = compute_faithfulness_metrics(recs, n_bootstrap=n_boot, seed=b_seed + offset + 100)
        sm, sf = _compute_struct_mismatch_and_fab(recs)
        canon = [r for r in recs if r.get("oracle_label") in set(CANONICAL_ORACLE_LABELS)]
        ambig = [r for r in recs if r.get("oracle_label") == "AMBIGUOUS_HEAVY_OCCLUSION"]
        return {
            "attribution": attr,
            "faithfulness": {
                **faith,
                "structured_mismatches": sm,
                "structured_fabricated": sf,
            },
            "scene_clustered": {
                "full_macro_f1": scene_clustered_bootstrap_macro_f1(
                    canon, CANONICAL_ORACLE_LABELS, n_bootstrap=n_boot, seed=b_seed + offset + 200
                ),
                "ambig_abstention": scene_clustered_bootstrap_ci(
                    ambig,
                    lambda r: (
                        1.0
                        if (
                            r.get("calibrated_abstained")
                            or r.get("effective_label") == "ABSTAIN_INSUFFICIENT_EVIDENCE"
                        )
                        else 0.0
                    ),
                    n_bootstrap=n_boot,
                    seed=b_seed + offset + 250,
                ),
            },
        }

    balanced_summary = {
        "B3": _summarize_diag(b3_diag, 1000),
        "B3+Gates": _summarize_diag(b3g_diag, 2000),
        "S4_qwen": _summarize_diag(s4_q_diag, 3000),
        "S4_vlm2": _summarize_diag(s4_v2_recs, 4000),
        "S5_qwen": _summarize_diag(s5_q_final, 5000),
        "S5_vlm2": _summarize_diag(s5_v2_final, 6000),
    }

    # Exact paired bootstrap Macro-F1 deltas on 60 canonical balanced conflicts.
    def _pair_f1(
        a_recs: list[dict[str, Any]], b_recs: list[dict[str, Any]], sd: int
    ) -> dict[str, Any]:
        cset = set(CANONICAL_ORACLE_LABELS)
        am = {r["conflict_id"]: r for r in a_recs if r["oracle_label"] in cset}
        bm = {r["conflict_id"]: r for r in b_recs if r["oracle_label"] in cset}
        ids = sorted(k for k in am if k in bm)
        yt = [str(am[k]["oracle_label"]) for k in ids]
        ya = [str(am[k]["effective_label"]) for k in ids]
        yb = [str(bm[k]["effective_label"]) for k in ids]
        return paired_bootstrap_macro_f1_delta(
            yt, ya, yb, CANONICAL_ORACLE_LABELS, n_bootstrap=n_boot, seed=sd
        )

    def _pair_faith(
        a_recs: list[dict[str, Any]], b_recs: list[dict[str, Any]], sd: int
    ) -> dict[str, Any]:
        am = {r["conflict_id"]: r for r in a_recs}
        bm = {r["conflict_id"]: r for r in b_recs}
        ids = sorted(k for k in am if k in bm)
        return paired_bootstrap_delta(
            [1.0 if am[k]["faithfulness"]["passed"] else 0.0 for k in ids],
            [1.0 if bm[k]["faithfulness"]["passed"] else 0.0 for k in ids],
            n_bootstrap=n_boot,
            seed=sd,
        )

    paired_deltas = {
        "S4_vlm2_minus_S4_qwen_macro_f1": _pair_f1(s4_v2_recs, s4_q_diag, b_seed + 7100),
        "S5_qwen_minus_S4_qwen_macro_f1": _pair_f1(s5_q_final, s4_q_diag, b_seed + 7110),
        "S5_vlm2_minus_S4_vlm2_macro_f1": _pair_f1(s5_v2_final, s4_v2_recs, b_seed + 7120),
        "S5_qwen_minus_B3_macro_f1": _pair_f1(s5_q_final, b3_diag, b_seed + 7130),
        "S5_qwen_minus_B3_gates_macro_f1": _pair_f1(s5_q_final, b3g_diag, b_seed + 7140),
        "S5_vlm2_minus_B3_macro_f1": _pair_f1(s5_v2_final, b3_diag, b_seed + 7150),
        "S5_vlm2_minus_B3_gates_macro_f1": _pair_f1(s5_v2_final, b3g_diag, b_seed + 7160),
        "S5_vlm2_minus_S5_qwen_macro_f1": _pair_f1(s5_v2_final, s5_q_final, b_seed + 7170),
        "S4_vlm2_minus_S4_qwen_faithfulness": _pair_faith(s4_v2_recs, s4_q_diag, b_seed + 7180),
        "S5_qwen_minus_S4_qwen_faithfulness": _pair_faith(s5_q_final, s4_q_diag, b_seed + 7190),
    }

    # 80-query check summary
    all_q_cands = [c for r in s5_q_win_preds for c in r.get("candidates", [])]
    q_sm, q_sf = _compute_struct_mismatch_and_fab(all_q_cands)
    q_win_summary = {
        "model": q_model_for_80,
        "tag": q_tag_for_80,
        "attribution": compute_attribution_metrics(
            all_q_cands, n_bootstrap=n_boot, seed=b_seed + 8000
        ),
        "faithfulness": {
            **compute_faithfulness_metrics(all_q_cands, n_bootstrap=n_boot, seed=b_seed + 8100),
            "structured_mismatches": q_sm,
            "structured_fabricated": q_sf,
        },
        "abstention": compute_abstention_metrics(
            s5_q_win_preds, n_bootstrap=n_boot, seed=b_seed + 8200
        ),
        "query_count": len(s5_q_win_preds),
        "reused_s4_retrieval_queries": len(q_s4_by_id),
    }

    summary = {
        "roi": "roi2_heldout_test_v2",
        "dataset_version": cfg.dataset_version,
        "split": "test",
        "frozen_config_v2_sha256": actual_sha,
        "vlm1": vlm1,
        "vlm2": vlm2,
        "s5_hybrid_config": {"mode": s5_mode, "override_conf_threshold": s5_thr},
        "hardware_audit": {
            "stage2_torch_cuda_bytes": (
                int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
            ),
            "peak_nvidia_vram_mb": peak_vram_all,
            "post_unload_nvidia_vram_mb": post_vram,
            "ollama_unloaded_ok": unloaded_ok,
        },
        "balanced_diagnostic": balanced_summary,
        "paired_deltas": paired_deltas,
        "query_driven_80_check": q_win_summary,
    }
    sum_path = out_dir / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {sum_path}", flush=True)
    for k, v in balanced_summary.items():
        a = v["attribution"]
        print(
            f"  {k:9s} | full_f1={a['full_coverage_macro_f1']['mean']:.4f} "
            f"sel_f1={a['selective_macro_f1']['mean']:.4f} "
            f"cov={a['coverage']:.3f} "
            f"cm_f1={a['per_class']['CAMERA_MISS_RADAR_CATCH']['f1']:.4f} "
            f"ghost_f1={a['per_class']['RADAR_GHOST_CLUTTER']['f1']:.4f} "
            f"ambig={a['ambiguous_abstention_rate']['mean']:.3f}",
            flush=True,
        )
    return 0


def _run_80_query_check(
    client: OllamaClient,
    verifier: DeterministicGeometricVerifier,
    cfg: Any,
    s5_base: HybridS5Config,
    q_s4_in: list[dict[str, Any]],
    *,
    model: str,
    tag: str,
    out_jsonl: Path,
    expected_sha: str,
) -> tuple[list[dict[str, Any]], float]:
    """Re-run winning S5 critic on exact frozen S4 retrieved candidates for 80 test queries."""
    existing_recs = _load_jsonl(out_jsonl)
    existing_map: dict[str, dict[str, Any]] = {}
    for er in existing_recs:
        if er.get("config_sha256") != expected_sha:
            raise ValueError(f"Resume SHA mismatch in {out_jsonl}")
        existing_map[str(er["query_id"])] = er

    out_recs: list[dict[str, Any]] = []
    peak_vram = _sample_vram_peak(client, 0.0)
    for idx, qrec in enumerate(q_s4_in, start=1):
        qid = str(qrec["query_id"])
        if qid in existing_map:
            out_recs.append(existing_map[qid])
            continue
        qtext = str(qrec["query_text"])
        orig_cands = list(qrec.get("candidates") or [])
        if not orig_cands:
            # Query already abstained at planner/retrieval/similarity gate.
            rec = {**qrec, "config_sha256": expected_sha, "system": tag, "model": model}
            out_recs.append(rec)
            _append_jsonl(out_jsonl, rec)
            continue

        new_cands: list[dict[str, Any]] = []
        reason_set: set[str] = set()
        for cand in orig_cands:
            pkt = verifier.verify(
                cand["sample_data_token"],
                target_conflict_id=cand["conflict_id"],
                render_images=True,
            )
            b3_prior = compute_b3_prior_label(pkt, s5_base)
            assessment, c_ms, _ok = _assess_s5_critic(
                client,
                model=model,
                packet=pkt,
                b3_prior=b3_prior,
                user_query=qtext,
                num_ctx=cfg.vlm.num_ctx,
                num_predict=cfg.vlm.num_predict,
                keep_alive="5m",
            )
            peak_vram = _sample_vram_peak(client, peak_vram)
            eff_lbl, cal_abs, cal_reasons = apply_hybrid_s5_decision(
                pkt, assessment, b3_prior, cfg.abstention, s5_base
            )
            for rr in cal_reasons:
                reason_set.add(rr)
            faith = score_faithfulness(
                assessment,
                pkt,
                range_tol_m=cfg.faithfulness_tolerances.range_tol_m,
                velocity_tol_mps=cfg.faithfulness_tolerances.velocity_tol_mps,
                rcs_tol_dbsm=cfg.faithfulness_tolerances.rcs_tol_dbsm,
                pixel_tol_px=cfg.faithfulness_tolerances.pixel_tol_px,
            )
            new_cands.append(
                {
                    **cand,
                    "b3_prior_label": b3_prior,
                    "raw_label": assessment.attribution_label,
                    "effective_label": eff_lbl,
                    "calibrated_abstained": cal_abs,
                    "calibrated_abstention_reasons": list(cal_reasons),
                    "confidence": float(assessment.confidence),
                    "cited_telemetry": assessment.cited_telemetry.model_dump(),
                    "visual_evidence": assessment.visual_evidence,
                    "root_cause_summary": assessment.root_cause_summary,
                    "faithfulness": faith.model_dump(),
                    "critic_ms": c_ms,
                }
            )
        all_abs = all(c["calibrated_abstained"] for c in new_cands)
        top_reason = (
            (
                new_cands[0]["calibrated_abstention_reasons"][0]
                if new_cands[0]["calibrated_abstention_reasons"]
                else "HEAVY_OCCLUSION_OR_AMBIGUOUS"
            )
            if all_abs
            else "NONE"
        )
        if top_reason != "NONE":
            reason_set.add(top_reason)
        rec = {
            **qrec,
            "config_sha256": expected_sha,
            "system": tag,
            "model": model,
            "abstained": all_abs,
            "abstention_reason": top_reason,
            "observed_abstention_reasons": sorted(reason_set),
            "candidates": new_cands,
        }
        out_recs.append(rec)
        _append_jsonl(out_jsonl, rec)
        if idx % 10 == 0 or idx == len(q_s4_in):
            print(f"[80q:{tag}] {idx}/{len(q_s4_in)} done (vram={peak_vram:.0f}MiB)", flush=True)
    return out_recs, peak_vram


def main() -> int:
    parser = argparse.ArgumentParser(description="ROI #2 VLM2 + Hybrid S5 runner.")
    parser.add_argument("--stage", choices=("smoke", "tune_dev", "eval_test"), required=True)
    parser.add_argument("--candidates", nargs="+", default=list(DEFAULT_CANDIDATES))
    args = parser.parse_args()

    # Keep hashlib imported cleanly.
    _ = hashlib.sha256

    if args.stage == "smoke":
        return _stage_smoke(tuple(args.candidates))
    if args.stage == "tune_dev":
        return _stage_tune_dev()
    return _stage_eval_test()


if __name__ == "__main__":
    raise SystemExit(main())
