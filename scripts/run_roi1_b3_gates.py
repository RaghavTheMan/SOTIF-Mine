"""ROI #1: Unconfounded B3+Gates baseline, Holm-Bonferroni adjustment, and scene-cluster CIs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from sotif_mine.agent import DeterministicGeometricVerifier
from sotif_mine.agent.pipeline import _max_visual_similarity
from sotif_mine.config import PROJECT_ROOT, resolve_version_paths
from sotif_mine.eval.metrics import (
    CANONICAL_ORACLE_LABELS,
    compute_abstention_metrics,
    compute_attribution_metrics,
    compute_latency_metrics,
    holm_bonferroni_adjust,
    scene_clustered_bootstrap_ci,
    scene_clustered_bootstrap_macro_f1,
)
from sotif_mine.eval.runner import (
    _assert_hits_within_split,
    _load_split_tokens,
    compute_file_sha256,
    load_eval_config,
)
from sotif_mine.retrieval import HybridRetriever, TelemetryFilter

EXPECTED_FROZEN_SHA = "f68f47e6134ca893b4365fcb9abd51e070faf5e2cf66de5da8afe93718caacb1"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records),
        encoding="utf-8",
    )


def _cluster_audit_attribution(
    records: list[dict[str, Any]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    canonical_set = set(CANONICAL_ORACLE_LABELS)
    canon = [r for r in records if r.get("oracle_label") in canonical_set]
    ambig = [r for r in records if r.get("oracle_label") == "AMBIGUOUS_HEAVY_OCCLUSION"]
    answered = [r for r in canon if r.get("effective_label") != "ABSTAIN_INSUFFICIENT_EVIDENCE"]
    return {
        "full_coverage_macro_f1_scene_clustered": scene_clustered_bootstrap_macro_f1(
            canon, CANONICAL_ORACLE_LABELS, n_bootstrap=n_bootstrap, seed=seed
        ),
        "selective_macro_f1_scene_clustered": scene_clustered_bootstrap_macro_f1(
            answered, CANONICAL_ORACLE_LABELS, n_bootstrap=n_bootstrap, seed=seed + 13
        ),
        "accuracy_scene_clustered": scene_clustered_bootstrap_ci(
            canon,
            lambda r: 1.0 if r.get("effective_label") == r.get("oracle_label") else 0.0,
            n_bootstrap=n_bootstrap,
            seed=seed + 29,
        ),
        "ambiguous_abstention_scene_clustered": scene_clustered_bootstrap_ci(
            ambig,
            lambda r: (
                1.0
                if (
                    r.get("calibrated_abstained")
                    or r.get("effective_label") == "ABSTAIN_INSUFFICIENT_EVIDENCE"
                )
                else 0.0
            ),
            n_bootstrap=n_bootstrap,
            seed=seed + 43,
        ),
    }


def _cluster_audit_faithfulness(
    records: list[dict[str, Any]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    scored = [r for r in records if r.get("faithfulness") is not None]
    if not scored:
        return {}
    return {
        "pass_rate_scene_clustered": scene_clustered_bootstrap_ci(
            scored,
            lambda r: 1.0 if bool(r["faithfulness"].get("passed")) else 0.0,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "non_fabrication_rate_scene_clustered": scene_clustered_bootstrap_ci(
            scored,
            lambda r: (
                1.0
                if (
                    int(r["faithfulness"].get("mismatched_count", 0)) == 0
                    and int(r["faithfulness"].get("fabricated_count", 0)) == 0
                )
                else 0.0
            ),
            n_bootstrap=n_bootstrap,
            seed=seed + 11,
        ),
    }


def _compute_holm_families(m6_summary: dict[str, Any]) -> dict[str, Any]:
    h1 = m6_summary["paired_deltas"]["h1_retrieval"]

    # Family A: prespecified 3-contrast primary endpoint (overall Recall@10 vs B1/B2/B3).
    primary_raw = {
        f"{pair}:overall_recall@10": float(h1[pair]["overall_recall@10"]["p_value"])
        for pair in ("S4_minus_B1", "S4_minus_B2", "S4_minus_B3")
    }
    # Family B: all 15 S4 retrieval contrasts.
    s4_raw = {
        f"{pair}:{metric}": float(vals["p_value"])
        for pair in ("S4_minus_B1", "S4_minus_B2", "S4_minus_B3")
        for metric, vals in h1[pair].items()
    }
    # Family C: full 20-contrast retrieval table (including B3_minus_B1).
    all_raw = {
        f"{pair}:{metric}": float(vals["p_value"])
        for pair, metrics in h1.items()
        for metric, vals in metrics.items()
    }

    return {
        "primary_3_overall_recall10": {
            "raw_p": primary_raw,
            "holm_p": holm_bonferroni_adjust(primary_raw),
        },
        "s4_15_contrasts": {
            "raw_p": s4_raw,
            "holm_p": holm_bonferroni_adjust(s4_raw),
        },
        "full_20_contrasts": {
            "raw_p": all_raw,
            "holm_p": holm_bonferroni_adjust(all_raw),
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    cfg_path = PROJECT_ROOT / "configs" / "frozen_test.yaml"
    cfg_sha = compute_file_sha256(cfg_path)
    if cfg_sha != EXPECTED_FROZEN_SHA:
        raise RuntimeError(
            f"configs/frozen_test.yaml SHA-256 mismatch: {cfg_sha} != {EXPECTED_FROZEN_SHA}"
        )
    cfg = load_eval_config(cfg_path)
    paths = resolve_version_paths(cfg.dataset_version)
    test_scenes = _load_split_tokens(paths.eval_dir / "splits.json", "test")
    test_scene_set = set(test_scenes)

    m6_dir = PROJECT_ROOT / "experiments" / "m6_heldout_test"
    out_dir = PROJECT_ROOT / "experiments" / "roi_upgrade"
    out_dir.mkdir(parents=True, exist_ok=True)

    m6_summary = json.loads((m6_dir / "summary.json").read_text(encoding="utf-8"))
    b3_diag_in = _load_jsonl(m6_dir / "balanced_diag_B3.jsonl")
    b3_pred_in = _load_jsonl(m6_dir / "predictions_B3.jsonl")
    b1_diag_in = _load_jsonl(m6_dir / "balanced_diag_B1.jsonl")
    s4_diag_in = _load_jsonl(m6_dir / "balanced_diag_S4.jsonl")
    b1_pred_in = _load_jsonl(m6_dir / "predictions_B1.jsonl")
    s4_pred_in = _load_jsonl(m6_dir / "predictions_S4.jsonl")

    verifier = DeterministicGeometricVerifier(
        runtime_db_path=paths.runtime_db_path,
        extracted_root=paths.extracted_root,
        output_dir=paths.verifier_cache_dir / "roi1_b3_gates",
        abstention_config=cfg.abstention,
    )

    # 1) Balanced diagnostic (n=75): apply exact frozen verifier physical gates to B3.
    b3g_diag: list[dict[str, Any]] = []
    for rec in b3_diag_in:
        if rec["scene_token"] not in test_scene_set:
            raise RuntimeError(f"Split leakage in balanced_diag_B3: {rec['scene_token']}")
        pkt = verifier.verify(
            rec["sample_data_token"],
            target_conflict_id=rec["conflict_id"],
            render_images=False,
        )
        triggers = list(pkt.abstention_triggers)
        if triggers:
            eff_lbl = "ABSTAIN_INSUFFICIENT_EVIDENCE"
            cal_abs = True
        else:
            eff_lbl = rec["raw_label"]
            cal_abs = False
        b3g_diag.append(
            {
                **rec,
                "system": "B3+Gates",
                "effective_label": eff_lbl,
                "calibrated_abstained": cal_abs,
                "calibrated_abstention_reasons": triggers,
                "confidence": 0.0 if cal_abs else 1.0,
            }
        )
    _write_jsonl(out_dir / "balanced_diag_B3_gates.jsonl", b3g_diag)

    # 2) Query-driven Tier 2 (80 test queries): CPU SigLIP2 similarity gate + verifier gates.
    hybrid_ret = HybridRetriever(
        runtime_db_path=paths.runtime_db_path,
        lance_dir=paths.lance_dir,
        rrf_config=cfg.rrf,
    )
    b3_rrf = cfg.rrf.model_copy(update={"require_telemetry_match": False, "force_sql": True})
    sim_thresh = float(cfg.abstention.min_visual_similarity)
    b3g_preds: list[dict[str, Any]] = []
    split_violations = 0

    for rec in b3_pred_in:
        qid = str(rec["query_id"])
        qtext = str(rec["query_text"])
        tv0 = time.perf_counter()
        hits = hybrid_ret.search(
            visual_query=qtext,
            telemetry_filter=TelemetryFilter(
                dataset_version=cfg.dataset_version,
                allowed_scene_tokens=test_scenes,
            ),
            top_k=cfg.eval.top_k,
            rrf_config=b3_rrf,
        )
        try:
            _assert_hits_within_split(hits, test_scene_set, system="B3+Gates", query_id=qid)
        except RuntimeError:
            split_violations += 1
            raise
        max_sim = _max_visual_similarity(hits) if hits else float("-inf")
        gate_ms = (time.perf_counter() - tv0) * 1000.0

        ver_ms = 0.0
        new_cands: list[dict[str, Any]] = []
        if not hits:
            abstained = True
            abstention_reason = "OUT_OF_CORPUS_OR_NO_EVIDENCE"
            obs_reasons = [abstention_reason]
        elif max_sim < sim_thresh:
            abstained = True
            abstention_reason = "LOW_RETRIEVAL_CONFIDENCE"
            obs_reasons = [abstention_reason]
        else:
            reason_set: set[str] = set()
            for cand in rec.get("candidates", []):
                tv1 = time.perf_counter()
                pkt = verifier.verify(
                    cand["sample_data_token"],
                    target_conflict_id=cand["conflict_id"],
                    render_images=False,
                )
                ver_ms += (time.perf_counter() - tv1) * 1000.0
                triggers = list(pkt.abstention_triggers)
                reason_set.update(triggers)
                if triggers:
                    eff_lbl = "ABSTAIN_INSUFFICIENT_EVIDENCE"
                    cal_abs = True
                else:
                    eff_lbl = cand["raw_label"]
                    cal_abs = False
                new_cands.append(
                    {
                        **cand,
                        "effective_label": eff_lbl,
                        "calibrated_abstained": cal_abs,
                        "calibrated_abstention_reasons": triggers,
                        "confidence": 0.0 if cal_abs else 1.0,
                    }
                )
            if new_cands and all(c["calibrated_abstained"] for c in new_cands):
                abstained = True
                abstention_reason = (
                    new_cands[0]["calibrated_abstention_reasons"][0]
                    if new_cands[0]["calibrated_abstention_reasons"]
                    else "LOW_VISUAL_QUALITY"
                )
                obs_reasons = sorted(reason_set)
            else:
                abstained = False
                abstention_reason = "NONE"
                obs_reasons = sorted(reason_set)

        stage_ms = dict(rec.get("stage_latencies_ms") or {})
        stage_ms["verifier_ms"] = round(ver_ms, 2)
        stage_ms["sim_gate_retrieval_ms"] = round(gate_ms, 2)
        # Keep exact B3 retrieval time + incremental verifier gate time for fair latency comparison.
        b3_total = float(rec.get("total_latency_ms", 0.0))
        b3g_preds.append(
            {
                **rec,
                "system": "B3+Gates",
                "max_visual_similarity": round(max_sim, 6) if max_sim > float("-inf") else None,
                "abstained": abstained,
                "abstention_reason": abstention_reason,
                "observed_abstention_reasons": obs_reasons,
                "candidates": new_cands if not abstained or new_cands else [],
                "stage_latencies_ms": stage_ms,
                "total_latency_ms": round(b3_total + ver_ms, 2),
            }
        )
    _write_jsonl(out_dir / "predictions_B3_gates.jsonl", b3g_preds)

    # Assert strictly 0 PyTorch CUDA bytes in Stage 2.
    stage2_torch_cuda_bytes = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0
    if stage2_torch_cuda_bytes != 0:
        raise RuntimeError(f"Expected 0 PyTorch CUDA bytes, got {stage2_torch_cuda_bytes}")

    n_boot = cfg.eval.n_bootstrap
    b_seed = cfg.eval.bootstrap_seed

    # 3) Standard + scene-clustered metrics for balanced diagnostic & query-driven Tier 2.
    b3g_all_cands = [c for r in b3g_preds for c in r.get("candidates", [])]
    b1_all_cands = [c for r in b1_pred_in for c in r.get("candidates", [])]
    b3_all_cands = [c for r in b3_pred_in for c in r.get("candidates", [])]
    s4_all_cands = [c for r in s4_pred_in for c in r.get("candidates", [])]

    b3g_attr = compute_attribution_metrics(b3g_diag, n_bootstrap=n_boot, seed=b_seed + 4000)
    query_b3g_attr = compute_attribution_metrics(
        b3g_all_cands, n_bootstrap=n_boot, seed=b_seed + 1000
    )
    query_b3g_abs = compute_abstention_metrics(b3g_preds, n_bootstrap=n_boot, seed=b_seed + 3000)
    query_b3g_lat = compute_latency_metrics(b3g_preds)

    # Exact B3+Gates abstention check per reason breakdown.
    scene_cluster_audit = {
        "balanced_diagnostic": {
            "B1": {
                **_cluster_audit_attribution(b1_diag_in, n_bootstrap=n_boot, seed=b_seed + 8100),
                **_cluster_audit_faithfulness(b1_diag_in, n_bootstrap=n_boot, seed=b_seed + 8150),
            },
            "B3": _cluster_audit_attribution(b3_diag_in, n_bootstrap=n_boot, seed=b_seed + 8200),
            "B3+Gates": _cluster_audit_attribution(
                b3g_diag, n_bootstrap=n_boot, seed=b_seed + 8300
            ),
            "S4": {
                **_cluster_audit_attribution(s4_diag_in, n_bootstrap=n_boot, seed=b_seed + 8400),
                **_cluster_audit_faithfulness(s4_diag_in, n_bootstrap=n_boot, seed=b_seed + 8450),
            },
        },
        "query_driven_tier2": {
            "B1": {
                **_cluster_audit_attribution(b1_all_cands, n_bootstrap=n_boot, seed=b_seed + 9100),
                **_cluster_audit_faithfulness(b1_all_cands, n_bootstrap=n_boot, seed=b_seed + 9150),
            },
            "B3": _cluster_audit_attribution(b3_all_cands, n_bootstrap=n_boot, seed=b_seed + 9200),
            "B3+Gates": _cluster_audit_attribution(
                b3g_all_cands, n_bootstrap=n_boot, seed=b_seed + 9300
            ),
            "S4": {
                **_cluster_audit_attribution(s4_all_cands, n_bootstrap=n_boot, seed=b_seed + 9400),
                **_cluster_audit_faithfulness(s4_all_cands, n_bootstrap=n_boot, seed=b_seed + 9450),
            },
        },
    }

    holm_families = _compute_holm_families(m6_summary)

    payload = {
        "roi": "roi1_b3_gates_and_statistical_rigor",
        "dataset_version": cfg.dataset_version,
        "split": "test",
        "frozen_config_sha256": cfg_sha,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hardware_audit": {
            "stage2_torch_cuda_bytes": stage2_torch_cuda_bytes,
            "split_leakage_violations": split_violations,
        },
        "gates_applied": {
            "max_reliable_radar_range_m": cfg.abstention.max_reliable_radar_range_m,
            "min_visual_luma": cfg.abstention.min_visual_luma,
            "max_dark_pixel_ratio_with_low_luma": cfg.abstention.max_dark_pixel_ratio_with_low_luma,
            "low_luma_with_dark_ratio": cfg.abstention.low_luma_with_dark_ratio,
            "max_glare_ratio": cfg.abstention.max_glare_ratio,
            "min_blur_laplacian": cfg.abstention.min_blur_laplacian,
            "min_visual_similarity": cfg.abstention.min_visual_similarity,
        },
        "b3_gates_balanced_diagnostic": {
            "attribution": b3g_attr,
        },
        "b3_gates_query_driven": {
            "attribution": query_b3g_attr,
            "abstention": query_b3g_abs,
            "latency": query_b3g_lat,
        },
        "m6_report_ci_typo_check": {
            "s4_balanced_full_macro_f1_summary_json": m6_summary["balanced_diagnostic"]["S4"][
                "attribution"
            ]["full_coverage_macro_f1"],
            "eval_report_md_had_typo": "[0.422, 0.650]",
            "correct_ci95": m6_summary["balanced_diagnostic"]["S4"]["attribution"][
                "full_coverage_macro_f1"
            ]["ci95"],
        },
        "holm_bonferroni_h1_retrieval": holm_families,
        "scene_clustered_bootstrap_audit": scene_cluster_audit,
    }
    out_path = out_dir / "roi1_b3_gates_stats.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {out_path} in {payload['elapsed_s']:.1f}s")
    print(
        f"B3+Gates Balanced: full_f1={b3g_attr['full_coverage_macro_f1']['mean']:.4f}, "
        f"sel_f1={b3g_attr['selective_macro_f1']['mean']:.4f}, "
        f"cov={b3g_attr['coverage']:.4f}, "
        f"ambig_abs={b3g_attr['ambiguous_abstention_rate']['mean']:.4f}"
    )
    print(
        f"B3+Gates Query Abs: acc={query_b3g_abs['accuracy']['mean']:.4f}, "
        f"f1={query_b3g_abs['f1']:.4f}, "
        f"rec={query_b3g_abs['recall']['mean']:.4f}, "
        f"reason_match={query_b3g_abs['reason_match_rate']['mean']:.4f}, "
        f"cm_rec={query_b3g_abs['true_conflict_recall']['mean']:.4f}"
    )
    print("Holm-Bonferroni (primary 3 overall Recall@10):")
    for k, vp in holm_families["primary_3_overall_recall10"]["holm_p"].items():
        rp = holm_families["primary_3_overall_recall10"]["raw_p"][k]
        print(f"  {k}: raw_p={rp:.4f} -> holm_p={vp:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
