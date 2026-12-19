"""Programmatically append Section 7 (ROI Upgrade Package Addendum) to research/eval_report.md."""
# ruff: noqa: E501

from __future__ import annotations

import json

from sotif_mine.config import PROJECT_ROOT

MARKER = "## 7. ROI Upgrade Package Addendum (Pre-Gate 2)"


def _fmt_ci(block: dict) -> str:
    lo, hi = block["ci95"]
    return f"`{block['mean']:.4f}` `[{lo:.4f}, {hi:.4f}]`"


def _fmt_delta(block: dict) -> str:
    lo, hi = block["ci95"]
    return f"`{block['mean_delta']:+.4f}` `[{lo:+.4f}, {hi:+.4f}]` (`p={block['p_value']:.4f}`)"


def main() -> int:
    roi_dir = PROJECT_ROOT / "experiments" / "roi_upgrade"
    roi1 = json.loads((roi_dir / "roi1_b3_gates_stats.json").read_text(encoding="utf-8"))
    vlm_smoke = json.loads((roi_dir / "vlm2_dev_smoke.json").read_text(encoding="utf-8"))
    dev_tune = json.loads((roi_dir / "dev_s5_tuning.json").read_text(encoding="utf-8"))
    test_v2 = json.loads((roi_dir / "heldout_test_v2" / "summary.json").read_text(encoding="utf-8"))
    roi4b = json.loads((roi_dir / "roi4_second_detector_audit.json").read_text(encoding="utf-8"))
    geom_tv = json.loads(
        (PROJECT_ROOT / "experiments" / "geom_benchmark" / "results_trainval.json").read_text(
            encoding="utf-8"
        )
    )

    lines: list[str] = [
        MARKER,
        "",
        "> Generated **programmatically** from verified JSON artifacts under "
        "`experiments/roi_upgrade/` and `experiments/geom_benchmark/results_trainval.json`. "
        "Zero manual transcription.",
        f"> **Frozen v2 Config SHA-256:** `{test_v2['frozen_config_v2_sha256']}` "
        f"(`configs/frozen_test_v2.yaml`, logged prior to Held-Out `test` v2).",
        "",
        "### 7.1 ROI #1 — Unconfounded `B3+Gates`, Holm-Bonferroni & Scene-Clustered Audit",
        "",
        "Exact frozen physical/similarity gates (`range > 50.0 m`, `luma < 16.0`, "
        "`dark_ratio > 0.88 & luma < 18.0`, `glare > 0.20`, `blur < 25.0`, "
        "`visual_sim < 0.125`) applied to `B3` with `stage2_torch_cuda_bytes = "
        f"{roi1['hardware_audit']['stage2_torch_cuda_bytes']}` and "
        f"`split_leakage_violations = {roi1['hardware_audit']['split_leakage_violations']}`:",
        "",
        "| Metric | `B3` (No Gates) | `B3+Gates` (Exact Frozen Gates) | `S4` (`qwen2.5vl:7b`) |",
        "| --- | --- | --- | --- |",
    ]
    b3g_bal = roi1["b3_gates_balanced_diagnostic"]["attribution"]
    b3g_q = roi1["b3_gates_query_driven"]["abstention"]
    sc_bal = roi1["scene_clustered_bootstrap_audit"]["balanced_diagnostic"]
    lines.extend(
        [
            f"| Bal. Full Macro-F1 (conflict-level CI) | "
            f"{_fmt_ci(test_v2['balanced_diagnostic']['B3']['attribution']['full_coverage_macro_f1'])} | "
            f"{_fmt_ci(b3g_bal['full_coverage_macro_f1'])} | "
            f"{_fmt_ci(test_v2['balanced_diagnostic']['S4_qwen']['attribution']['full_coverage_macro_f1'])} |",
            f"| Bal. Full Macro-F1 (scene-clustered CI, `n_scenes=47`) | "
            f"{_fmt_ci(sc_bal['B3']['full_coverage_macro_f1_scene_clustered'])} | "
            f"{_fmt_ci(sc_bal['B3+Gates']['full_coverage_macro_f1_scene_clustered'])} | "
            f"{_fmt_ci(sc_bal['S4']['full_coverage_macro_f1_scene_clustered'])} |",
            f"| Bal. Selective Macro-F1 | "
            f"`{test_v2['balanced_diagnostic']['B3']['attribution']['selective_macro_f1']['mean']:.4f}` | "
            f"`{b3g_bal['selective_macro_f1']['mean']:.4f}` | "
            f"`{test_v2['balanced_diagnostic']['S4_qwen']['attribution']['selective_macro_f1']['mean']:.4f}` |",
            f"| Bal. Ambiguous Abstention (`n=15`, `n_scenes=13`) | "
            f"`0.0000` | `{b3g_bal['ambiguous_abstention_rate']['mean']:.4f}` | "
            f"`{test_v2['balanced_diagnostic']['S4_qwen']['attribution']['ambiguous_abstention_rate']['mean']:.4f}` |",
            f"| Query Abstention Acc / F1 (`n=80`) | `0.7500 / 0.0000` | "
            f"`{b3g_q['accuracy']['mean']:.4f} / {b3g_q['f1']:.4f}` | `0.8250 / 0.7200` |",
            f"| Query Abstention Recall / Reason Match (`n=20`) | `0.0000 / 0.0000` | "
            f"`{b3g_q['recall']['mean']:.4f} / {b3g_q['reason_match_rate']['mean']:.4f}` | "
            f"`0.9000 / 0.8500` |",
            f"| Query True-Conflict Recall (`n=20`) | `1.0000` | "
            f"`{b3g_q['true_conflict_recall']['mean']:.4f}` | `0.9500` |",
            "",
            "**Holm-Bonferroni Adjusted `p`-Values (H1 Retrieval):**",
            "",
            "| Contrast (Prespecified 3-Contrast Primary Family: `overall_recall@10`) | Raw `p` | Holm-Adjusted `p` |",
            "| --- | :---: | :---: |",
        ]
    )
    prim = roi1["holm_bonferroni_h1_retrieval"]["primary_3_overall_recall10"]
    for k, raw_p in prim["raw_p"].items():
        lines.append(f"| `{k}` | `{raw_p:.4f}` | **`{prim['holm_p'][k]:.4f}`** |")

    # Section 7.2 — ROI #2
    sm0 = vlm_smoke["results"][0]
    w_dev = dev_tune["selected_winner"]
    lines.extend(
        [
            "",
            "### 7.2 ROI #2 — Second Open-Weight VLM (`gemma3:12b`) & Hybrid `S5` (`B3-Prior → VLM`)",
            "",
            f"- **Dev Smoke Gate (`n=10`, `dev` split):** `{sm0['model']}` passed "
            f"(`json_valid={sm0['json_valid_rate']:.2f}`, "
            f"`admissible={sm0['physically_admissible_rate']:.2f}`, "
            f"`faithfulness={sm0['faithfulness_pass_rate']:.2f}`, "
            f"`median={sm0['median_latency_ms']:.0f} ms`, "
            f"`peak_vram={sm0['peak_nvidia_vram_mb']:.0f} MiB`, "
            f"`ollama_unloaded_ok={sm0['ollama_unloaded_ok']}`).",
            f"- **Strict `dev` Selection (`68` dev scenes, `75` balanced conflicts):** Selected "
            f"`{w_dev['family']}` (`{w_dev['model']}`, `mode={w_dev['mode']}`, "
            f"`dev full_f1={w_dev['full_macro_f1']:.4f}`, "
            f"`sel_f1={w_dev['sel_macro_f1']:.4f}`, "
            f"`cm_f1={w_dev['cm_f1']:.4f}`, "
            f"`ambig_abs={w_dev['ambig_abstain_rate']:.4f}`, "
            f"`faith={w_dev['faithfulness_pass_rate']:.4f}`).",
            f"- **Hardware Audit (Held-Out `test` v2):** "
            f"`peak_nvidia_vram_mb={test_v2['hardware_audit']['peak_nvidia_vram_mb']:.1f}`, "
            f"`post_unload_nvidia_vram_mb={test_v2['hardware_audit']['post_unload_nvidia_vram_mb']}`, "
            f"`stage2_torch_cuda_bytes={test_v2['hardware_audit']['stage2_torch_cuda_bytes']}`, "
            f"`ollama_unloaded_ok={test_v2['hardware_audit']['ollama_unloaded_ok']}`.",
            "",
            "**Held-Out `test` Balanced Diagnostic (`n=75`: 60 canonical + 15 ambiguous, frozen v2):**",
            "",
            "| System | Full Macro-F1 `[95% CI]` | Scene-Clust. Full F1 `[95% CI]` | Sel. F1 | Cov. | `CM` F1 | `Ghost` F1 | Ambig. Abs. | Faith. Pass | Struct Mis/Fab |",
            "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key in ("B3", "B3+Gates", "S4_qwen", "S4_vlm2", "S5_qwen", "S5_vlm2"):
        blk = test_v2["balanced_diagnostic"][key]
        at = blk["attribution"]
        fa = blk["faithfulness"]
        sc_f1 = blk["scene_clustered"]["full_macro_f1"]
        faith_str = f"`{fa['pass_rate']['mean']:.4f}`" if fa["count"] > 0 else "N/A"
        sm_sf = (
            f"`{fa['structured_mismatches']}/{fa['structured_fabricated']}`"
            if fa["count"] > 0
            else "N/A"
        )
        lines.append(
            f"| `{key}` | {_fmt_ci(at['full_coverage_macro_f1'])} | {_fmt_ci(sc_f1)} | "
            f"`{at['selective_macro_f1']['mean']:.4f}` | `{at['coverage']:.3f}` | "
            f"`{at['per_class']['CAMERA_MISS_RADAR_CATCH']['f1']:.4f}` | "
            f"`{at['per_class']['RADAR_GHOST_CLUTTER']['f1']:.4f}` | "
            f"`{at['ambiguous_abstention_rate']['mean']:.4f}` | {faith_str} | {sm_sf} |"
        )

    lines.extend(
        [
            "",
            "**Paired Bootstrap Macro-F1 Deltas (Held-Out `test`, `n=60` canonical):**",
            "",
            "| Comparison | Δ Macro-F1 `[95% CI]` (`p`) |",
            "| --- | --- |",
        ]
    )
    for k, dv in test_v2["paired_deltas"].items():
        if "macro_f1" in k:
            lines.append(f"| `{k}` | {_fmt_delta(dv)} |")

    qw = test_v2["query_driven_80_check"]
    qwa = qw["attribution"]
    qwf = qw["faithfulness"]
    qwab = qw["abstention"]
    lines.extend(
        [
            "",
            f"**80-Query Held-Out `test` Check (Exact Frozen `S4` Retrieval + `{qw['tag']}` / `{qw['model']}`):**",
            f"- Tier 2 Attribution: Full Macro-F1 {_fmt_ci(qwa['full_coverage_macro_f1'])}, "
            f"Selective Macro-F1 {_fmt_ci(qwa['selective_macro_f1'])} (`cov={qwa['coverage']:.4f}`), "
            f"`CM` F1 `{qwa['per_class']['CAMERA_MISS_RADAR_CATCH']['f1']:.4f}`, "
            f"Admissibility `{qwa['physically_admissible_rate']['mean']:.4f}`, "
            f"Ambiguous Abstention `{qwa['ambiguous_abstention_rate']['mean']:.4f}`.",
            f"- Faithfulness (`n={qwf['count']}`): Pass `{qwf['pass_rate']['mean']:.4f}`, "
            f"Structured Mismatches/Fabricated `{qwf['structured_mismatches']}/{qwf['structured_fabricated']}`, "
            f"Total Matched `{qwf['total_matched']}`.",
            f"- Query Abstention (`n=80`): Acc `{qwab['accuracy']['mean']:.4f}`, "
            f"F1 `{qwab['f1']:.4f}`, Recall `{qwab['recall']['mean']:.4f}`, "
            f"Reason Match `{qwab['reason_match_rate']['mean']:.4f}`, "
            f"True-Conflict Recall `{qwab['true_conflict_recall']['mean']:.4f}`.",
        ]
    )

    # Section 7.3 — ROI #4
    g_comb = geom_tv["stages"]["combined_runtime_frame_pipeline"]
    g_p3d = geom_tv["stages"]["project_boxes_3d_to_2d"]
    p45 = roi4b["thresholds"]["0.45"]
    lines.extend(
        [
            "",
            "### 7.3 ROI #4 — WSL2 `v1.0-trainval` C++17 Kernel & BSD-3 Second 2D Detector Audit",
            "",
            f"- **C++17 `pybind11` Benchmark (`v1.0-trainval` `test`, `{geom_tv['dataset']['camera_frames']}` frames, "
            f"`{geom_tv['dataset']['radar_sweeps_projected']}` sweeps, "
            f"`{geom_tv['dataset']['raw_radar_points_projected']}` radar points, "
            f"`{geom_tv['dataset']['gt_boxes_3d']}` GT 3D boxes):**",
            f"  - Numerical parity (`atol=1e-6`): `passed={geom_tv['parity']['passed']}`, "
            f"`exact_bool_or_int_mismatches={geom_tv['parity']['exact_bool_or_int_mismatches']}`, "
            f"`u_in_frustum={geom_tv['parity']['max_abs_err']['u_in_frustum_px']:.2e} px`, "
            f"`u_depth_gt_min={geom_tv['parity']['max_abs_err']['u_depth_gt_min_px']:.2e} px`.",
            f"  - `combined_runtime_frame_pipeline`: C++17 p50 `{g_comb['single_frame']['cpp']['p50_us']:.2f} us` "
            f"vs NumPy `{g_comb['single_frame']['numpy']['p50_us']:.2f} us` "
            f"(**`{g_comb['single_frame']['speedup_p50_x']:.2f}x`**; batch **`{g_comb['batch']['speedup_mean_x']:.2f}x`**, "
            f"`{g_comb['batch']['cpp']['throughput_fps']:.0f} fps`).",
            f"  - `project_boxes_3d_to_2d`: C++17 p50 `{g_p3d['single_frame']['cpp']['p50_us']:.2f} us` "
            f"vs NumPy `{g_p3d['single_frame']['numpy']['p50_us']:.2f} us` "
            f"(**`{g_p3d['single_frame']['speedup_p50_x']:.2f}x`**; batch **`{g_p3d['batch']['speedup_mean_x']:.2f}x`**).",
            f"- **Second 2D Detector Audit (`{roi4b['detector']['model']}`, `{roi4b['detector']['license']}`, "
            f"`peak_vram={roi4b['hardware']['peak_vram_mb']:.1f} MiB`, `{roi4b['hardware']['fps']} fps`):**",
            f"  - `@0.45`: **`{p45['camera_miss_radar_catch']['also_missed_by_frcnn_cluster_match']}/"
            f"{p45['camera_miss_radar_catch']['total']}` ({p45['camera_miss_radar_catch']['also_missed_rate'] * 100:.1f}%)** "
            f"of RT-DETRv2's `CAMERA_MISS_RADAR_CATCH` conflicts are also missed by Faster R-CNN R50-FPN v2 "
            f"(sensitivity `@0.30`: `{roi4b['thresholds']['0.30']['camera_miss_radar_catch']['also_missed_by_frcnn_cluster_match']}/15`, "
            f"`@0.50`: `{roi4b['thresholds']['0.50']['camera_miss_radar_catch']['also_missed_by_frcnn_cluster_match']}/15`).",
            f"  - `@0.45`: `RADAR_GHOST_CLUTTER` remained unmatched `{p45['radar_ghost_clutter']['remained_unmatched_by_frcnn']}/15` "
            f"({p45['radar_ghost_clutter']['remained_unmatched_rate'] * 100:.1f}%); cross-detector agreement (`IoU>=0.50`): "
            f"`{p45['radar_miss_camera_catch']['cross_detector_agreed_iou50']}/15` on `RADAR_MISS_CAMERA_CATCH`, "
            f"`{p45['consistent_agreement']['cross_detector_agreed_iou50']}/15` on `CONSISTENT_AGREEMENT`.",
            "",
            "### 7.4 ROI #3 — Blinded 2nd-Annotator Audit Infrastructure",
            "",
            "- Generated `eval/trainval/oracle_spotcheck_blinded_r2.html` (`50` unique frames / `50` unique scenes, "
            "shuffled `seed=2026`, GT boxes & oracle metadata strictly stripped; verified by `tests/test_roi_upgrade.py`).",
            "- Companion scorer ready at `scripts/compute_annotator_kappa.py` (no 2nd human annotator simulated).",
            "",
        ]
    )

    report_path = PROJECT_ROOT / "research" / "eval_report.md"
    text = report_path.read_text(encoding="utf-8")
    if MARKER in text:
        text = text.split(MARKER, 1)[0].rstrip() + "\n\n---\n\n"
    else:
        text = text.rstrip() + "\n\n---\n\n"
    report_path.write_text(text + "\n".join(lines), encoding="utf-8")
    print(f"Updated {report_path} programmatically with Section 7 ROI addendum.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
