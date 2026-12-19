"""Milestone 6 Dev-Only Tuning Script (STRICTLY 68 `dev` scenes, ZERO `test` access).

Runs three reproducible experiments saved to `experiments/m6_dev_tuning/`:
1. M4 Carry-Forward Schema & Prompt Ablation (40 stratified `dev` conflicts):
   - V0: Generic CriticAssessment + M4 prompt
   - V1: Conflict-type-specialized Pydantic schemas + M4 prompt
   - V2: Conflict-type-specialized Pydantic schemas + refined prompt
2. QueryPlanner cache on `dev` + RRF weight / rrf_k grid search over 60 answerable `dev` queries.
3. Abstention threshold calibration (visual similarity, luma, glare, blur, range, confidence)
   and B3 deterministic rule threshold calibration on `dev` ONLY.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import duckdb
import numpy as np

from sotif_mine.agent import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    GROUNDED_CRITIC_REFINED_PROMPT,
    GROUNDED_CRITIC_SYSTEM_PROMPT,
    AbstentionConfig,
    DeterministicGeometricVerifier,
    OllamaClient,
    QueryPlanner,
    VlmCritic,
    apply_calibrated_abstention,
)
from sotif_mine.config import PROJECT_ROOT, resolve_version_paths
from sotif_mine.eval.faithfulness import score_faithfulness
from sotif_mine.eval.metrics import (
    aggregate_retrieval_metrics,
    compute_attribution_metrics,
    compute_faithfulness_metrics,
    compute_query_retrieval_metrics,
)
from sotif_mine.eval.runner import (
    DeterministicConflictRuleConfig,
    _compute_query_gt_sets,
    deterministic_conflict_rule,
    sample_balanced_conflicts,
)
from sotif_mine.retrieval import HybridRetriever, RRFConfig

OUT_DIR = PROJECT_ROOT / "experiments" / "m6_dev_tuning"
VERSION = "v1.0-trainval"
SPLIT = "dev"


def _load_dev_scenes_and_queries() -> tuple[list[str], list[dict[str, Any]]]:
    paths = resolve_version_paths(VERSION)
    splits = json.loads((paths.eval_dir / "splits.json").read_text(encoding="utf-8"))
    dev_scenes = [str(t) for t in splits["dev_scene_tokens"]]
    queries = list(
        json.loads((paths.eval_dir / "benchmark_queries.json").read_text(encoding="utf-8"))[
            "queries"
        ]
    )
    assert len(dev_scenes) == 68, f"Expected 68 dev scenes, got {len(dev_scenes)}"
    return dev_scenes, queries


def _sample_dev_schema_ablation_set() -> list[dict[str, Any]]:
    """Sample 40 stratified canonical conflicts strictly from `dev` (12/12/10/6)."""
    paths = resolve_version_paths(VERSION)
    # Use sample_balanced_conflicts per class so we get exact 12/12/10/6 across unique frames.
    quotas = [
        ("CAMERA_MISS_RADAR_CATCH", 12),
        ("RADAR_GHOST_CLUTTER", 12),
        ("RADAR_MISS_CAMERA_CATCH", 10),
        ("CONSISTENT_AGREEMENT", 6),
    ]
    conn = duckdb.connect(str(paths.eval_db_path), read_only=True)
    samples: list[dict[str, Any]] = []
    used_frames: set[str] = set()
    try:
        conn.execute(f"ATTACH '{paths.runtime_db_path.as_posix()}' AS rt (READ_ONLY);")
        for lbl, limit in quotas:
            rows = conn.execute(
                """
                SELECT
                    eo.conflict_id, eo.sample_data_token, eo.scene_token,
                    eo.runtime_conflict_type, eo.oracle_label, eo.oracle_reason,
                    pc.range_m, cf.mean_luma
                FROM eval_conflict_oracle eo
                JOIN eval_scenes es
                  ON es.scene_token = eo.scene_token AND es.dataset_version = eo.dataset_version
                JOIN rt.projected_conflicts pc
                  ON pc.conflict_id = eo.conflict_id AND pc.dataset_version = eo.dataset_version
                JOIN rt.camera_frames cf
                  ON cf.sample_data_token = eo.sample_data_token
                WHERE eo.dataset_version = ?
                  AND es.split = 'dev'
                  AND eo.oracle_label = ?
                  AND (pc.range_m IS NULL OR pc.range_m <= 50.0)
                ORDER BY md5(eo.conflict_id || ':m6dev_schema_v1')
                LIMIT ?;
                """,
                [VERSION, lbl, limit * 8],
            ).fetchall()
            picked = 0
            for r in rows:
                tok = str(r[1])
                if tok in used_frames:
                    continue
                used_frames.add(tok)
                samples.append(
                    {
                        "conflict_id": str(r[0]),
                        "sample_data_token": tok,
                        "scene_token": str(r[2]),
                        "conflict_type": str(r[3]),
                        "oracle_label": str(r[4]),
                        "oracle_reason": str(r[5]),
                        "range_m": float(r[6]) if r[6] is not None else None,
                        "mean_luma": float(r[7]),
                    }
                )
                picked += 1
                if picked >= limit:
                    break
            assert picked == limit, f"Only sampled {picked}/{limit} for {lbl}"
    finally:
        conn.close()
    return samples


def run_schema_ablation(
    ollama_client: OllamaClient,
    verifier: DeterministicGeometricVerifier,
    dev_scene_set: set[str],
) -> dict[str, Any]:
    out_path = OUT_DIR / "schema_ablation.json"
    if out_path.is_file():
        print("[dev] Loaded cached schema_ablation.json", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    samples = _sample_dev_schema_ablation_set()
    for s in samples:
        assert s["scene_token"] in dev_scene_set, f"Leakage: {s['scene_token']}"

    # Pre-render verifier overlays once for all 40 frames.
    packets = [
        verifier.verify(
            s["sample_data_token"], target_conflict_id=s["conflict_id"], render_images=True
        )
        for s in samples
    ]

    variants = [
        {
            "id": "V0",
            "name": "V0: Generic + M4 Prompt",
            "use_specialized_schemas": False,
            "prompt": GROUNDED_CRITIC_SYSTEM_PROMPT,
            "prompt_variant": "m4",
        },
        {
            "id": "V1",
            "name": "V1: Specialized + M4 Prompt",
            "use_specialized_schemas": True,
            "prompt": GROUNDED_CRITIC_SYSTEM_PROMPT,
            "prompt_variant": "m4",
        },
        {
            "id": "V2",
            "name": "V2: Specialized + Refined Prompt",
            "use_specialized_schemas": True,
            "prompt": GROUNDED_CRITIC_REFINED_PROMPT,
            "prompt_variant": "refined",
        },
    ]

    abs_cfg = AbstentionConfig()
    results: list[dict[str, Any]] = []
    for var in variants:
        print(
            f"[schema_ablation] Running {var['name']} on {len(samples)} dev frames...", flush=True
        )
        critic = VlmCritic(
            ollama_client,
            model=DEFAULT_VLM_MODEL,
            think=DEFAULT_VLM_THINK,
            grounded=True,
            use_specialized_schemas=bool(var["use_specialized_schemas"]),
            system_prompt_override=str(var["prompt"]),
        )
        recs: list[dict[str, Any]] = []
        latencies: list[float] = []
        valid_first_pass = 0
        for idx, (s, pkt) in enumerate(zip(samples, packets, strict=True), start=1):
            parsed, raw_res = critic.assess_with_meta(
                pkt,
                user_query="Classify this sensor conflict accurately.",
                retry_on_invalid=True,
                keep_alive="5m",
            )
            latencies.append(raw_res.latency_ms)
            if raw_res.strict_first_pass_valid:
                valid_first_pass += 1
            if parsed is None:
                raw_lbl = "ABSTAIN_INSUFFICIENT_EVIDENCE"
                eff_lbl = raw_lbl
                cal_abs = True
                conf = 0.0
                faith_dict = None
            else:
                eff_lbl, cal_abs, _ = apply_calibrated_abstention(pkt, parsed, abs_cfg)
                raw_lbl = parsed.attribution_label
                conf = parsed.confidence
                faith_dict = score_faithfulness(parsed, pkt).model_dump()
            recs.append(
                {
                    "conflict_id": s["conflict_id"],
                    "conflict_type": s["conflict_type"],
                    "oracle_label": s["oracle_label"],
                    "raw_label": raw_lbl,
                    "effective_label": eff_lbl,
                    "calibrated_abstained": cal_abs,
                    "confidence": conf,
                    "faithfulness": faith_dict,
                }
            )
            if idx % 10 == 0 or idx == len(samples):
                print(f"  [{var['id']}] {idx}/{len(samples)}", flush=True)

        attr = compute_attribution_metrics(recs, n_bootstrap=2000, seed=42)
        faith = compute_faithfulness_metrics(recs, n_bootstrap=2000, seed=42)
        results.append(
            {
                "id": var["id"],
                "name": var["name"],
                "use_specialized_schemas": var["use_specialized_schemas"],
                "prompt_variant": var["prompt_variant"],
                "first_pass_json_valid_rate": round(valid_first_pass / len(samples), 4),
                "mean_latency_ms": round(float(np.mean(latencies)), 2),
                "median_latency_ms": round(float(np.median(latencies)), 2),
                "attribution": attr,
                "faithfulness": faith,
                "records": recs,
            }
        )
        print(
            f"  => {var['id']}: admissible={attr['physically_admissible_rate']['mean']:.3f}, "
            f"raw_F1={attr['raw_pre_abstention_macro_f1']['mean']:.3f}, "
            f"full_F1={attr['full_coverage_macro_f1']['mean']:.3f}, "
            f"faith={faith['pass_rate']['mean']:.3f}, "
            f"cov={attr['coverage']:.3f}",
            flush=True,
        )

    best = max(
        results,
        key=lambda v: (
            v["attribution"]["full_coverage_macro_f1"]["mean"],
            v["attribution"]["raw_pre_abstention_macro_f1"]["mean"],
            v["attribution"]["physically_admissible_rate"]["mean"],
            v["faithfulness"]["pass_rate"]["mean"],
        ),
    )
    payload = {
        "split": SPLIT,
        "dataset_version": VERSION,
        "sample_count": len(samples),
        "quotas": {
            "CAMERA_MISS_RADAR_CATCH": 12,
            "RADAR_GHOST_CLUTTER": 12,
            "RADAR_MISS_CAMERA_CATCH": 10,
            "CONSISTENT_AGREEMENT": 6,
        },
        "variants": results,
        "selected_variant": {
            "id": best["id"],
            "name": best["name"],
            "use_specialized_schemas": best["use_specialized_schemas"],
            "prompt_variant": best["prompt_variant"],
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_planner_and_rrf_tuning(
    ollama_client: OllamaClient,
    hybrid_ret: HybridRetriever,
    dev_scenes: list[str],
    dev_scene_set: set[str],
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    out_path = OUT_DIR / "retrieval_tuning.json"
    paths = resolve_version_paths(VERSION)
    gt_by_qid = _compute_query_gt_sets(
        paths.eval_db_path, paths.runtime_db_path, queries, version=VERSION, split=SPLIT
    )

    plan_cache_path = OUT_DIR / "dev_planner_cache.json"
    if plan_cache_path.is_file():
        plan_cache = json.loads(plan_cache_path.read_text(encoding="utf-8"))
        print("[dev] Loaded cached dev_planner_cache.json", flush=True)
    else:
        planner = QueryPlanner(
            ollama_client, model=DEFAULT_VLM_MODEL, think=DEFAULT_VLM_THINK, use_llm=True
        )
        plan_cache = {}
        print(f"[dev] Planning all {len(queries)} queries with {DEFAULT_VLM_MODEL}...", flush=True)
        for idx, q in enumerate(queries, start=1):
            qid = str(q["query_id"])
            t0 = time.perf_counter()
            qp = planner.plan(
                str(q["query_text"]),
                dataset_version=VERSION,
                allowed_scene_tokens=dev_scenes,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            plan_cache[qid] = {"planner_ms": ms, "plan": qp.model_dump()}
            if idx % 20 == 0 or idx == len(queries):
                print(f"  [planner] {idx}/{len(queries)}", flush=True)
        plan_cache_path.write_text(json.dumps(plan_cache, indent=2), encoding="utf-8")

    # Log planner abstention sanity on dev.
    from sotif_mine.agent.schemas import QueryPlan

    planner_abs = []
    for q in queries:
        qid = str(q["query_id"])
        qp = QueryPlan.model_validate(plan_cache[qid]["plan"])
        planner_abs.append(
            {
                "query_id": qid,
                "regime": q["regime"],
                "expected_abstain": q["expected_abstain"],
                "planner_abstained": qp.query_intent == "unanswerable_or_out_of_corpus",
                "conflict_types": qp.telemetry_filter.conflict_types,
                "require_telemetry_match": qp.require_telemetry_match,
                "visual_query": qp.visual_query,
            }
        )

    ans_queries = [q for q in queries if not q["expected_abstain"]]
    grid = [
        {
            "rrf_k": 60,
            "weight_frame_visual": 1.0,
            "weight_roi_visual": 0.75,
            "weight_telemetry_sql": 1.25,
        },
        {
            "rrf_k": 60,
            "weight_frame_visual": 1.0,
            "weight_roi_visual": 0.50,
            "weight_telemetry_sql": 1.50,
        },
        {
            "rrf_k": 60,
            "weight_frame_visual": 1.0,
            "weight_roi_visual": 1.00,
            "weight_telemetry_sql": 1.50,
        },
        {
            "rrf_k": 60,
            "weight_frame_visual": 1.2,
            "weight_roi_visual": 0.60,
            "weight_telemetry_sql": 1.00,
        },
        {
            "rrf_k": 30,
            "weight_frame_visual": 1.0,
            "weight_roi_visual": 0.75,
            "weight_telemetry_sql": 1.25,
        },
        {
            "rrf_k": 30,
            "weight_frame_visual": 1.0,
            "weight_roi_visual": 0.50,
            "weight_telemetry_sql": 1.75,
        },
    ]

    # Precompute component ranked lists once per query so grid search is near-instant.
    print(
        "[dev] Precomputing component ranked lists (frame, ROI, SQL) for 60 dev queries...",
        flush=True,
    )
    pool_k = 100
    precomp: dict[str, dict[str, Any]] = {}
    for q in ans_queries:
        qid = str(q["query_id"])
        qp = QueryPlan.model_validate(plan_cache[qid]["plan"])
        if qp.query_intent == "unanswerable_or_out_of_corpus":
            precomp[qid] = {"frame": [], "roi": [], "sql": [], "req_sql": False, "abstained": True}
            continue
        tf = qp.telemetry_filter.model_copy(update={"allowed_scene_tokens": dev_scenes})
        f_hits: list[Any] = []
        r_hits: list[Any] = []
        if qp.visual_query and qp.visual_query.strip():
            f_hits = hybrid_ret.visual.search_frames(
                qp.visual_query.strip(),
                top_k=pool_k,
                dataset_version=VERSION,
                channels=tf.channels,
                allowed_scene_tokens=dev_scenes,
            )
            r_hits = hybrid_ret.visual.search_rois(
                qp.visual_query.strip(),
                top_k=pool_k,
                dataset_version=VERSION,
                channels=tf.channels,
                conflict_types=tf.conflict_types,
                allowed_scene_tokens=dev_scenes,
                deduplicate_frames=True,
            )
        has_sql = tf.has_any_constraints()
        s_hits: list[Any] = []
        if has_sql or not (qp.visual_query and qp.visual_query.strip()):
            sql_lim = max(pool_k, 10000) if (qp.require_telemetry_match and has_sql) else pool_k
            s_hits = hybrid_ret.sql.search(tf, top_k=sql_lim)
        for lst in (f_hits, r_hits, s_hits):
            for h in lst:
                assert h.scene_token in dev_scene_set, (
                    f"Leakage in dev RRF precomp: {h.scene_token}"
                )
        precomp[qid] = {
            "frame": f_hits,
            "roi": r_hits,
            "sql": s_hits,
            "req_sql": bool(qp.require_telemetry_match and has_sql),
            "abstained": False,
        }

    from sotif_mine.retrieval.hybrid import fuse_reciprocal_rank

    grid_results: list[dict[str, Any]] = []
    for cfg_d in grid:
        qrecs: list[dict[str, Any]] = []
        weights = {
            "visual_frame": cfg_d["weight_frame_visual"],
            "visual_roi": cfg_d["weight_roi_visual"],
            "sql_telemetry": cfg_d["weight_telemetry_sql"],
        }
        for q in ans_queries:
            qid = str(q["query_id"])
            pc = precomp[qid]
            if pc["abstained"]:
                ret_toks: list[str] = []
            else:
                ranked = {
                    "visual_frame": pc["frame"],
                    "visual_roi": pc["roi"],
                    "sql_telemetry": pc["sql"],
                }
                allowed_toks = {h.sample_data_token for h in pc["sql"]} if pc["req_sql"] else None
                fused = fuse_reciprocal_rank(
                    ranked, weights, rrf_k=int(cfg_d["rrf_k"]), allowed_tokens=allowed_toks
                )[:20]
                ret_toks = [tok for tok, _, _, _ in fused]
            qrecs.append(
                {
                    "query_id": qid,
                    "regime": q["regime"],
                    "expected_abstain": False,
                    "retrieval": compute_query_retrieval_metrics(
                        ret_toks, gt_by_qid[qid], ks=(5, 10, 20)
                    ),
                }
            )
        agg = aggregate_retrieval_metrics(qrecs, n_bootstrap=500, seed=42)
        cm_map = agg["per_regime"]["cross_modal_conflict"]["ap@20"]["mean"]
        ov_map = agg["overall"]["ap@20"]["mean"]
        ov_r10 = agg["overall"]["recall@10"]["mean"]
        grid_results.append(
            {
                "config": cfg_d,
                "overall_recall@10": ov_r10,
                "overall_mrr@20": agg["overall"]["mrr@20"]["mean"],
                "overall_ap@20": ov_map,
                "cross_modal_ap@20": cm_map,
                "cross_modal_recall@10": agg["per_regime"]["cross_modal_conflict"]["recall@10"][
                    "mean"
                ],
                "kinematic_ap@20": agg["per_regime"]["kinematic_radar"]["ap@20"]["mean"],
                "visual_ap@20": agg["per_regime"]["visual_semantic"]["ap@20"]["mean"],
            }
        )
        print(
            f"  [rrf] k={cfg_d['rrf_k']} w=({cfg_d['weight_frame_visual']},"
            f"{cfg_d['weight_roi_visual']},{cfg_d['weight_telemetry_sql']}) "
            f"=> ov_r10={ov_r10:.4f} ov_map={ov_map:.4f} cm_map={cm_map:.4f}",
            flush=True,
        )

    best_rrf = max(
        grid_results,
        key=lambda r: (r["overall_ap@20"], r["cross_modal_ap@20"], r["overall_recall@10"]),
    )
    payload = {
        "split": SPLIT,
        "dataset_version": VERSION,
        "planner_summary": {
            "total": len(planner_abs),
            "answerable_falsely_abstained": sum(
                1 for r in planner_abs if not r["expected_abstain"] and r["planner_abstained"]
            ),
            "abstention_caught_by_planner": sum(
                1 for r in planner_abs if r["expected_abstain"] and r["planner_abstained"]
            ),
            "per_query": planner_abs,
        },
        "rrf_grid": grid_results,
        "selected_rrf": best_rrf["config"],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_abstention_and_rule_calibration(
    hybrid_ret: HybridRetriever,
    dev_scenes: list[str],
    queries: list[dict[str, Any]],
    schema_ablation: dict[str, Any],
) -> dict[str, Any]:
    out_path = OUT_DIR / "abstention_tuning.json"
    paths = resolve_version_paths(VERSION)

    # 1) Measure top SigLIP2 visual_frame cosine similarities on dev: vis_01..20 vs abs_01..10.
    vis_sims: list[dict[str, Any]] = []
    abs_ooc_sims: list[dict[str, Any]] = []
    for q in queries:
        qid = str(q["query_id"])
        if q["regime"] == "visual_semantic" or qid in {f"abs_{i:02d}" for i in range(1, 11)}:
            hits = hybrid_ret.visual.search_frames(
                str(q["query_text"]),
                top_k=1,
                dataset_version=VERSION,
                allowed_scene_tokens=dev_scenes,
            )
            top_sim = hits[0].score if hits else -1.0
            entry = {"query_id": qid, "query_text": q["query_text"], "top_frame_sim": top_sim}
            if q["regime"] == "visual_semantic":
                vis_sims.append(entry)
            else:
                abs_ooc_sims.append(entry)

    vis_vals = [e["top_frame_sim"] for e in vis_sims]
    abs_vals = [e["top_frame_sim"] for e in abs_ooc_sims]
    # Sweep threshold to maximize balanced accuracy on vis_01..20 vs abs_01..10.
    best_sim_thr = 0.09
    best_sim_bal = -1.0
    sim_sweep = []
    for thr in np.linspace(0.05, 0.22, 35):
        vis_keep = float(np.mean([1.0 if v >= thr else 0.0 for v in vis_vals]))
        ooc_abs = float(np.mean([1.0 if v < thr else 0.0 for v in abs_vals]))
        bal = 0.5 * (vis_keep + ooc_abs)
        sim_sweep.append(
            {
                "thr": round(float(thr), 4),
                "vis_keep": round(vis_keep, 4),
                "ooc_abs": round(ooc_abs, 4),
                "bal_acc": round(bal, 4),
            }
        )
        if bal > best_sim_bal:
            best_sim_bal = bal
            best_sim_thr = round(float(thr), 4)

    # 2) Calibrate min_critic_confidence on selected schema ablation records (dev).
    sel_id = schema_ablation["selected_variant"]["id"]
    sel_var = next(v for v in schema_ablation["variants"] if v["id"] == sel_id)
    recs = sel_var["records"]
    conf_sweep = []
    best_conf = 0.55
    best_conf_f1 = -1.0
    for thr in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        sim_recs = []
        for r in recs:
            eff = (
                "ABSTAIN_INSUFFICIENT_EVIDENCE"
                if r["calibrated_abstained"] or float(r["confidence"]) < thr
                else r["raw_label"]
            )
            sim_recs.append({**r, "effective_label": eff})
        attr = compute_attribution_metrics(sim_recs, n_bootstrap=200, seed=42)
        f1_m = attr["full_coverage_macro_f1"]["mean"]
        conf_sweep.append(
            {"min_critic_confidence": thr, "full_macro_f1": f1_m, "coverage": attr["coverage"]}
        )
        if f1_m > best_conf_f1:
            best_conf_f1 = f1_m
            best_conf = thr

    # 3) Calibrate B3 deterministic conflict rule on 80 dev UNMATCHED_RADAR_IN_FRUSTUM conflicts.
    dev_b3_samples = sample_balanced_conflicts(
        paths.eval_db_path,
        paths.runtime_db_path,
        version=VERSION,
        split=SPLIT,
        per_class=40,
        ambiguous_count=0,
        seed=123,
    )
    conn = duckdb.connect(str(paths.runtime_db_path), read_only=True)
    b3_rows = []
    try:
        for s in dev_b3_samples:
            row = conn.execute(
                """
                SELECT valid_point_count, dominant_invalid_state, speed_comp_mps, max_rcs
                FROM projected_conflicts
                WHERE conflict_id = ?;
                """,
                [s["conflict_id"]],
            ).fetchone()
            if row is None:
                continue
            b3_rows.append(
                {
                    **s,
                    "valid_point_count": row[0],
                    "dominant_invalid_state": row[1],
                    "speed_comp_mps": row[2],
                    "max_rcs": row[3],
                }
            )
    finally:
        conn.close()

    b3_sweep = []
    best_b3 = {
        "moving_speed_threshold_mps": 1.0,
        "high_rcs_threshold_dbsm": 5.0,
        "require_valid_point_for_camera_miss": True,
    }
    best_b3_f1 = -1.0
    for spd_t in (0.5, 1.0, 2.0):
        for rcs_t in (0.0, 5.0, 10.0, 15.0):
            rcfg = DeterministicConflictRuleConfig(
                moving_speed_threshold_mps=spd_t,
                high_rcs_threshold_dbsm=rcs_t,
                require_valid_point_for_camera_miss=True,
            )
            preds = []
            for r in b3_rows:
                pl = deterministic_conflict_rule(
                    r["conflict_type"],
                    valid_point_count=r["valid_point_count"],
                    dominant_invalid_state=r["dominant_invalid_state"],
                    speed_comp_mps=r["speed_comp_mps"],
                    max_rcs_dbsm=r["max_rcs"],
                    cfg=rcfg,
                )
                preds.append(
                    {
                        "conflict_type": r["conflict_type"],
                        "oracle_label": r["oracle_label"],
                        "raw_label": pl,
                        "effective_label": pl,
                    }
                )
            f1_m = compute_attribution_metrics(preds, n_bootstrap=100, seed=42)[
                "full_coverage_macro_f1"
            ]["mean"]
            b3_sweep.append({"speed_t": spd_t, "rcs_t": rcs_t, "macro_f1": f1_m})
            if f1_m > best_b3_f1:
                best_b3_f1 = f1_m
                best_b3 = {
                    "moving_speed_threshold_mps": spd_t,
                    "high_rcs_threshold_dbsm": rcs_t,
                    "require_valid_point_for_camera_miss": True,
                }

    payload = {
        "split": SPLIT,
        "visual_sim_stats": {
            "vis_min": round(min(vis_vals), 4),
            "vis_median": round(float(np.median(vis_vals)), 4),
            "abs_ooc_max": round(max(abs_vals), 4),
            "abs_ooc_median": round(float(np.median(abs_vals)), 4),
            "best_threshold": best_sim_thr,
            "best_balanced_acc": round(best_sim_bal, 4),
            "vis_detail": vis_sims,
            "abs_ooc_detail": abs_ooc_sims,
            "sweep_top": sorted(sim_sweep, key=lambda x: -x["bal_acc"])[:5],
        },
        "confidence_sweep": conf_sweep,
        "selected_min_critic_confidence": best_conf,
        "b3_rule_sweep": sorted(b3_sweep, key=lambda x: -x["macro_f1"])[:6],
        "selected_b3_rule": best_b3,
        "selected_b3_dev_macro_f1": round(best_b3_f1, 4),
        "recommended_abstention": {
            "max_reliable_radar_range_m": 50.0,
            "min_visual_luma": 16.0,
            "max_dark_pixel_ratio_with_low_luma": 0.88,
            "low_luma_with_dark_ratio": 18.0,
            "max_glare_ratio": 0.20,
            "min_blur_laplacian": 25.0,
            "min_critic_confidence": best_conf,
            "min_visual_similarity": best_sim_thr,
            "apply_visual_sim_gate_when_no_conflict_filter": True,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[abstention_tuning] sim_thr={best_sim_thr} (bal_acc={best_sim_bal:.3f}), "
        f"conf={best_conf} (f1={best_conf_f1:.3f}), b3_f1={best_b3_f1:.3f} ({best_b3})",
        flush=True,
    )
    return payload


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = resolve_version_paths(VERSION)
    dev_scenes, queries = _load_dev_scenes_and_queries()
    dev_scene_set = set(dev_scenes)

    ollama_client = OllamaClient()
    verifier = DeterministicGeometricVerifier(
        runtime_db_path=paths.runtime_db_path,
        extracted_root=paths.extracted_root,
        output_dir=paths.verifier_cache_dir / "m6_dev_tuning",
        abstention_config=AbstentionConfig(),
    )
    hybrid_ret = HybridRetriever(
        runtime_db_path=paths.runtime_db_path,
        lance_dir=paths.lance_dir,
        rrf_config=RRFConfig(),
    )

    try:
        schema_res = run_schema_ablation(ollama_client, verifier, dev_scene_set)
        ret_res = run_planner_and_rrf_tuning(
            ollama_client, hybrid_ret, dev_scenes, dev_scene_set, queries
        )
        abs_res = run_abstention_and_rule_calibration(hybrid_ret, dev_scenes, queries, schema_res)
    finally:
        ollama_client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
        running = ollama_client.list_running()
        print(f"[dev] Ollama unloaded; running models count={len(running)}", flush=True)

    summary = {
        "selected_schema_variant": schema_res["selected_variant"],
        "selected_rrf": ret_res["selected_rrf"],
        "planner_summary": {
            k: v for k, v in ret_res["planner_summary"].items() if k != "per_query"
        },
        "recommended_abstention": abs_res["recommended_abstention"],
        "selected_b3_rule": abs_res["selected_b3_rule"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
