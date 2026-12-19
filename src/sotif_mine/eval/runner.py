"""Controlled Module A evaluation runner for B1/B2/B3/S4 ablations (M6)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb
import lancedb
import psutil
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field

from sotif_mine.agent import (
    GROUNDED_CRITIC_REFINED_PROMPT,
    GROUNDED_CRITIC_SYSTEM_PROMPT,
    AbstentionConfig,
    AgenticTriagePipeline,
    DeterministicGeometricVerifier,
    OllamaClient,
    QueryPlanner,
    VlmCritic,
    apply_calibrated_abstention,
)
from sotif_mine.config import PROJECT_ROOT, resolve_version_paths
from sotif_mine.eval.faithfulness import score_faithfulness
from sotif_mine.eval.metrics import (
    CANONICAL_ORACLE_LABELS,
    aggregate_retrieval_metrics,
    compute_abstention_metrics,
    compute_attribution_metrics,
    compute_faithfulness_metrics,
    compute_latency_metrics,
    compute_query_retrieval_metrics,
    paired_bootstrap_delta,
)
from sotif_mine.eval.plots import generate_eval_plots
from sotif_mine.retrieval import (
    HybridRetriever,
    RRFConfig,
    TelemetryFilter,
)

SystemName = Literal["B1", "B2", "B3", "S4"]
ALL_SYSTEMS: tuple[SystemName, ...] = ("B1", "B2", "B3", "S4")


class VlmEvalConfig(BaseModel):
    """VLM critic & planner settings for reproducible evaluation."""

    model_config = ConfigDict(extra="forbid")

    model: str = "qwen2.5vl:7b"
    think: bool | None = None
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 4096
    num_predict: int = 1024
    keep_alive: str | int = "5m"
    use_specialized_schemas: bool = True
    critic_prompt_variant: Literal["m4", "refined"] = "refined"


class FaithfulnessTolConfig(BaseModel):
    """Tolerances for deterministic numeric/spatial faithfulness checks."""

    model_config = ConfigDict(extra="forbid")

    range_tol_m: float = 0.2
    velocity_tol_mps: float = 0.2
    rcs_tol_dbsm: float = 0.5
    pixel_tol_px: float = 5.0


class DeterministicConflictRuleConfig(BaseModel):
    """Heuristic conflict attribution rule for non-agentic B2/B3 baselines."""

    model_config = ConfigDict(extra="forbid")

    moving_speed_threshold_mps: float = 1.0
    high_rcs_threshold_dbsm: float = 5.0
    require_valid_point_for_camera_miss: bool = True


class EvalRunParams(BaseModel):
    """Evaluation budget, bootstrap, and balanced diagnostic parameters."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = 20
    verify_top_n: int = 3
    n_bootstrap: int = 2000
    bootstrap_seed: int = 42
    balanced_diag_per_class: int = 15
    balanced_diag_ambiguous: int = 15
    balanced_diag_seed: int = 42


class EvalConfig(BaseModel):
    """Full YAML evaluation configuration (frozen before running Held-Out test)."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str = "v1.0-trainval"
    vlm: VlmEvalConfig = Field(default_factory=VlmEvalConfig)
    rrf: RRFConfig = Field(default_factory=RRFConfig)
    abstention: AbstentionConfig = Field(default_factory=AbstentionConfig)
    faithfulness_tolerances: FaithfulnessTolConfig = Field(default_factory=FaithfulnessTolConfig)
    b3_deterministic_rule: DeterministicConflictRuleConfig = Field(
        default_factory=DeterministicConflictRuleConfig
    )
    eval: EvalRunParams = Field(default_factory=EvalRunParams)


def load_eval_config(config_path: Path) -> EvalConfig:
    """Load and strictly validate a YAML `EvalConfig`."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}")
    return EvalConfig.model_validate(raw)


def compute_file_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_sha() -> str:
    """Return current HEAD git SHA (or 'unknown')."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def collect_hardware_specs() -> dict[str, Any]:
    """Collect host CPU/RAM/GPU/library versions for reproducibility manifests."""
    cuda_ok = torch.cuda.is_available()
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "cuda_available": cuda_ok,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "gpu_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda_ok
            else 0.0
        ),
        "torch": torch.__version__,
        "duckdb": duckdb.__version__,
        "lancedb": getattr(lancedb, "__version__", "unknown"),
    }


def deterministic_conflict_rule(
    conflict_type: str,
    *,
    valid_point_count: int | None,
    dominant_invalid_state: int | None,
    speed_comp_mps: float | None,
    max_rcs_dbsm: float | None,
    cfg: DeterministicConflictRuleConfig,
) -> str:
    """Heuristic non-VLM attribution rule used by B2 and B3 baselines."""
    if conflict_type == "CROSS_MODAL_MATCH":
        return "CONSISTENT_AGREEMENT"
    if conflict_type == "UNMATCHED_CAMERA_DETECTION":
        return "RADAR_MISS_CAMERA_CATCH"
    # UNMATCHED_RADAR_IN_FRUSTUM
    vpts = int(valid_point_count or 0)
    inv = int(dominant_invalid_state) if dominant_invalid_state is not None else -1
    spd = abs(float(speed_comp_mps or 0.0))
    rcs = float(max_rcs_dbsm) if max_rcs_dbsm is not None else -99.0
    valid_ok = (vpts > 0 and inv == 0) if cfg.require_valid_point_for_camera_miss else True
    if valid_ok and (spd >= cfg.moving_speed_threshold_mps or rcs >= cfg.high_rcs_threshold_dbsm):
        return "CAMERA_MISS_RADAR_CATCH"
    return "RADAR_GHOST_CLUTTER"


def _load_split_tokens(splits_path: Path, split: str) -> list[str]:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    key = f"{split}_scene_tokens"
    if key not in splits:
        raise KeyError(f"Split key {key!r} missing in {splits_path}")
    tokens = [str(t) for t in splits[key]]
    if not tokens:
        raise ValueError(f"Split {split!r} has zero scenes in {splits_path}")
    return tokens


def _assert_hits_within_split(
    hits: list[Any],
    active_split_set: set[str],
    *,
    system: str,
    query_id: str,
) -> None:
    for h in hits:
        if h.scene_token not in active_split_set:
            raise RuntimeError(
                f"SPLIT LEAKAGE DETECTED in {system} query={query_id}: "
                f"scene_token={h.scene_token} not in active split!"
            )


def _compute_query_gt_sets(
    eval_db_path: Path,
    runtime_db_path: Path,
    queries: list[dict[str, Any]],
    *,
    version: str,
    split: str,
) -> dict[str, set[str]]:
    """Execute each query's deterministic `oracle_sql_template` against eval+attached runtime."""
    gt_by_qid: dict[str, set[str]] = {}
    conn = duckdb.connect(str(eval_db_path), read_only=True)
    try:
        conn.execute(f"ATTACH '{runtime_db_path.as_posix()}' AS rt (READ_ONLY);")
        for q in queries:
            sql = str(q["oracle_sql_template"]).format(version=version, split=split)
            rows = conn.execute(sql).fetchall()
            gt_by_qid[str(q["query_id"])] = {str(r[0]) for r in rows}
    finally:
        conn.close()
    return gt_by_qid


def _fetch_oracle_labels(
    eval_db_path: Path,
    conflict_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Fetch isolated `eval_conflict_oracle` rows for scoring ONLY."""
    unique_ids = list(dict.fromkeys(cid for cid in conflict_ids if cid))
    if not unique_ids:
        return {}
    out: dict[str, dict[str, Any]] = {}
    conn = duckdb.connect(str(eval_db_path), read_only=True)
    try:
        # Chunk IN clauses for DuckDB ergonomics.
        for start in range(0, len(unique_ids), 500):
            chunk = unique_ids[start : start + 500]
            ph = ", ".join(["?"] * len(chunk))
            rows = conn.execute(
                f"""
                SELECT conflict_id, runtime_conflict_type, oracle_label, oracle_reason,
                       gt_canonical_class, is_exclusion_mask, gt_visibility_level
                FROM eval_conflict_oracle
                WHERE conflict_id IN ({ph});
                """,
                chunk,
            ).fetchall()
            for r in rows:
                out[str(r[0])] = {
                    "conflict_id": str(r[0]),
                    "runtime_conflict_type": str(r[1]),
                    "oracle_label": str(r[2]),
                    "oracle_reason": str(r[3]),
                    "gt_canonical_class": r[4],
                    "is_exclusion_mask": bool(r[5]),
                    "gt_visibility_level": int(r[6]) if r[6] is not None else None,
                }
    finally:
        conn.close()
    return out


def sample_balanced_conflicts(
    eval_db_path: Path,
    runtime_db_path: Path,
    *,
    version: str,
    split: str,
    per_class: int = 15,
    ambiguous_count: int = 15,
    seed: int = 42,
    max_reliable_range_m: float = 50.0,
) -> list[dict[str, Any]]:
    """Sample deterministic balanced conflict set strictly from `split` scenes."""
    conn = duckdb.connect(str(eval_db_path), read_only=True)
    try:
        conn.execute(f"ATTACH '{runtime_db_path.as_posix()}' AS rt (READ_ONLY);")
        samples: list[dict[str, Any]] = []
        used_frames: set[str] = set()

        def _draw(label: str, limit: int, *, require_in_range: bool) -> None:
            if limit <= 0:
                return
            range_cond = (
                f"(pc.range_m IS NULL OR pc.range_m <= {float(max_reliable_range_m)})"
                if require_in_range
                else "TRUE"
            )
            # Deterministic hash order using seed for reproducible sampling.
            rows = conn.execute(
                f"""
                SELECT
                    eo.conflict_id,
                    eo.sample_data_token,
                    eo.scene_token,
                    eo.runtime_conflict_type,
                    eo.oracle_label,
                    eo.oracle_reason,
                    eo.gt_canonical_class,
                    pc.range_m,
                    cf.mean_luma
                FROM eval_conflict_oracle eo
                JOIN eval_scenes es
                  ON es.scene_token = eo.scene_token AND es.dataset_version = eo.dataset_version
                JOIN rt.projected_conflicts pc
                  ON pc.conflict_id = eo.conflict_id AND pc.dataset_version = eo.dataset_version
                JOIN rt.camera_frames cf
                  ON cf.sample_data_token = eo.sample_data_token
                WHERE eo.dataset_version = ?
                  AND es.split = ?
                  AND eo.oracle_label = ?
                  AND {range_cond}
                ORDER BY md5(eo.conflict_id || ':' || ?)
                LIMIT ?;
                """,
                [version, split, label, str(seed), max(limit * 8, 200)],
            ).fetchall()
            picked = 0
            for r in rows:
                sd_tok = str(r[1])
                if sd_tok in used_frames:
                    continue
                used_frames.add(sd_tok)
                samples.append(
                    {
                        "conflict_id": str(r[0]),
                        "sample_data_token": sd_tok,
                        "scene_token": str(r[2]),
                        "conflict_type": str(r[3]),
                        "oracle_label": str(r[4]),
                        "oracle_reason": str(r[5]),
                        "gt_canonical_class": r[6],
                        "range_m": float(r[7]) if r[7] is not None else None,
                        "mean_luma": float(r[8]),
                    }
                )
                picked += 1
                if picked >= limit:
                    break

        for lbl in CANONICAL_ORACLE_LABELS:
            _draw(lbl, per_class, require_in_range=True)
        _draw("AMBIGUOUS_HEAVY_OCCLUSION", ambiguous_count, require_in_range=False)
        return samples
    finally:
        conn.close()


def _load_resumed_jsonl(path: Path, expected_sha: str) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("config_sha256") != expected_sha:
            raise ValueError(
                f"Resume mismatch in {path}: found config_sha256={obj.get('config_sha256')}, "
                f"expected {expected_sha}. Pass --no-resume or use a new --exp-id."
            )
        key = str(obj.get("query_id") or obj.get("conflict_id"))
        records[key] = obj
    return records


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _get_critic_prompt(variant: str) -> str:
    return (
        GROUNDED_CRITIC_REFINED_PROMPT
        if variant == "refined"
        else GROUNDED_CRITIC_SYSTEM_PROMPT
    )


def _sample_vram_peak(client: OllamaClient, current_peak: float) -> float:
    val = client.sample_gpu_vram_mb()
    if val is None:
        return current_peak
    return max(current_peak, float(val))


def run_eval(
    *,
    split: Literal["dev", "test"],
    config_path: Path,
    version: str = "v1.0-trainval",
    exp_id: str | None = None,
    systems: tuple[SystemName, ...] = ALL_SYSTEMS,
    skip_balanced_diag: bool = False,
    resume: bool = True,
    dev_schema_ablation_path: Path | None = None,
) -> dict[str, Any]:
    """Execute controlled Module A evaluation across `systems` on `split`."""
    if split not in ("dev", "test"):
        raise ValueError(f"Unsupported split {split!r}; expected 'dev' or 'test'.")

    cfg = load_eval_config(config_path)
    config_sha256 = compute_file_sha256(config_path)
    paths = resolve_version_paths(version)

    splits_path = paths.eval_dir / "splits.json"
    queries_path = paths.eval_dir / "benchmark_queries.json"
    active_split_scenes = _load_split_tokens(splits_path, split)
    active_split_set = set(active_split_scenes)

    queries_payload = json.loads(queries_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = list(queries_payload["queries"])

    resolved_exp_id = exp_id or f"m6_{split}_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    exp_dir = PROJECT_ROOT / "experiments" / resolved_exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        for f in exp_dir.glob("*.jsonl"):
            f.unlink()

    # Freeze Audit: persist config SHA-256 + copy BEFORE executing a single query.
    frozen_copy_path = exp_dir / "frozen_config.yaml"
    shutil.copy2(config_path, frozen_copy_path)
    manifest = {
        "exp_id": resolved_exp_id,
        "split": split,
        "dataset_version": version,
        "active_split_scene_count": len(active_split_scenes),
        "config_path": str(config_path.resolve()),
        "frozen_config_copy": str(frozen_copy_path.resolve()),
        "config_sha256": config_sha256,
        "git_sha": get_git_sha(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hardware": collect_hardware_specs(),
        "systems": list(systems),
        "query_count": len(queries),
    }
    (exp_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Precompute isolated deterministic GT frame sets for all 80 queries.
    gt_by_qid = _compute_query_gt_sets(
        paths.eval_db_path,
        paths.runtime_db_path,
        queries,
        version=version,
        split=split,
    )

    ollama_client = OllamaClient()
    peak_nvidia_vram_mb = _sample_vram_peak(ollama_client, 0.0)
    ollama_unloaded_ok = False
    post_unload_nvidia_vram_mb: float | None = None
    t_run_start = time.perf_counter()

    # Shared CPU-only SigLIP2 text encoder across B1, B3, S4 (0 MB CUDA VRAM).
    hybrid_ret = HybridRetriever(
        runtime_db_path=paths.runtime_db_path,
        lance_dir=paths.lance_dir,
        rrf_config=cfg.rrf,
    )
    visual_ret = hybrid_ret.visual
    sql_ret = hybrid_ret.sql

    verifier = DeterministicGeometricVerifier(
        runtime_db_path=paths.runtime_db_path,
        extracted_root=paths.extracted_root,
        output_dir=paths.verifier_cache_dir / resolved_exp_id,
        abstention_config=cfg.abstention,
    )
    planner = QueryPlanner(
        ollama_client,
        model=cfg.vlm.model,
        think=cfg.vlm.think,
        use_llm=True,
    )
    grounded_critic = VlmCritic(
        ollama_client,
        model=cfg.vlm.model,
        think=cfg.vlm.think,
        grounded=True,
        use_specialized_schemas=cfg.vlm.use_specialized_schemas,
        system_prompt_override=_get_critic_prompt(cfg.vlm.critic_prompt_variant),
        num_ctx=cfg.vlm.num_ctx,
        num_predict=cfg.vlm.num_predict,
    )
    ungrounded_critic = VlmCritic(
        ollama_client,
        model=cfg.vlm.model,
        think=cfg.vlm.think,
        grounded=False,
        use_specialized_schemas=False,
        num_ctx=cfg.vlm.num_ctx,
        num_predict=cfg.vlm.num_predict,
    )
    s4_pipeline = AgenticTriagePipeline(
        runtime_db_path=paths.runtime_db_path,
        lance_dir=paths.lance_dir,
        extracted_root=paths.extracted_root,
        verifier_cache_dir=paths.verifier_cache_dir / resolved_exp_id,
        model=cfg.vlm.model,
        think=cfg.vlm.think,
        abstention_config=cfg.abstention,
        rrf_config=cfg.rrf,
        retriever=hybrid_ret,
        planner=planner,
        verifier=verifier,
        critic=grounded_critic,
    )

    f_tols = cfg.faithfulness_tolerances
    top_k = cfg.eval.top_k
    verify_top_n = cfg.eval.verify_top_n
    b3_rule = cfg.b3_deterministic_rule

    per_system_records: dict[str, list[dict[str, Any]]] = {}
    per_system_diag: dict[str, list[dict[str, Any]]] = {}
    leakage_violations: dict[str, int] = {s: 0 for s in systems}

    try:
        # ------------------------------------------------------------------
        # Stage A: Precompute QueryPlanner outputs once for B2 & S4 parity
        # (ensures identical planner decomposition, zero duplicate LLM calls)
        # ------------------------------------------------------------------
        plans_path = exp_dir / "planner_cache.jsonl"
        plan_cache = _load_resumed_jsonl(plans_path, config_sha256) if resume else {}
        if "B2" in systems or "S4" in systems:
            for q in queries:
                qid = str(q["query_id"])
                if qid in plan_cache:
                    continue
                t0 = time.perf_counter()
                qplan = planner.plan(
                    str(q["query_text"]),
                    dataset_version=version,
                    allowed_scene_tokens=active_split_scenes,
                )
                p_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                peak_nvidia_vram_mb = _sample_vram_peak(ollama_client, peak_nvidia_vram_mb)
                rec = {
                    "config_sha256": config_sha256,
                    "query_id": qid,
                    "planner_ms": p_ms,
                    "plan": qplan.model_dump(),
                }
                plan_cache[qid] = rec
                _append_jsonl(plans_path, rec)

        # ------------------------------------------------------------------
        # Stage B: Evaluate each requested ablation system over all 80 queries
        # ------------------------------------------------------------------
        for sys_name in systems:
            pred_path = exp_dir / f"predictions_{sys_name}.jsonl"
            existing = _load_resumed_jsonl(pred_path, config_sha256) if resume else {}
            records: list[dict[str, Any]] = []

            for idx, q in enumerate(queries, start=1):
                qid = str(q["query_id"])
                if qid in existing:
                    records.append(existing[qid])
                    continue

                qtext = str(q["query_text"])
                regime = str(q["regime"])
                exp_abs = bool(q["expected_abstain"])
                exp_reasons = list(q.get("expected_abstention_reasons") or [])
                gt_tokens = gt_by_qid[qid]

                t_start = time.perf_counter()
                stage_ms: dict[str, float] = {}
                hits: list[Any] = []
                cand_entries: list[dict[str, Any]] = []
                abstained = False
                abstention_reason = "NONE"
                observed_reasons: list[str] = []

                if sys_name == "B1":
                    t_r0 = time.perf_counter()
                    hits = visual_ret.search_frames(
                        qtext,
                        top_k=top_k,
                        dataset_version=version,
                        allowed_scene_tokens=active_split_scenes,
                    )
                    stage_ms["retrieval_ms"] = round((time.perf_counter() - t_r0) * 1000.0, 2)
                    _assert_hits_within_split(
                        hits, active_split_set, system=sys_name, query_id=qid
                    )
                    if not hits:
                        abstained = True
                        abstention_reason = "OUT_OF_CORPUS_OR_NO_EVIDENCE"
                        observed_reasons = [abstention_reason]
                    else:
                        v_ms = 0.0
                        c_ms = 0.0
                        for hit in hits[: max(1, verify_top_n * 2)]:
                            if len(cand_entries) >= verify_top_n:
                                break
                            tv0 = time.perf_counter()
                            try:
                                pkt = verifier.verify(
                                    hit.sample_data_token,
                                    target_conflict_id=hit.top_conflict_id,
                                    render_images=False,
                                )
                            except ValueError:
                                continue
                            v_ms += (time.perf_counter() - tv0) * 1000.0
                            assessment, critic_ms = ungrounded_critic.assess(
                                pkt, user_query=qtext, keep_alive=cfg.vlm.keep_alive
                            )
                            c_ms += critic_ms
                            peak_nvidia_vram_mb = _sample_vram_peak(
                                ollama_client, peak_nvidia_vram_mb
                            )
                            faith = score_faithfulness(
                                assessment,
                                pkt,
                                range_tol_m=f_tols.range_tol_m,
                                velocity_tol_mps=f_tols.velocity_tol_mps,
                                rcs_tol_dbsm=f_tols.rcs_tol_dbsm,
                                pixel_tol_px=f_tols.pixel_tol_px,
                            )
                            cand_entries.append(
                                {
                                    "rank": len(cand_entries) + 1,
                                    "sample_data_token": hit.sample_data_token,
                                    "scene_token": hit.scene_token,
                                    "conflict_id": pkt.target_conflict.conflict_id,
                                    "conflict_type": pkt.target_conflict.conflict_type,
                                    "raw_label": assessment.attribution_label,
                                    "effective_label": assessment.attribution_label,
                                    "calibrated_abstained": assessment.abstained,
                                    "calibrated_abstention_reasons": (
                                        [assessment.abstention_reason]
                                        if assessment.abstention_reason != "NONE"
                                        else []
                                    ),
                                    "confidence": assessment.confidence,
                                    "cited_telemetry": assessment.cited_telemetry.model_dump(),
                                    "faithfulness": faith.model_dump(),
                                }
                            )
                        stage_ms["verifier_ms"] = round(v_ms, 2)
                        stage_ms["critic_ms"] = round(c_ms, 2)
                        if cand_entries and all(c["calibrated_abstained"] for c in cand_entries):
                            abstained = True
                            abstention_reason = (
                                cand_entries[0]["calibrated_abstention_reasons"][0]
                                if cand_entries[0]["calibrated_abstention_reasons"]
                                else "HEAVY_OCCLUSION_OR_AMBIGUOUS"
                            )
                            observed_reasons = [abstention_reason]

                elif sys_name == "B2":
                    cached = plan_cache[qid]
                    from sotif_mine.agent.schemas import QueryPlan

                    qplan = QueryPlan.model_validate(cached["plan"])
                    stage_ms["planner_ms"] = float(cached["planner_ms"])
                    if qplan.query_intent == "unanswerable_or_out_of_corpus":
                        abstained = True
                        abstention_reason = "OUT_OF_CORPUS_OR_NO_EVIDENCE"
                        observed_reasons = [abstention_reason]
                    else:
                        tf = qplan.telemetry_filter.model_copy(
                            update={"allowed_scene_tokens": active_split_scenes}
                        )
                        t_r0 = time.perf_counter()
                        hits = sql_ret.search(tf, top_k=top_k)
                        stage_ms["retrieval_ms"] = round((time.perf_counter() - t_r0) * 1000.0, 2)
                        _assert_hits_within_split(
                            hits, active_split_set, system=sys_name, query_id=qid
                        )
                        if not hits:
                            abstained = True
                            abstention_reason = "OUT_OF_CORPUS_OR_NO_EVIDENCE"
                            observed_reasons = [abstention_reason]
                        else:
                            for hit in hits[:verify_top_n]:
                                if not hit.top_conflict_id or not hit.top_conflict_type:
                                    continue
                                tel = hit.telemetry
                                pred_lbl = deterministic_conflict_rule(
                                    hit.top_conflict_type,
                                    valid_point_count=tel.get("valid_point_count"),
                                    dominant_invalid_state=tel.get("dominant_invalid_state"),
                                    speed_comp_mps=tel.get("speed_comp_mps"),
                                    max_rcs_dbsm=tel.get("max_rcs"),
                                    cfg=b3_rule,
                                )
                                cand_entries.append(
                                    {
                                        "rank": len(cand_entries) + 1,
                                        "sample_data_token": hit.sample_data_token,
                                        "scene_token": hit.scene_token,
                                        "conflict_id": hit.top_conflict_id,
                                        "conflict_type": hit.top_conflict_type,
                                        "raw_label": pred_lbl,
                                        "effective_label": pred_lbl,
                                        "calibrated_abstained": False,
                                        "calibrated_abstention_reasons": [],
                                        "confidence": 1.0,
                                        "cited_telemetry": None,
                                        "faithfulness": None,
                                    }
                                )

                elif sys_name == "B3":
                    t_r0 = time.perf_counter()
                    b3_rrf = cfg.rrf.model_copy(
                        update={"require_telemetry_match": False, "force_sql": True}
                    )
                    hits = hybrid_ret.search(
                        visual_query=qtext,
                        telemetry_filter=TelemetryFilter(
                            dataset_version=version,
                            allowed_scene_tokens=active_split_scenes,
                        ),
                        top_k=top_k,
                        rrf_config=b3_rrf,
                    )
                    stage_ms["retrieval_ms"] = round((time.perf_counter() - t_r0) * 1000.0, 2)
                    _assert_hits_within_split(
                        hits, active_split_set, system=sys_name, query_id=qid
                    )
                    if not hits:
                        abstained = True
                        abstention_reason = "OUT_OF_CORPUS_OR_NO_EVIDENCE"
                        observed_reasons = [abstention_reason]
                    else:
                        for hit in hits[:verify_top_n]:
                            if not hit.top_conflict_id or not hit.top_conflict_type:
                                continue
                            tel = hit.telemetry
                            pred_lbl = deterministic_conflict_rule(
                                hit.top_conflict_type,
                                valid_point_count=tel.get("valid_point_count"),
                                dominant_invalid_state=tel.get("dominant_invalid_state"),
                                speed_comp_mps=tel.get("speed_comp_mps"),
                                max_rcs_dbsm=tel.get("max_rcs"),
                                cfg=b3_rule,
                            )
                            cand_entries.append(
                                {
                                    "rank": len(cand_entries) + 1,
                                    "sample_data_token": hit.sample_data_token,
                                    "scene_token": hit.scene_token,
                                    "conflict_id": hit.top_conflict_id,
                                    "conflict_type": hit.top_conflict_type,
                                    "raw_label": pred_lbl,
                                    "effective_label": pred_lbl,
                                    "calibrated_abstained": False,
                                    "calibrated_abstention_reasons": [],
                                    "confidence": 1.0,
                                    "cited_telemetry": None,
                                    "faithfulness": None,
                                }
                            )

                elif sys_name == "S4":
                    # Inject cached QueryPlan deterministically to share exact B2/S4 plan.
                    cached = plan_cache[qid]
                    from sotif_mine.agent.schemas import QueryPlan

                    cached_plan = QueryPlan.model_validate(cached["plan"])

                    class _CachedPlanner:
                        def __init__(self, plan_obj: QueryPlan) -> None:
                            self._plan_obj = plan_obj

                        def plan(
                            self,
                            _q: str,
                            *,
                            dataset_version: str = version,
                            allowed_scene_tokens: list[str] | None = None,
                        ) -> QueryPlan:
                            _ = dataset_version
                            return self._plan_obj.model_copy(
                                update={
                                    "telemetry_filter": self._plan_obj.telemetry_filter.model_copy(
                                        update={"allowed_scene_tokens": allowed_scene_tokens}
                                    )
                                }
                            )

                    s4_pipeline.planner = _CachedPlanner(cached_plan)  # type: ignore[assignment]
                    resp = s4_pipeline.run(
                        qtext,
                        dataset_version=version,
                        allowed_scene_tokens=active_split_scenes,
                        top_k=top_k,
                        verify_top_n=verify_top_n,
                        keep_alive=cfg.vlm.keep_alive,
                    )
                    peak_nvidia_vram_mb = _sample_vram_peak(ollama_client, peak_nvidia_vram_mb)
                    hits = resp.retrieval_hits
                    _assert_hits_within_split(
                        hits, active_split_set, system=sys_name, query_id=qid
                    )
                    stage_ms = dict(resp.stage_latencies_ms)
                    stage_ms["planner_ms"] = float(cached["planner_ms"])
                    abstained = resp.abstained
                    abstention_reason = resp.abstention_reason
                    reason_set: set[str] = set()
                    if abstention_reason != "NONE":
                        reason_set.add(abstention_reason)
                    for cand in resp.candidates:
                        for rr in cand.calibrated_abstention_reasons:
                            reason_set.add(rr)
                        faith = score_faithfulness(
                            cand.critic,
                            cand.verification,
                            range_tol_m=f_tols.range_tol_m,
                            velocity_tol_mps=f_tols.velocity_tol_mps,
                            rcs_tol_dbsm=f_tols.rcs_tol_dbsm,
                            pixel_tol_px=f_tols.pixel_tol_px,
                        )
                        cand_entries.append(
                            {
                                "rank": cand.rank,
                                "sample_data_token": cand.retrieval_hit.sample_data_token,
                                "scene_token": cand.retrieval_hit.scene_token,
                                "conflict_id": cand.verification.target_conflict.conflict_id,
                                "conflict_type": cand.verification.target_conflict.conflict_type,
                                "raw_label": cand.critic.attribution_label,
                                "effective_label": cand.effective_label,
                                "calibrated_abstained": cand.calibrated_abstained,
                                "calibrated_abstention_reasons": list(
                                    cand.calibrated_abstention_reasons
                                ),
                                "confidence": cand.critic.confidence,
                                "cited_telemetry": cand.critic.cited_telemetry.model_dump(),
                                "visual_evidence": cand.critic.visual_evidence,
                                "root_cause_summary": cand.critic.root_cause_summary,
                                "faithfulness": faith.model_dump(),
                            }
                        )
                    observed_reasons = sorted(reason_set)

                # Attach isolated oracle labels to candidates AFTER runtime finished.
                oracle_map = _fetch_oracle_labels(
                    paths.eval_db_path, [c["conflict_id"] for c in cand_entries]
                )
                for c in cand_entries:
                    om = oracle_map.get(c["conflict_id"])
                    c["oracle_label"] = om["oracle_label"] if om else None
                    c["oracle_reason"] = om["oracle_reason"] if om else None
                    c["gt_canonical_class"] = om["gt_canonical_class"] if om else None

                retrieved_tokens = [h.sample_data_token for h in hits]
                ret_metrics = (
                    compute_query_retrieval_metrics(retrieved_tokens, gt_tokens, ks=(5, 10, 20))
                    if not exp_abs
                    else None
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                if sys_name in ("B2", "S4"):
                    total_ms = round(total_ms + stage_ms.get("planner_ms", 0.0), 2)

                rec = {
                    "config_sha256": config_sha256,
                    "system": sys_name,
                    "query_id": qid,
                    "regime": regime,
                    "query_text": qtext,
                    "expected_abstain": exp_abs,
                    "expected_abstention_reasons": exp_reasons,
                    "abstained": abstained,
                    "abstention_reason": abstention_reason,
                    "observed_abstention_reasons": observed_reasons,
                    "retrieved_count": len(retrieved_tokens),
                    "retrieved_tokens": retrieved_tokens,
                    "retrieval": ret_metrics,
                    "candidates": cand_entries,
                    "stage_latencies_ms": stage_ms,
                    "total_latency_ms": total_ms,
                }
                records.append(rec)
                _append_jsonl(pred_path, rec)

                if idx % 10 == 0 or idx == len(queries):
                    print(
                        f"[{sys_name}] {idx}/{len(queries)} queries done "
                        f"(last={qid}, abs={abstained}, {total_ms:.0f}ms)",
                        flush=True,
                    )

            per_system_records[sys_name] = records

        # ------------------------------------------------------------------
        # Stage C: Balanced Paired H2 Diagnostic (B1, B3, S4 on same set)
        # ------------------------------------------------------------------
        if not skip_balanced_diag:
            diag_samples = sample_balanced_conflicts(
                paths.eval_db_path,
                paths.runtime_db_path,
                version=version,
                split=split,
                per_class=cfg.eval.balanced_diag_per_class,
                ambiguous_count=cfg.eval.balanced_diag_ambiguous,
                seed=cfg.eval.balanced_diag_seed,
                max_reliable_range_m=cfg.abstention.max_reliable_radar_range_m,
            )
            for ds in diag_samples:
                if ds["scene_token"] not in active_split_set:
                    raise RuntimeError(f"Balanced diagnostic split leakage: {ds['scene_token']}")
            (exp_dir / "balanced_diag_manifest.json").write_text(
                json.dumps(diag_samples, indent=2), encoding="utf-8"
            )

            for sys_name in [s for s in ("B1", "B3", "S4") if s in systems]:
                d_path = exp_dir / f"balanced_diag_{sys_name}.jsonl"
                existing_d = _load_resumed_jsonl(d_path, config_sha256) if resume else {}
                d_records: list[dict[str, Any]] = []

                for idx, ds in enumerate(diag_samples, start=1):
                    cid = ds["conflict_id"]
                    if cid in existing_d:
                        d_records.append(existing_d[cid])
                        continue

                    pkt = verifier.verify(
                        ds["sample_data_token"],
                        target_conflict_id=cid,
                        render_images=(sys_name == "S4"),
                    )
                    if sys_name == "B3":
                        tc = pkt.target_conflict
                        pred_lbl = deterministic_conflict_rule(
                            tc.conflict_type,
                            valid_point_count=tc.valid_point_count,
                            dominant_invalid_state=tc.dominant_invalid_state,
                            speed_comp_mps=tc.speed_comp_mps,
                            max_rcs_dbsm=tc.max_rcs_dbsm,
                            cfg=b3_rule,
                        )
                        drec = {
                            "config_sha256": config_sha256,
                            "system": sys_name,
                            "conflict_id": cid,
                            "sample_data_token": ds["sample_data_token"],
                            "scene_token": ds["scene_token"],
                            "conflict_type": tc.conflict_type,
                            "oracle_label": ds["oracle_label"],
                            "oracle_reason": ds["oracle_reason"],
                            "raw_label": pred_lbl,
                            "effective_label": pred_lbl,
                            "calibrated_abstained": False,
                            "calibrated_abstention_reasons": [],
                            "confidence": 1.0,
                            "faithfulness": None,
                            "critic_ms": 0.0,
                        }
                    else:
                        critic = grounded_critic if sys_name == "S4" else ungrounded_critic
                        assessment, c_ms = critic.assess(
                            pkt,
                            user_query="Classify this sensor conflict accurately.",
                            keep_alive=cfg.vlm.keep_alive,
                        )
                        peak_nvidia_vram_mb = _sample_vram_peak(ollama_client, peak_nvidia_vram_mb)
                        if sys_name == "S4":
                            eff_lbl, cal_abs, cal_reasons = apply_calibrated_abstention(
                                pkt, assessment, cfg.abstention
                            )
                        else:
                            eff_lbl = assessment.attribution_label
                            cal_abs = assessment.abstained
                            cal_reasons = (
                                [assessment.abstention_reason]
                                if assessment.abstention_reason != "NONE"
                                else []
                            )
                        faith = score_faithfulness(
                            assessment,
                            pkt,
                            range_tol_m=f_tols.range_tol_m,
                            velocity_tol_mps=f_tols.velocity_tol_mps,
                            rcs_tol_dbsm=f_tols.rcs_tol_dbsm,
                            pixel_tol_px=f_tols.pixel_tol_px,
                        )
                        drec = {
                            "config_sha256": config_sha256,
                            "system": sys_name,
                            "conflict_id": cid,
                            "sample_data_token": ds["sample_data_token"],
                            "scene_token": ds["scene_token"],
                            "conflict_type": pkt.target_conflict.conflict_type,
                            "oracle_label": ds["oracle_label"],
                            "oracle_reason": ds["oracle_reason"],
                            "raw_label": assessment.attribution_label,
                            "effective_label": eff_lbl,
                            "calibrated_abstained": cal_abs,
                            "calibrated_abstention_reasons": cal_reasons,
                            "confidence": assessment.confidence,
                            "cited_telemetry": assessment.cited_telemetry.model_dump(),
                            "visual_evidence": assessment.visual_evidence,
                            "root_cause_summary": assessment.root_cause_summary,
                            "faithfulness": faith.model_dump(),
                            "critic_ms": c_ms,
                        }
                    d_records.append(drec)
                    _append_jsonl(d_path, drec)
                    if idx % 15 == 0 or idx == len(diag_samples):
                        print(
                            f"[diag:{sys_name}] {idx}/{len(diag_samples)} conflicts done",
                            flush=True,
                        )
                per_system_diag[sys_name] = d_records
    finally:
        # Always unload Ollama with keep_alive: 0 and verify /api/ps is empty.
        try:
            ollama_client.unload_all_models(wait_timeout_s=20.0, post_unload_sleep_s=1.0)
            running_after = ollama_client.list_running()
            ollama_unloaded_ok = len(running_after) == 0
            post_unload_nvidia_vram_mb = ollama_client.sample_gpu_vram_mb()
        except Exception:  # noqa: BLE001
            ollama_unloaded_ok = False

    stage2_torch_cuda_bytes = int(torch.cuda.memory_allocated()) if torch.cuda.is_available() else 0

    # Aggregate metrics per system.
    n_boot = cfg.eval.n_bootstrap
    b_seed = cfg.eval.bootstrap_seed
    systems_summary: dict[str, Any] = {}
    for sys_name in systems:
        recs = per_system_records[sys_name]
        all_cands = [c for r in recs for c in r.get("candidates", [])]
        systems_summary[sys_name] = {
            "split_leakage_violations": leakage_violations[sys_name],
            "tier1_retrieval": aggregate_retrieval_metrics(recs, n_bootstrap=n_boot, seed=b_seed),
            "tier2_attribution": compute_attribution_metrics(
                all_cands, n_bootstrap=n_boot, seed=b_seed + 1000
            ),
            "tier2_faithfulness": compute_faithfulness_metrics(
                all_cands, n_bootstrap=n_boot, seed=b_seed + 2000
            ),
            "tier2_abstention": compute_abstention_metrics(
                recs, n_bootstrap=n_boot, seed=b_seed + 3000
            ),
            "latency": compute_latency_metrics(recs),
        }

    # Aggregate balanced diagnostic.
    balanced_summary: dict[str, Any] = {}
    for sys_name, drecs in per_system_diag.items():
        balanced_summary[sys_name] = {
            "attribution": compute_attribution_metrics(
                drecs, n_bootstrap=n_boot, seed=b_seed + 4000
            ),
            "faithfulness": compute_faithfulness_metrics(
                drecs, n_bootstrap=n_boot, seed=b_seed + 5000
            ),
        }

    # Paired bootstrap deltas for H1, H2, H3.
    paired_deltas: dict[str, Any] = {"h1_retrieval": {}, "h2_faithfulness": {}}
    ans_qids = [
        str(q["query_id"])
        for q in queries
        if not bool(q["expected_abstain"])
    ]
    cm_qids = [
        str(q["query_id"])
        for q in queries
        if str(q["regime"]) == "cross_modal_conflict"
    ]
    for lhs, rhs in (("S4", "B1"), ("S4", "B2"), ("S4", "B3"), ("B3", "B1")):
        if lhs in per_system_records and rhs in per_system_records:
            map_l = {r["query_id"]: r for r in per_system_records[lhs]}
            map_r = {r["query_id"]: r for r in per_system_records[rhs]}
            key = f"{lhs}_minus_{rhs}"
            paired_deltas["h1_retrieval"][key] = {
                "overall_recall@10": paired_bootstrap_delta(
                    [float(map_l[q]["retrieval"]["recall@10"]) for q in ans_qids],
                    [float(map_r[q]["retrieval"]["recall@10"]) for q in ans_qids],
                    n_bootstrap=n_boot,
                    seed=b_seed + 6000,
                ),
                "overall_mrr@20": paired_bootstrap_delta(
                    [float(map_l[q]["retrieval"]["mrr@20"]) for q in ans_qids],
                    [float(map_r[q]["retrieval"]["mrr@20"]) for q in ans_qids],
                    n_bootstrap=n_boot,
                    seed=b_seed + 6010,
                ),
                "overall_ap@20": paired_bootstrap_delta(
                    [float(map_l[q]["retrieval"]["ap@20"]) for q in ans_qids],
                    [float(map_r[q]["retrieval"]["ap@20"]) for q in ans_qids],
                    n_bootstrap=n_boot,
                    seed=b_seed + 6020,
                ),
                "cross_modal_recall@10": paired_bootstrap_delta(
                    [float(map_l[q]["retrieval"]["recall@10"]) for q in cm_qids],
                    [float(map_r[q]["retrieval"]["recall@10"]) for q in cm_qids],
                    n_bootstrap=n_boot,
                    seed=b_seed + 6030,
                ),
                "cross_modal_ap@20": paired_bootstrap_delta(
                    [float(map_l[q]["retrieval"]["ap@20"]) for q in cm_qids],
                    [float(map_r[q]["retrieval"]["ap@20"]) for q in cm_qids],
                    n_bootstrap=n_boot,
                    seed=b_seed + 6040,
                ),
            }

    if "S4" in per_system_diag and "B1" in per_system_diag:
        s4_d = {r["conflict_id"]: r for r in per_system_diag["S4"]}
        b1_d = {r["conflict_id"]: r for r in per_system_diag["B1"]}
        common = [cid for cid in s4_d if cid in b1_d]
        paired_deltas["h2_faithfulness"]["S4_minus_B1"] = {
            "pass_rate": paired_bootstrap_delta(
                [1.0 if s4_d[c]["faithfulness"]["passed"] else 0.0 for c in common],
                [1.0 if b1_d[c]["faithfulness"]["passed"] else 0.0 for c in common],
                n_bootstrap=n_boot,
                seed=b_seed + 7000,
            ),
            "non_fabrication_rate": paired_bootstrap_delta(
                [
                    1.0
                    if (
                        s4_d[c]["faithfulness"]["mismatched_count"] == 0
                        and s4_d[c]["faithfulness"]["fabricated_count"] == 0
                    )
                    else 0.0
                    for c in common
                ],
                [
                    1.0
                    if (
                        b1_d[c]["faithfulness"]["mismatched_count"] == 0
                        and b1_d[c]["faithfulness"]["fabricated_count"] == 0
                    )
                    else 0.0
                    for c in common
                ],
                n_bootstrap=n_boot,
                seed=b_seed + 7010,
            ),
        }

    summary = {
        "exp_id": resolved_exp_id,
        "split": split,
        "dataset_version": version,
        "config_sha256": config_sha256,
        "git_sha": manifest["git_sha"],
        "total_elapsed_s": round(time.perf_counter() - t_run_start, 2),
        "hardware_audit": {
            "stage2_torch_cuda_bytes": stage2_torch_cuda_bytes,
            "peak_nvidia_vram_mb": peak_nvidia_vram_mb,
            "post_unload_nvidia_vram_mb": post_unload_nvidia_vram_mb,
            "ollama_unloaded_ok": ollama_unloaded_ok,
        },
        "split_audit": {
            "active_split_scene_count": len(active_split_scenes),
            "total_split_leakage_violations": sum(leakage_violations.values()),
            "per_system_violations": leakage_violations,
        },
        "systems": systems_summary,
        "balanced_diagnostic": balanced_summary,
        "paired_deltas": paired_deltas,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render matplotlib PNG plots.
    dev_ablation_data: dict[str, Any] | None = None
    default_dev_abl = (
        dev_schema_ablation_path
        if dev_schema_ablation_path is not None
        else PROJECT_ROOT / "experiments" / "m6_dev_tuning" / "schema_ablation.json"
    )
    if default_dev_abl.is_file():
        dev_ablation_data = json.loads(default_dev_abl.read_text(encoding="utf-8"))
    plots = generate_eval_plots(
        summary,
        exp_dir / "plots",
        dev_schema_ablation=dev_ablation_data,
    )
    summary["plots"] = [str(p.relative_to(PROJECT_ROOT)) for p in plots]
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
