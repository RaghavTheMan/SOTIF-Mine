"""Command-line entry point for SOTIF-Mine."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import duckdb
import httpx
import lancedb
import torch
import typer

from sotif_mine import __version__
from sotif_mine.agent import (
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_THINK,
    AgenticTriagePipeline,
)
from sotif_mine.config import get_settings, resolve_version_paths
from sotif_mine.eval import (
    ALL_SYSTEMS,
    build_benchmark_query_suite,
    build_eval_oracle,
    build_oracle_spotcheck_review,
    build_stratified_splits,
    inspect_trainval_meta,
    run_eval,
    validate_oracle_spotcheck,
)
from sotif_mine.geometry import build_runtime_conflicts, get_geometry_backend
from sotif_mine.indexing import (
    DEFAULT_MAX_ROIS_PER_FRAME,
    DEFAULT_SIGLIP_MODEL_ID,
    index_siglip_embeddings,
)
from sotif_mine.ingest import (
    NUSCENES_MINI_URL,
    DownloadAuthRequiredError,
    ExtractionSummary,
    download_archive,
    extract_selective,
    extract_selective_many,
    ingest_dual_stores,
)
from sotif_mine.perception import run_rtdetr_detection
from sotif_mine.retrieval import (
    HybridRetriever,
    RRFConfig,
    SqlTelemetryRetriever,
    TelemetryFilter,
    VisualRetriever,
)

app = typer.Typer(
    name="sotif",
    help="SOTIF-Mine: Multimodal ADAS Corner-Case Retrieval & Sensor-Conflict Triage.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """SOTIF-Mine CLI root."""


@app.command()
def doctor() -> None:
    """Verify Python 3.11, CUDA GPU, DuckDB, LanceDB, and local Ollama connectivity."""
    settings = get_settings()

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_available
        else 0.0
    )

    ollama_ok = False
    ollama_models: list[str] = []
    ollama_error: str | None = None
    try:
        resp = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=5.0)
        resp.raise_for_status()
        payload = resp.json()
        ollama_ok = "models" in payload
        ollama_models = [m.get("name", "") for m in payload.get("models", [])]
    except Exception as exc:  # noqa: BLE001
        ollama_error = str(exc)

    report = {
        "sotif_mine_version": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "duckdb": duckdb.__version__,
        "lancedb": getattr(lancedb, "__version__", "unknown"),
        "ollama_url": settings.ollama_base_url,
        "ollama_reachable": ollama_ok,
        "ollama_models": ollama_models,
        "ollama_error": ollama_error,
        "runtime_db_path": str(settings.runtime_db_path),
        "eval_db_path": str(settings.eval_db_path),
    }
    typer.echo(json.dumps(report, indent=2))
    if not (cuda_available and ollama_ok):
        raise typer.Exit(code=1)


@app.command("inspect-meta")
def inspect_meta(
    meta: Annotated[
        Path, typer.Option(help="Path to v1.0-trainval_meta.tgz or extracted metadata dir.")
    ] = Path("data/raw/v1.0-trainval_meta.tgz"),
    output: Annotated[
        Path | None, typer.Option(help="Optional output JSON report path.")
    ] = None,
) -> None:
    """Inspect v1.0-trainval_meta.tgz to rank and recommend 2 night/rain-rich blob parts."""
    settings = get_settings()
    paths = resolve_version_paths("v1.0-trainval", settings)
    out_path = output if output is not None else paths.eval_dir / "meta_blob_analysis.json"
    report = inspect_trainval_meta(
        meta_path=meta,
        raw_dir=settings.data_raw_dir,
        output_path=out_path,
    )
    typer.echo(json.dumps(report, indent=2))


@app.command()
def ingest(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini, v1.0-trainval).")
    ] = "v1.0-mini",
    archive: Annotated[
        list[Path] | None,
        typer.Option(help="Optional path(s) to already downloaded .tgz archives (repeatable)."),
    ] = None,
    skip_download: Annotated[
        bool,
        typer.Option(help="Skip downloading and use existing archive or extracted files."),
    ] = False,
    skip_extract: Annotated[
        bool,
        typer.Option(help="Skip archive extraction and ingest directly from extracted files."),
    ] = False,
    force_extract: Annotated[
        bool,
        typer.Option(help="Re-extract keyframes and metadata even if already present."),
    ] = False,
    chunk_size: Annotated[
        int, typer.Option(min=1, help="Streaming batch size for frame/sweep ingest.")
    ] = 256,
    workers: Annotated[
        int, typer.Option(min=1, help="Thread count for camera pixel statistics.")
    ] = 4,
) -> None:
    """Download (if needed), selectively extract, and ingest into isolated DuckDB stores."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    extracted_root = paths.extracted_root

    archives_to_extract: list[Path] = []
    if archive:
        archives_to_extract = list(archive)
    elif version == "v1.0-mini":
        archive_path = settings.data_raw_dir / "v1.0-mini.tgz"
        if not skip_download:
            try:
                archive_path = download_archive(NUSCENES_MINI_URL, archive_path)
            except DownloadAuthRequiredError as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(code=2) from exc
        if archive_path.is_file():
            archives_to_extract = [archive_path]
    elif version == "v1.0-trainval":
        meta_tgz = settings.data_raw_dir / "v1.0-trainval_meta.tgz"
        blob_tgzs = sorted(settings.data_raw_dir.glob("v1.0-trainval*_blobs.tgz"))
        if not skip_extract:
            if not meta_tgz.is_file():
                typer.echo(
                    f"Metadata archive {meta_tgz} not found. Place it in data/raw/.",
                    err=True,
                )
                raise typer.Exit(code=2)
            if not blob_tgzs:
                typer.echo(
                    f"No v1.0-trainval*_blobs.tgz archives found in {settings.data_raw_dir}.",
                    err=True,
                )
                raise typer.Exit(code=2)
            archives_to_extract = [meta_tgz, *blob_tgzs]
    else:
        cand = settings.data_raw_dir / f"{version}.tgz"
        if cand.is_file():
            archives_to_extract = [cand]

    if skip_extract:
        if not (extracted_root / version / "scene.json").is_file():
            typer.echo(
                f"--skip-extract specified, but extracted metadata missing in {extracted_root}.",
                err=True,
            )
            raise typer.Exit(code=2)
        extraction = ExtractionSummary(
            dest_dir=extracted_root,
            version=version,
            skipped_existing=True,
            meta_files=0,
            camera_files=0,
            radar_files=0,
            skipped_files=0,
            extracted_bytes=0,
            peak_rss_mb=0.0,
        )
    else:
        if not archives_to_extract and not (extracted_root / version / "scene.json").is_file():
            typer.echo(
                f"Neither archives nor extracted metadata ({extracted_root}) exist for {version}.",
                err=True,
            )
            raise typer.Exit(code=2)
        if len(archives_to_extract) > 1:
            extraction = extract_selective_many(
                archive_paths=archives_to_extract,
                dest_dir=extracted_root,
                version=version,
                force=force_extract,
            )
        elif len(archives_to_extract) == 1:
            extraction = extract_selective(
                archive_path=archives_to_extract[0],
                dest_dir=extracted_root,
                version=version,
                force=force_extract,
            )
        else:
            extraction = ExtractionSummary(
                dest_dir=extracted_root,
                version=version,
                skipped_existing=True,
                meta_files=0,
                camera_files=0,
                radar_files=0,
                skipped_files=0,
                extracted_bytes=0,
                peak_rss_mb=0.0,
            )

    ingest_summary = ingest_dual_stores(
        extracted_root=extracted_root,
        runtime_db_path=paths.runtime_db_path,
        eval_db_path=paths.eval_db_path,
        version=version,
        chunk_size=chunk_size,
        workers=workers,
    )

    payload = {
        "extraction": {
            **asdict(extraction),
            "dest_dir": str(extraction.dest_dir),
        },
        "ingest": {
            "dataset_version": ingest_summary.dataset_version,
            "runtime_db_path": str(paths.runtime_db_path),
            "eval_db_path": str(paths.eval_db_path),
            "runtime": asdict(ingest_summary.runtime),
            "eval": asdict(ingest_summary.eval),
            "peak_rss_mb": max(extraction.peak_rss_mb, ingest_summary.peak_rss_mb),
        },
    }
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def detect(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini, v1.0-trainval).")
    ] = "v1.0-mini",
    model_id: Annotated[
        str, typer.Option(help="HuggingFace object detection model ID.")
    ] = "PekingU/rtdetr_v2_r50vd",
    batch_size: Annotated[
        int, typer.Option(min=1, help="GPU inference batch size.")
    ] = 8,
    score_threshold: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Detector confidence threshold.")
    ] = 0.25,
    fp16: Annotated[
        bool, typer.Option("--fp16/--no-fp16", help="Use CUDA fp16 autocast during inference.")
    ] = True,
    max_frames: Annotated[
        int | None, typer.Option(help="Optional limit on number of frames for smoke runs.")
    ] = None,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume from completed scene checkpoints."),
    ] = True,
) -> None:
    """Run Stage 1 frozen 2D object detection over camera keyframes."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    summary = run_rtdetr_detection(
        extracted_root=paths.extracted_root,
        runtime_db_path=paths.runtime_db_path,
        version=version,
        model_id=model_id,
        batch_size=batch_size,
        score_threshold=score_threshold,
        fp16=fp16,
        max_frames=max_frames,
        resume=resume,
    )
    typer.echo(json.dumps(asdict(summary), indent=2))


@app.command("build-conflicts")
def build_conflicts(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini, v1.0-trainval).")
    ] = "v1.0-mini",
    det_score_threshold: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Canonical detector score threshold.")
    ] = 0.45,
    match_margin_px: Annotated[
        float, typer.Option(min=0.0, help="2D cluster-to-box matching pixel margin.")
    ] = 20.0,
    max_range_m: Annotated[
        float, typer.Option(min=1.0, help="Max ego-frame radar range in meters.")
    ] = 80.0,
    eps_xy: Annotated[
        float, typer.Option(min=0.0, help="Spatial clustering threshold in meters.")
    ] = 2.0,
    eps_vel: Annotated[
        float, typer.Option(min=0.0, help="Velocity clustering threshold in m/s.")
    ] = 2.0,
    skip_oracle: Annotated[
        bool, typer.Option(help="Skip isolated eval oracle labeling.")
    ] = False,
    prefer_cpp: Annotated[
        bool, typer.Option("--prefer-cpp/--no-prefer-cpp", help="Prefer C++ backend if compiled.")
    ] = True,
) -> None:
    """Build runtime projected_conflicts and isolated eval_conflict_oracle."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    backend = get_geometry_backend(prefer_cpp=prefer_cpp)
    runtime_summary = build_runtime_conflicts(
        runtime_db_path=paths.runtime_db_path,
        version=version,
        det_score_threshold=det_score_threshold,
        match_margin_px=match_margin_px,
        max_range_m=max_range_m,
        eps_xy=eps_xy,
        eps_vel=eps_vel,
        backend=backend,
    )
    payload: dict[str, object] = {"runtime": asdict(runtime_summary)}
    if not skip_oracle:
        oracle_summary = build_eval_oracle(
            runtime_db_path=paths.runtime_db_path,
            eval_db_path=paths.eval_db_path,
            version=version,
            det_score_threshold=det_score_threshold,
            backend=backend,
        )
        payload["eval_oracle"] = asdict(oracle_summary)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def index(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini, v1.0-trainval).")
    ] = "v1.0-mini",
    model_id: Annotated[
        str, typer.Option(help="HuggingFace SigLIP2 model ID.")
    ] = DEFAULT_SIGLIP_MODEL_ID,
    batch_size: Annotated[
        int, typer.Option(min=1, help="GPU inference batch size for full frames.")
    ] = 16,
    roi_batch_size: Annotated[
        int, typer.Option(min=1, help="GPU inference batch size for conflict ROI crops.")
    ] = 32,
    max_rois_per_frame: Annotated[
        int,
        typer.Option(
            min=1,
            max=5,
            help="Max top-salience non-match conflict ROIs indexed per frame (1..5).",
        ),
    ] = DEFAULT_MAX_ROIS_PER_FRAME,
    fp16: Annotated[
        bool, typer.Option("--fp16/--no-fp16", help="Use CUDA fp16 autocast during indexing.")
    ] = True,
    max_frames: Annotated[
        int | None, typer.Option(help="Optional limit on number of frames for smoke runs.")
    ] = None,
    overwrite: Annotated[
        bool, typer.Option(help="Drop and recreate LanceDB vector tables before indexing.")
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume from completed scene checkpoints."),
    ] = True,
) -> None:
    """Run Stage 1 frozen SigLIP2 indexing into disk-backed LanceDB."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    summary = index_siglip_embeddings(
        extracted_root=paths.extracted_root,
        runtime_db_path=paths.runtime_db_path,
        lance_dir=paths.lance_dir,
        version=version,
        model_id=model_id,
        batch_size=batch_size,
        roi_batch_size=roi_batch_size,
        max_rois_per_frame=max_rois_per_frame,
        fp16=fp16,
        max_frames=max_frames,
        overwrite=overwrite,
        resume=resume,
    )
    typer.echo(json.dumps(asdict(summary), indent=2))


@app.command()
def retrieve(
    mode: Annotated[
        str, typer.Option(help="Retrieval mode: hybrid, visual, or sql.")
    ] = "hybrid",
    query: Annotated[
        str | None, typer.Option(help="Natural-language visual query for SigLIP2.")
    ] = None,
    version: Annotated[
        str, typer.Option(help="Dataset version filter (e.g. v1.0-mini, v1.0-trainval).")
    ] = "v1.0-mini",
    channel: Annotated[
        list[str] | None, typer.Option(help="Optional camera channel filter (repeatable).")
    ] = None,
    conflict_type: Annotated[
        list[str] | None,
        typer.Option(help="Optional projected_conflicts type filter (repeatable)."),
    ] = None,
    class_name: Annotated[
        list[str] | None,
        typer.Option(help="Optional canonical conflict class filter (repeatable)."),
    ] = None,
    max_range_m: Annotated[
        float | None, typer.Option(help="Optional max radar range in meters.")
    ] = None,
    min_speed_mps: Annotated[
        float | None, typer.Option(help="Optional min compensated target speed in m/s.")
    ] = None,
    max_luma: Annotated[
        float | None, typer.Option(help="Optional max mean frame luma (e.g. dark frames).")
    ] = None,
    require_valid_radar: Annotated[
        bool | None, typer.Option(help="Filter by valid radar points (true/false).")
    ] = None,
    require_telemetry_match: Annotated[
        bool, typer.Option(help="Hard-filter hybrid hits to SQL telemetry matches.")
    ] = False,
    include_rois: Annotated[
        bool, typer.Option("--include-rois/--no-include-rois", help="Include ROI vectors.")
    ] = True,
    top_k: Annotated[
        int, typer.Option(min=1, max=200, help="Number of ranked hits to return.")
    ] = 10,
) -> None:
    """Query Stage 2 retrieval (CPU SigLIP2 visual, DuckDB SQL, or Hybrid RRF)."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    mode_norm = mode.strip().lower()
    tf = TelemetryFilter(
        dataset_version=version,
        channels=channel,
        conflict_types=conflict_type,  # type: ignore[arg-type]
        class_names=class_name,  # type: ignore[arg-type]
        max_range_m=max_range_m,
        min_speed_comp_mps=min_speed_mps,
        max_mean_luma=max_luma,
        require_valid_radar=require_valid_radar,
    )

    if mode_norm == "visual":
        if not query or not query.strip():
            typer.echo("--query is required when --mode visual", err=True)
            raise typer.Exit(code=2)
        vis = VisualRetriever(
            lance_dir=paths.lance_dir,
            runtime_db_path=paths.runtime_db_path,
        )
        hits = vis.search(
            query,
            top_k=top_k,
            include_rois=include_rois,
            dataset_version=version,
            channels=channel,
            conflict_types=conflict_type,
        )
    elif mode_norm == "sql":
        sql = SqlTelemetryRetriever(runtime_db_path=paths.runtime_db_path)
        hits = sql.search(tf, top_k=top_k)
    elif mode_norm == "hybrid":
        hyb = HybridRetriever(
            runtime_db_path=paths.runtime_db_path,
            lance_dir=paths.lance_dir,
            rrf_config=RRFConfig(
                include_roi_visual=include_rois,
                require_telemetry_match=require_telemetry_match,
            ),
        )
        hits = hyb.search(visual_query=query, telemetry_filter=tf, top_k=top_k)
    else:
        typer.echo(f"Unsupported --mode {mode!r}; expected hybrid, visual, or sql.", err=True)
        raise typer.Exit(code=2)

    typer.echo(json.dumps([h.model_dump() for h in hits], indent=2))


@app.command()
def triage(
    query: Annotated[str, typer.Option(help="Natural-language SOTIF validation query.")],
    version: Annotated[
        str, typer.Option(help="Dataset version filter (e.g. v1.0-mini, v1.0-trainval).")
    ] = "v1.0-mini",
    model: Annotated[
        str, typer.Option(help="Ollama VLM model name for planner and critic.")
    ] = DEFAULT_VLM_MODEL,
    think: Annotated[
        bool | None,
        typer.Option("--think/--no-think", help="Enable/disable Ollama thinking mode."),
    ] = DEFAULT_VLM_THINK,
    top_k: Annotated[
        int, typer.Option(min=1, max=50, help="Hybrid retrieval candidate pool size.")
    ] = 10,
    verify_k: Annotated[
        int, typer.Option(min=1, max=10, help="Number of top candidates to verify & critique.")
    ] = 3,
    output_json: Annotated[
        Path | None, typer.Option(help="Optional path to save the full JSON triage response.")
    ] = None,
) -> None:
    """Run Stage 2 agentic SOTIF triage (Planner -> Hybrid RRF -> Verifier -> VLM Critic)."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    pipeline = AgenticTriagePipeline(
        runtime_db_path=paths.runtime_db_path,
        lance_dir=paths.lance_dir,
        extracted_root=paths.extracted_root,
        verifier_cache_dir=paths.verifier_cache_dir,
        model=model,
        think=think,
        ollama_base_url=settings.ollama_base_url,
    )
    response = pipeline.run(
        query,
        dataset_version=version,
        top_k=top_k,
        verify_top_n=verify_k,
    )
    payload = response.model_dump_json(indent=2)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(payload, encoding="utf-8")
    typer.echo(payload)


@app.command("make-splits")
def make_splits(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-trainval).")
    ] = "v1.0-trainval",
    dev_ratio: Annotated[
        float, typer.Option(min=0.1, max=0.9, help="Target fraction of scenes for dev split.")
    ] = 0.40,
    seed: Annotated[int, typer.Option(help="Random seed for stratified split.")] = 42,
) -> None:
    """Create scene-disjoint stratified dev/test splits and update eval_scenes.split."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    mini_paths = resolve_version_paths("v1.0-mini", settings)
    report = build_stratified_splits(
        eval_db_path=paths.eval_db_path,
        version=version,
        output_path=paths.eval_dir / "splits.json",
        mini_eval_db_path=mini_paths.eval_db_path,
        dev_ratio=dev_ratio,
        seed=seed,
    )
    summary = {k: v for k, v in report.items() if k not in ("dev_scenes", "test_scenes")}
    typer.echo(json.dumps(summary, indent=2))


@app.command("build-queries")
def build_queries(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-trainval).")
    ] = "v1.0-trainval",
) -> None:
    """Generate and verify the 4-regime 80-query benchmark suite against eval/runtime DBs."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    suite = build_benchmark_query_suite(
        runtime_db_path=paths.runtime_db_path,
        eval_db_path=paths.eval_db_path,
        version=version,
        output_path=paths.eval_dir / "benchmark_queries.json",
    )
    compact = {
        "schema_version": suite["schema_version"],
        "dataset_version": suite["dataset_version"],
        "total_queries": suite["total_queries"],
        "regime_counts": suite["regime_counts"],
        "output_path": str(paths.eval_dir / "benchmark_queries.json"),
    }
    typer.echo(json.dumps(compact, indent=2))


@app.command("build-spotcheck")
def build_spotcheck(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-trainval).")
    ] = "v1.0-trainval",
    seed: Annotated[int, typer.Option(help="Random seed for stratified 50-frame sample.")] = 42,
) -> None:
    """Generate self-contained interactive 50-frame human oracle spot-check HTML."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    manifest = build_oracle_spotcheck_review(
        runtime_db_path=paths.runtime_db_path,
        eval_db_path=paths.eval_db_path,
        extracted_root=paths.extracted_root,
        version=version,
        output_html_path=paths.eval_dir / "oracle_spotcheck_review.html",
        manifest_path=paths.eval_dir / "oracle_spotcheck_manifest.json",
        seed=seed,
    )
    compact = {k: v for k, v in manifest.items() if k != "items"}
    typer.echo(json.dumps(compact, indent=2))


@app.command("validate-spotcheck")
def validate_spotcheck(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-trainval).")
    ] = "v1.0-trainval",
) -> None:
    """Validate human-exported oracle_spotcheck_50.json and log Wilson 95% CI audit."""
    settings = get_settings()
    paths = resolve_version_paths(version, settings)
    audit = validate_oracle_spotcheck(
        spotcheck_path=paths.eval_dir / "oracle_spotcheck_50.json",
        manifest_path=paths.eval_dir / "oracle_spotcheck_manifest.json",
        output_audit_path=paths.eval_dir / "oracle_spotcheck_audit.json",
    )
    typer.echo(json.dumps(audit, indent=2))


@app.command("eval")
def eval_cmd(
    split: Annotated[str, typer.Option(help="Evaluation split: dev or test.")] = "dev",
    config: Annotated[
        Path, typer.Option(help="Path to YAML EvalConfig (e.g. configs/frozen_test.yaml).")
    ] = Path("configs/frozen_test.yaml"),
    version: Annotated[
        str, typer.Option(help="Dataset version (e.g. v1.0-trainval).")
    ] = "v1.0-trainval",
    exp_id: Annotated[
        str | None, typer.Option(help="Experiment ID under experiments/<exp_id>/.")
    ] = None,
    systems: Annotated[
        str | None, typer.Option(help="Comma-separated systems subset (default B1,B2,B3,S4).")
    ] = None,
    skip_balanced_diag: Annotated[
        bool, typer.Option(help="Skip paired balanced H2 diagnostic.")
    ] = False,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Resume from matching config SHA-256 JSONL."),
    ] = True,
) -> None:
    """Execute Module A controlled ablations (B1, B2, B3, S4) with bootstrap 95% CIs."""
    split_norm = split.strip().lower()
    if split_norm not in ("dev", "test"):
        typer.echo(f"Invalid --split {split!r}; expected 'dev' or 'test'.", err=True)
        raise typer.Exit(code=2)
    if not config.is_file():
        typer.echo(f"Config file not found: {config}", err=True)
        raise typer.Exit(code=2)
    if systems:
        parsed_sys = tuple(s.strip().upper() for s in systems.split(",") if s.strip())
        invalid = [s for s in parsed_sys if s not in ALL_SYSTEMS]
        if invalid:
            typer.echo(f"Invalid system(s): {invalid}; allowed={ALL_SYSTEMS}", err=True)
            raise typer.Exit(code=2)
    else:
        parsed_sys = ALL_SYSTEMS

    summary = run_eval(
        split=split_norm,  # type: ignore[arg-type]
        config_path=config,
        version=version,
        exp_id=exp_id,
        systems=parsed_sys,  # type: ignore[arg-type]
        skip_balanced_diag=skip_balanced_diag,
        resume=resume,
    )
    compact = {
        "exp_id": summary["exp_id"],
        "split": summary["split"],
        "config_sha256": summary["config_sha256"],
        "total_elapsed_s": summary["total_elapsed_s"],
        "hardware_audit": summary["hardware_audit"],
        "split_audit": summary["split_audit"],
        "plots": summary.get("plots", []),
    }
    typer.echo(json.dumps(compact, indent=2))


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Host interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port to listen on.")] = 8000,
    version: Annotated[
        str | None,
        typer.Option(help="Default dataset version (auto-detects v1.0-trainval or v1.0-mini)."),
    ] = None,
    model: Annotated[
        str, typer.Option(help="Ollama VLM model name for live S4 triage.")
    ] = DEFAULT_VLM_MODEL,
    config: Annotated[
        Path, typer.Option(help="Frozen YAML config providing RRF & abstention thresholds.")
    ] = Path("configs/frozen_test.yaml"),
    showcase_dir: Annotated[
        Path, typer.Option(help="Directory containing precomputed S4 showcase JSONL files.")
    ] = Path("experiments/m6_heldout_test"),
    static_dir: Annotated[
        Path, typer.Option(help="Built frontend static asset directory.")
    ] = Path("web/dist"),
) -> None:
    """Serve the FastAPI backend and built Foxglove-style inspector UI in one process."""
    import uvicorn

    from sotif_mine.api import create_app

    fastapi_app = create_app(
        default_version=version,
        model=model,
        config_path=config,
        showcase_dir=showcase_dir,
        static_dir=static_dir,
    )
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    app()
