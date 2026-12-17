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
from sotif_mine.config import get_settings
from sotif_mine.eval import build_eval_oracle
from sotif_mine.geometry import build_runtime_conflicts, get_geometry_backend
from sotif_mine.indexing import (
    DEFAULT_MAX_ROIS_PER_FRAME,
    DEFAULT_SIGLIP_MODEL_ID,
    index_siglip_embeddings,
)
from sotif_mine.ingest import (
    NUSCENES_MINI_URL,
    DownloadAuthRequiredError,
    download_archive,
    extract_selective,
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


@app.command()
def ingest(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini).")
    ] = "v1.0-mini",
    archive: Annotated[
        Path | None, typer.Option(help="Optional path to an already downloaded .tgz archive.")
    ] = None,
    skip_download: Annotated[
        bool,
        typer.Option(help="Skip downloading and use existing archive or extracted files."),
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
    extracted_root = settings.data_extracted_dir / version
    archive_path = archive if archive is not None else settings.data_raw_dir / f"{version}.tgz"

    if not skip_download and archive is None:
        if version != "v1.0-mini":
            if not archive_path.is_file():
                typer.echo(
                    f"Archive {archive_path} not found. "
                    "Provide --archive or place it in data/raw/.",
                    err=True,
                )
                raise typer.Exit(code=2)
        else:
            try:
                archive_path = download_archive(NUSCENES_MINI_URL, archive_path)
            except DownloadAuthRequiredError as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(code=2) from exc

    if not archive_path.is_file() and not (extracted_root / version / "scene.json").is_file():
        typer.echo(
            f"Neither archive ({archive_path}) nor extracted metadata ({extracted_root}) exists.",
            err=True,
        )
        raise typer.Exit(code=2)

    extraction = extract_selective(
        archive_path=archive_path,
        dest_dir=extracted_root,
        version=version,
        force=force_extract,
    )
    ingest_summary = ingest_dual_stores(
        extracted_root=extracted_root,
        runtime_db_path=settings.runtime_db_path,
        eval_db_path=settings.eval_db_path,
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
            "runtime": asdict(ingest_summary.runtime),
            "eval": asdict(ingest_summary.eval),
            "peak_rss_mb": max(extraction.peak_rss_mb, ingest_summary.peak_rss_mb),
        },
    }
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def detect(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini).")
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
) -> None:
    """Run Stage 1 frozen 2D object detection over camera keyframes."""
    settings = get_settings()
    extracted_root = settings.data_extracted_dir / version
    summary = run_rtdetr_detection(
        extracted_root=extracted_root,
        runtime_db_path=settings.runtime_db_path,
        version=version,
        model_id=model_id,
        batch_size=batch_size,
        score_threshold=score_threshold,
        fp16=fp16,
        max_frames=max_frames,
    )
    typer.echo(json.dumps(asdict(summary), indent=2))


@app.command("build-conflicts")
def build_conflicts(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini).")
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
    backend = get_geometry_backend(prefer_cpp=prefer_cpp)
    runtime_summary = build_runtime_conflicts(
        runtime_db_path=settings.runtime_db_path,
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
            runtime_db_path=settings.runtime_db_path,
            eval_db_path=settings.eval_db_path,
            version=version,
            det_score_threshold=det_score_threshold,
            backend=backend,
        )
        payload["eval_oracle"] = asdict(oracle_summary)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def index(
    version: Annotated[
        str, typer.Option(help="nuScenes dataset version (e.g. v1.0-mini).")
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
) -> None:
    """Run Stage 1 frozen SigLIP2 indexing into disk-backed LanceDB."""
    settings = get_settings()
    extracted_root = settings.data_extracted_dir / version
    summary = index_siglip_embeddings(
        extracted_root=extracted_root,
        runtime_db_path=settings.runtime_db_path,
        lance_dir=settings.lance_dir,
        version=version,
        model_id=model_id,
        batch_size=batch_size,
        roi_batch_size=roi_batch_size,
        max_rois_per_frame=max_rois_per_frame,
        fp16=fp16,
        max_frames=max_frames,
        overwrite=overwrite,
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
        str, typer.Option(help="Dataset version filter (e.g. v1.0-mini).")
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
            lance_dir=settings.lance_dir,
            runtime_db_path=settings.runtime_db_path,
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
        sql = SqlTelemetryRetriever(runtime_db_path=settings.runtime_db_path)
        hits = sql.search(tf, top_k=top_k)
    elif mode_norm == "hybrid":
        hyb = HybridRetriever(
            runtime_db_path=settings.runtime_db_path,
            lance_dir=settings.lance_dir,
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
        str, typer.Option(help="Dataset version filter (e.g. v1.0-mini).")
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
    extracted_root = settings.data_extracted_dir / version
    pipeline = AgenticTriagePipeline(
        runtime_db_path=settings.runtime_db_path,
        lance_dir=settings.lance_dir,
        extracted_root=extracted_root,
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


if __name__ == "__main__":
    app()
