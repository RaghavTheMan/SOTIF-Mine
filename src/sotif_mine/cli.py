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
from sotif_mine.config import get_settings
from sotif_mine.eval import build_eval_oracle
from sotif_mine.geometry import build_runtime_conflicts, get_geometry_backend
from sotif_mine.ingest import (
    NUSCENES_MINI_URL,
    DownloadAuthRequiredError,
    download_archive,
    extract_selective,
    ingest_dual_stores,
)
from sotif_mine.perception import run_rtdetr_detection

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


if __name__ == "__main__":
    app()
