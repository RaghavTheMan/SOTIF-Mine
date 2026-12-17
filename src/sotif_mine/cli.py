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
from sotif_mine.ingest import (
    NUSCENES_MINI_URL,
    DownloadAuthRequiredError,
    download_archive,
    extract_selective,
    ingest_dual_stores,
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


if __name__ == "__main__":
    app()
