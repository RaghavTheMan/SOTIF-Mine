"""Command-line entry point for SOTIF-Mine."""

from __future__ import annotations

import json
import sys

import duckdb
import httpx
import lancedb
import torch
import typer

from sotif_mine import __version__
from sotif_mine.config import get_settings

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


if __name__ == "__main__":
    app()
