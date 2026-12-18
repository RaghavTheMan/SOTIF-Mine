"""Core path configuration and runtime/eval isolation boundaries."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_EXTRACTED_DIR: Path = PROJECT_ROOT / "data" / "extracted"
RUNTIME_DIR: Path = PROJECT_ROOT / "data" / "runtime"
RUNTIME_DB_PATH: Path = RUNTIME_DIR / "sotif_runtime.duckdb"
LANCE_DIR: Path = RUNTIME_DIR / "sotif_vectors.lance"
EVAL_DIR: Path = PROJECT_ROOT / "eval"
EVAL_DB_PATH: Path = EVAL_DIR / "sotif_eval.duckdb"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

OLLAMA_BASE_URL: str = os.environ.get("SOTIF_OLLAMA_URL", "http://127.0.0.1:11434")
RUNTIME_FORBIDDEN_DIRS: tuple[Path, ...] = (EVAL_DIR,)


class Settings(BaseModel):
    """Runtime and evaluation path configuration."""

    project_root: Path = Field(default=PROJECT_ROOT)
    data_raw_dir: Path = Field(default=DATA_RAW_DIR)
    data_extracted_dir: Path = Field(default=DATA_EXTRACTED_DIR)
    runtime_dir: Path = Field(default=RUNTIME_DIR)
    runtime_db_path: Path = Field(default=RUNTIME_DB_PATH)
    lance_dir: Path = Field(default=LANCE_DIR)
    eval_dir: Path = Field(default=EVAL_DIR)
    eval_db_path: Path = Field(default=EVAL_DB_PATH)
    experiments_dir: Path = Field(default=EXPERIMENTS_DIR)
    ollama_base_url: str = Field(
        default_factory=lambda: os.environ.get("SOTIF_OLLAMA_URL", OLLAMA_BASE_URL)
    )


@dataclass(frozen=True)
class VersionedPaths:
    """Resolved version-scoped extracted, runtime, and isolated eval artifact paths."""

    version: str
    scope: str
    extracted_root: Path
    runtime_dir: Path
    runtime_db_path: Path
    lance_dir: Path
    verifier_cache_dir: Path
    eval_dir: Path
    eval_db_path: Path


def _sanitize_version_scope(version: str) -> str:
    """Normalize a dataset version (e.g. `v1.0-trainval`) into a safe directory scope."""
    stripped = version.strip()
    if stripped.startswith("v1.0-"):
        stripped = stripped[len("v1.0-") :]
    sanitized = re.sub(r"[^a-z0-9_-]+", "_", stripped.lower()).strip("_-")
    if not sanitized:
        raise ValueError(f"Invalid dataset version for path scoping: {version!r}")
    return sanitized


def resolve_version_paths(
    version: str,
    settings: Settings | None = None,
) -> VersionedPaths:
    """Resolve version-scoped runtime and eval paths while preserving v1.0-mini defaults."""
    cfg = settings if settings is not None else get_settings()
    extracted_root = cfg.data_extracted_dir / version
    if version == "v1.0-mini":
        return VersionedPaths(
            version=version,
            scope="mini",
            extracted_root=extracted_root,
            runtime_dir=cfg.runtime_dir,
            runtime_db_path=cfg.runtime_db_path,
            lance_dir=cfg.lance_dir,
            verifier_cache_dir=cfg.runtime_dir / "verifier_cache",
            eval_dir=cfg.eval_dir,
            eval_db_path=cfg.eval_db_path,
        )

    scope = _sanitize_version_scope(version)
    rt_dir = cfg.runtime_dir / scope
    ev_dir = cfg.eval_dir / scope
    return VersionedPaths(
        version=version,
        scope=scope,
        extracted_root=extracted_root,
        runtime_dir=rt_dir,
        runtime_db_path=rt_dir / "sotif_runtime.duckdb",
        lance_dir=rt_dir / "sotif_vectors.lance",
        verifier_cache_dir=rt_dir / "verifier_cache",
        eval_dir=ev_dir,
        eval_db_path=ev_dir / "sotif_eval.duckdb",
    )


def assert_runtime_path_allowed(path: Path) -> Path:
    """Guard against runtime code opening files inside isolated eval directories."""
    resolved = path.resolve()
    for forbidden in RUNTIME_FORBIDDEN_DIRS:
        forbidden_resolved = forbidden.resolve()
        if resolved == forbidden_resolved or forbidden_resolved in resolved.parents:
            raise PermissionError(
                f"Runtime leakage guard blocked access to forbidden eval path: {resolved}"
            )
    return resolved


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment overrides."""
    return Settings()
