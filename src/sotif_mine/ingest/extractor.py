"""Selective streaming tar extractor for nuScenes keyframes and metadata."""

from __future__ import annotations

import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import psutil


@dataclass(frozen=True)
class ExtractionSummary:
    """Counts and memory telemetry produced by selective tar extraction."""

    dest_dir: Path
    version: str
    skipped_existing: bool
    meta_files: int
    camera_files: int
    radar_files: int
    skipped_files: int
    extracted_bytes: int
    peak_rss_mb: float


def _normalize_member_path(member_name: str) -> str | None:
    """Normalize tar member path and reject unsafe or traversal paths."""
    normalized = member_name.replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.rstrip("/")
    if not normalized or normalized.startswith("/"):
        return None
    parts = PurePosixPath(normalized).parts
    if any(part in ("..", "") for part in parts):
        return None
    return "/".join(parts)


def _classify_member(clean_path: str, version: str) -> str | None:
    """Return `'meta'`, `'camera'`, `'radar'`, or `None` if excluded."""
    parts = clean_path.split("/")
    if len(parts) == 2 and parts[0] == version and parts[1].endswith(".json"):
        return "meta"
    if len(parts) >= 3 and parts[0] == "samples":
        channel = parts[1]
        if channel.startswith("CAM_"):
            return "camera"
        if channel.startswith("RADAR_"):
            return "radar"
    return None


def should_extract_member(member_name: str, version: str) -> bool:
    """Return True only for `<version>/*.json`, `samples/CAM_*/*`, and `samples/RADAR_*/*`."""
    clean = _normalize_member_path(member_name)
    if clean is None:
        return False
    return _classify_member(clean, version) is not None


def _current_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def _existing_extraction_counts(dest_dir: Path, version: str) -> tuple[int, int, int] | None:
    version_dir = dest_dir / version
    cam_front = dest_dir / "samples" / "CAM_FRONT"
    radar_front = dest_dir / "samples" / "RADAR_FRONT"
    if not ((version_dir / "scene.json").is_file() and cam_front.is_dir() and radar_front.is_dir()):
        return None
    if not any(cam_front.iterdir()) or not any(radar_front.iterdir()):
        return None

    meta_count = sum(1 for p in version_dir.glob("*.json") if p.is_file())
    cam_count = sum(
        1
        for d in (dest_dir / "samples").glob("CAM_*")
        if d.is_dir()
        for p in d.iterdir()
        if p.is_file()
    )
    radar_count = sum(
        1
        for d in (dest_dir / "samples").glob("RADAR_*")
        if d.is_dir()
        for p in d.iterdir()
        if p.is_file()
    )
    return meta_count, cam_count, radar_count


def extract_selective(
    archive_path: Path,
    dest_dir: Path,
    version: str,
    force: bool = False,
) -> ExtractionSummary:
    """Stream-extract only `<version>/*.json`, `samples/CAM_*`, and `samples/RADAR_*`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    peak_rss = _current_rss_mb()

    if not force:
        existing = _existing_extraction_counts(dest_dir, version)
        if existing is not None:
            meta_count, cam_count, radar_count = existing
            return ExtractionSummary(
                dest_dir=dest_dir,
                version=version,
                skipped_existing=True,
                meta_files=meta_count,
                camera_files=cam_count,
                radar_files=radar_count,
                skipped_files=0,
                extracted_bytes=0,
                peak_rss_mb=round(peak_rss, 2),
            )

    meta_files = 0
    camera_files = 0
    radar_files = 0
    skipped_files = 0
    extracted_bytes = 0
    dest_resolved = dest_dir.resolve()

    with tarfile.open(archive_path, mode="r|gz") as tf:
        for member in tf:
            if not member.isreg():
                continue
            clean = _normalize_member_path(member.name)
            kind = _classify_member(clean, version) if clean is not None else None
            if kind is None or clean is None:
                skipped_files += 1
                continue

            target = (dest_dir / clean).resolve()
            if dest_resolved not in target.parents:
                skipped_files += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)

            src = tf.extractfile(member)
            if src is None:
                skipped_files += 1
                continue
            with src, target.open("wb") as out_f:
                shutil.copyfileobj(src, out_f, length=1024 * 1024)

            extracted_bytes += member.size
            if kind == "meta":
                meta_files += 1
            elif kind == "camera":
                camera_files += 1
            elif kind == "radar":
                radar_files += 1

            if (meta_files + camera_files + radar_files) % 500 == 0:
                peak_rss = max(peak_rss, _current_rss_mb())

    peak_rss = max(peak_rss, _current_rss_mb())
    return ExtractionSummary(
        dest_dir=dest_dir,
        version=version,
        skipped_existing=False,
        meta_files=meta_files,
        camera_files=camera_files,
        radar_files=radar_files,
        skipped_files=skipped_files,
        extracted_bytes=extracted_bytes,
        peak_rss_mb=round(peak_rss, 2),
    )
