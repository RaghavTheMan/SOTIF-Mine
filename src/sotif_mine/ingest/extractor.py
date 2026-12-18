"""Selective streaming tar extractor for nuScenes keyframes and metadata."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import psutil

_ARCHIVE_MANIFEST_NAME = ".extracted_archives.json"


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


def _stream_single_archive(
    archive_path: Path,
    dest_dir: Path,
    version: str,
    *,
    force: bool = False,
    progress_label: str | None = None,
) -> tuple[int, int, int, int, int, float]:
    """Stream-extract one `.tgz` archive, skipping identical existing files when `force=False`."""
    meta_files = 0
    camera_files = 0
    radar_files = 0
    skipped_files = 0
    extracted_bytes = 0
    peak_rss = _current_rss_mb()
    dest_resolved = dest_dir.resolve()
    label = progress_label or archive_path.name

    with tarfile.open(archive_path, mode="r|gz", bufsize=1024 * 1024) as tf:
        for member in tf:
            if not member.isreg():
                continue
            clean = _normalize_member_path(member.name)
            kind = _classify_member(clean, version) if clean is not None else None
            if kind is None or clean is None:
                skipped_files += 1
                if skipped_files % 25000 == 0:
                    peak_rss = max(peak_rss, _current_rss_mb())
                    print(
                        f"[extract:{label}] extracted={meta_files + camera_files + radar_files} "
                        f"skipped={skipped_files} rss={peak_rss:.0f}MB",
                        file=sys.stderr,
                    )
                continue

            target = (dest_dir / clean).resolve()
            if dest_resolved not in target.parents:
                skipped_files += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)

            if not force and target.is_file() and target.stat().st_size == member.size:
                if kind == "meta":
                    meta_files += 1
                elif kind == "camera":
                    camera_files += 1
                elif kind == "radar":
                    radar_files += 1
                continue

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

            total_kept = meta_files + camera_files + radar_files
            if total_kept % 2500 == 0:
                peak_rss = max(peak_rss, _current_rss_mb())
                print(
                    f"[extract:{label}] extracted={total_kept} "
                    f"(cam={camera_files}, rad={radar_files}) "
                    f"skipped={skipped_files} rss={peak_rss:.0f}MB",
                    file=sys.stderr,
                )

    peak_rss = max(peak_rss, _current_rss_mb())
    return meta_files, camera_files, radar_files, skipped_files, extracted_bytes, peak_rss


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

    meta_files, camera_files, radar_files, skipped_files, extracted_bytes, stream_rss = (
        _stream_single_archive(archive_path, dest_dir, version, force=force)
    )
    peak_rss = max(peak_rss, stream_rss)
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


def _load_archive_manifest(manifest_path: Path) -> dict[str, dict[str, int]]:
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
    except Exception:  # noqa: BLE001
        return {}
    return {}


def _write_archive_manifest(manifest_path: Path, data: dict[str, dict[str, int]]) -> None:
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def extract_selective_many(
    archive_paths: Sequence[Path],
    dest_dir: Path,
    version: str,
    force: bool = False,
) -> ExtractionSummary:
    """Resumably stream-extract multiple `.tgz` archives with per-archive completion tracking."""
    if not archive_paths:
        raise ValueError("archive_paths must contain at least one archive path.")
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dest_dir / _ARCHIVE_MANIFEST_NAME
    manifest = {} if force else _load_archive_manifest(manifest_path)

    total_meta = 0
    total_cam = 0
    total_rad = 0
    total_skipped = 0
    total_bytes = 0
    peak_rss = _current_rss_mb()
    all_skipped = True

    for archive_path in archive_paths:
        if not archive_path.is_file():
            raise FileNotFoundError(f"Archive not found: {archive_path}")
        size_bytes = int(archive_path.stat().st_size)
        key = archive_path.name
        cached = manifest.get(key)
        if not force and cached is not None and int(cached.get("size_bytes", -1)) == size_bytes:
            total_meta += int(cached.get("meta_files", 0))
            total_cam += int(cached.get("camera_files", 0))
            total_rad += int(cached.get("radar_files", 0))
            total_skipped += int(cached.get("skipped_files", 0))
            print(f"[extract:{key}] skipped_completed_archive (manifest hit)", file=sys.stderr)
            continue

        all_skipped = False
        print(f"[extract:{key}] streaming extraction starting...", file=sys.stderr)
        m_cnt, c_cnt, r_cnt, sk_cnt, ex_bytes, ar_rss = _stream_single_archive(
            archive_path,
            dest_dir,
            version,
            force=force,
            progress_label=key,
        )
        peak_rss = max(peak_rss, ar_rss)
        total_meta += m_cnt
        total_cam += c_cnt
        total_rad += r_cnt
        total_skipped += sk_cnt
        total_bytes += ex_bytes

        manifest[key] = {
            "size_bytes": size_bytes,
            "meta_files": m_cnt,
            "camera_files": c_cnt,
            "radar_files": r_cnt,
            "skipped_files": sk_cnt,
            "extracted_bytes": ex_bytes,
        }
        _write_archive_manifest(manifest_path, manifest)
        print(
            f"[extract:{key}] complete: meta={m_cnt}, cam={c_cnt}, rad={r_cnt}, skipped={sk_cnt}",
            file=sys.stderr,
        )

    return ExtractionSummary(
        dest_dir=dest_dir,
        version=version,
        skipped_existing=all_skipped,
        meta_files=total_meta,
        camera_files=total_cam,
        radar_files=total_rad,
        skipped_files=total_skipped,
        extracted_bytes=total_bytes,
        peak_rss_mb=round(peak_rss, 2),
    )
