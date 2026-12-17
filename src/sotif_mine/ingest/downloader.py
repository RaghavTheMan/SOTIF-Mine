"""Streaming archive downloader with immediate HTTP 401/403 bailout."""

from __future__ import annotations

from pathlib import Path

import httpx

NUSCENES_MINI_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
GZIP_MAGIC = b"\x1f\x8b"


class DownloadAuthRequiredError(RuntimeError):
    """Raised immediately when an archive URL returns HTTP 401 or 403."""


def _has_gzip_magic(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(2) == GZIP_MAGIC


def download_archive(
    url: str,
    dest_path: Path,
    client: httpx.Client | None = None,
    chunk_bytes: int = 1024 * 1024,
) -> Path:
    """Download an archive to `dest_path` using streaming 1 MiB chunks.

    Never retries on HTTP 401/403; raises `DownloadAuthRequiredError` immediately.
    Skips download if `dest_path` already exists, is non-empty, passes gzip magic
    check, and (if reachable) matches remote `Content-Length`.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    active_client = (
        httpx.Client(follow_redirects=True, timeout=60.0) if owns_client else client
    )
    assert active_client is not None

    try:
        if dest_path.exists() and dest_path.stat().st_size > 0 and _has_gzip_magic(dest_path):
            expected_len: int | None = None
            try:
                head_resp = active_client.head(url, timeout=15.0)
                if head_resp.status_code in (401, 403):
                    # Existing valid archive on disk can still be used offline.
                    return dest_path
                if head_resp.status_code == 200 and "content-length" in head_resp.headers:
                    expected_len = int(head_resp.headers["content-length"])
            except httpx.HTTPError:
                return dest_path

            if expected_len is None or dest_path.stat().st_size == expected_len:
                return dest_path

        part_path = dest_path.with_suffix(dest_path.suffix + ".part")
        if part_path.exists():
            part_path.unlink()

        with active_client.stream("GET", url) as resp:
            if resp.status_code in (401, 403):
                raise DownloadAuthRequiredError(
                    f"Direct download returned HTTP {resp.status_code} for {url}. "
                    f"Please download the archive via browser into {dest_path}."
                )
            resp.raise_for_status()

            content_length_hdr = resp.headers.get("content-length")
            expected_bytes = int(content_length_hdr) if content_length_hdr else None
            downloaded = 0

            with part_path.open("wb") as out_f:
                for chunk in resp.iter_bytes(chunk_size=chunk_bytes):
                    if chunk:
                        out_f.write(chunk)
                        downloaded += len(chunk)

        if expected_bytes is not None and downloaded != expected_bytes:
            part_path.unlink(missing_ok=True)
            raise OSError(
                f"Incomplete download for {url}: got {downloaded} bytes, "
                f"expected {expected_bytes} bytes."
            )
        if not _has_gzip_magic(part_path):
            part_path.unlink(missing_ok=True)
            raise OSError(f"Downloaded file from {url} is not a valid gzip archive.")

        part_path.replace(dest_path)
        return dest_path
    finally:
        if owns_client:
            active_client.close()
