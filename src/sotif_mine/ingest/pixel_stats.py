"""Deterministic camera image pixel statistics (no VLM/caption heuristics)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CameraPixelStats:
    """Observable per-frame camera image quality & exposure statistics."""

    width: int
    height: int
    mean_luma: float
    glare_ratio: float
    dark_pixel_ratio: float
    blur_laplacian: float


def compute_camera_pixel_stats(image_path: Path) -> CameraPixelStats:
    """Compute luma, glare, dark-pixel ratio, and Laplacian variance for an image."""
    with Image.open(image_path) as img:
        width, height = img.size
        gray = np.asarray(img.convert("L"), dtype=np.float32)

    mean_luma = float(gray.mean()) if gray.size > 0 else 0.0
    glare_ratio = float((gray >= 245.0).mean()) if gray.size > 0 else 0.0
    dark_pixel_ratio = float((gray <= 30.0).mean()) if gray.size > 0 else 0.0

    if height >= 3 and width >= 3:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        blur_laplacian = float(np.var(lap))
    else:
        blur_laplacian = 0.0

    return CameraPixelStats(
        width=width,
        height=height,
        mean_luma=mean_luma,
        glare_ratio=glare_ratio,
        dark_pixel_ratio=dark_pixel_ratio,
        blur_laplacian=blur_laplacian,
    )
