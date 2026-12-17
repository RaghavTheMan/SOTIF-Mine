"""Radar adapter protocol, nuScenes 18-field binary PCD parser, and 4D readiness."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

RADAR_18_FIELDS: tuple[str, ...] = (
    "x",
    "y",
    "z",
    "dyn_prop",
    "id",
    "rcs",
    "vx",
    "vy",
    "vx_comp",
    "vy_comp",
    "is_quality_valid",
    "ambig_state",
    "x_rms",
    "y_rms",
    "invalid_state",
    "pdh0",
    "vx_rms",
    "vy_rms",
)

_PCD_DTYPE_MAP: dict[tuple[str, int], str] = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("I", 1): "<i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
    ("I", 8): "<i8",
    ("U", 1): "<u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("U", 8): "<u8",
}


@dataclass(frozen=True)
class RadarPointBatch:
    """Normalized radar point cloud batch preserving all 18 nuScenes fields + 4D elevation."""

    fields: dict[str, np.ndarray]
    elevation_deg: np.ndarray | None
    num_points: int
    is_4d: bool


@runtime_checkable
class RadarAdapter(Protocol):
    """Protocol for dataset-specific radar point cloud adapters."""

    dataset_format: str
    supports_elevation: bool

    def read_points(self, file_path: Path) -> RadarPointBatch:
        """Read all raw radar points from `file_path` without lossy filtering."""
        ...


class NuScenesRadarAdapter:
    """Binary `.pcd` v0.7 reader preserving 100% of raw nuScenes 18-field radar points."""

    dataset_format: str = "nuscenes_pcd_v0.7"
    supports_elevation: bool = False

    def read_points(self, file_path: Path) -> RadarPointBatch:
        """Parse a nuScenes binary `.pcd` file without filtering invalid/ambiguous points."""
        raw = file_path.read_bytes()
        header_lines: list[str] = []
        pos = 0
        data_mode: str | None = None

        while pos < len(raw):
            nl = raw.find(b"\n", pos)
            if nl == -1:
                line = raw[pos:].decode("ascii", errors="strict").strip()
                pos = len(raw)
            else:
                line = raw[pos:nl].decode("ascii", errors="strict").strip()
                pos = nl + 1

            if not line or line.startswith("#"):
                continue
            header_lines.append(line)
            if line.upper().startswith("DATA "):
                parts = line.split()
                data_mode = parts[1].lower() if len(parts) > 1 else None
                break

        if data_mode != "binary":
            raise ValueError(f"Expected DATA binary in {file_path}, got {data_mode!r}")

        meta: dict[str, list[str]] = {}
        for line in header_lines:
            tokens = line.split()
            meta[tokens[0].upper()] = tokens[1:]

        fields = meta.get("FIELDS")
        sizes_raw = meta.get("SIZE")
        types_raw = meta.get("TYPE")
        points_raw = meta.get("POINTS")
        if not (fields and sizes_raw and types_raw and points_raw):
            raise ValueError(f"Incomplete PCD header in {file_path}: keys={sorted(meta.keys())}")

        sizes = [int(s) for s in sizes_raw]
        types = [t.upper() for t in types_raw]
        counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
        num_points = int(points_raw[0])

        if not (len(fields) == len(sizes) == len(types) == len(counts)):
            raise ValueError(f"Mismatched PCD header field metadata in {file_path}")
        if any(c != 1 for c in counts):
            raise ValueError(f"Unsupported non-unit PCD COUNT in {file_path}: {counts}")

        missing = [f for f in RADAR_18_FIELDS if f not in fields]
        if missing:
            raise ValueError(f"Missing required nuScenes radar fields in {file_path}: {missing}")

        dtype_spec: list[tuple[str, str]] = []
        for fname, ftype, fsize in zip(fields, types, sizes, strict=True):
            np_fmt = _PCD_DTYPE_MAP.get((ftype, fsize))
            if np_fmt is None:
                raise ValueError(
                    f"Unsupported PCD field type/size ({ftype}, {fsize}) for {fname} in {file_path}"
                )
            dtype_spec.append((fname, np_fmt))

        struct_dtype = np.dtype(dtype_spec, align=False)
        payload = raw[pos:]
        expected_bytes = num_points * struct_dtype.itemsize
        if len(payload) < expected_bytes:
            raise ValueError(
                f"Truncated PCD payload in {file_path}: got {len(payload)} bytes, "
                f"expected {expected_bytes} bytes for {num_points} points."
            )

        if num_points == 0:
            out_fields = {
                fname: np.empty(0, dtype=struct_dtype[fname]) for fname in RADAR_18_FIELDS
            }
            return RadarPointBatch(
                fields=out_fields,
                elevation_deg=None,
                num_points=0,
                is_4d=False,
            )

        arr = np.frombuffer(payload, dtype=struct_dtype, count=num_points)
        # nuScenes encodes an empty radar sweep as POINTS 1 with NaN in the first point.
        has_nan_sentinel = any(
            bool(np.isnan(arr[fname][0]))
            for fname in RADAR_18_FIELDS
            if np.issubdtype(struct_dtype[fname], np.floating)
        )
        if has_nan_sentinel:
            out_fields = {
                fname: np.empty(0, dtype=struct_dtype[fname]) for fname in RADAR_18_FIELDS
            }
            return RadarPointBatch(
                fields=out_fields,
                elevation_deg=None,
                num_points=0,
                is_4d=False,
            )

        out_fields = {fname: np.ascontiguousarray(arr[fname]) for fname in RADAR_18_FIELDS}
        return RadarPointBatch(
            fields=out_fields,
            elevation_deg=None,
            num_points=num_points,
            is_4d=False,
        )


class FourDRadarAdapterBase(ABC):
    """Reference adapter interface for future 4D imaging radar corpora (VoD / TJ4DRadSet).

    Subclasses populate all 18 nuScenes-compatible columns (mapping unavailable
    hardware diagnostics like `pdh0` or `ambig_state` to neutral defaults) and
    compute true `elevation_deg = np.degrees(np.arctan2(z, np.hypot(x, y)))`
    when native 3D radar elevation angle is measured.
    """

    dataset_format: str = "4d_imaging_radar_v1"
    supports_elevation: bool = True

    @staticmethod
    def compute_elevation_deg(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Compute elevation angle in degrees from sensor-frame Cartesian `(x, y, z)`."""
        horiz = np.hypot(x, y)
        return np.degrees(np.arctan2(z, horiz)).astype(np.float32)

    @abstractmethod
    def read_points(self, file_path: Path) -> RadarPointBatch:
        """Read 4D radar frame returning `is_4d=True` and populated `elevation_deg`."""
