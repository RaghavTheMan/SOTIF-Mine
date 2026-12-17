"""Swappable GeometryBackend protocol, datatypes, and automatic backend selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class RigidTransform:
    """Rigid 3D SE(3) transform `(translation, rotation_quat)` with scalar-first `[w, x, y, z]`."""

    translation: np.ndarray
    rotation_quat: np.ndarray

    def __post_init__(self) -> None:
        t = np.asarray(self.translation, dtype=np.float64).reshape(3)
        q = np.asarray(self.rotation_quat, dtype=np.float64).reshape(4)
        object.__setattr__(self, "translation", np.ascontiguousarray(t))
        object.__setattr__(self, "rotation_quat", np.ascontiguousarray(q))


@dataclass(frozen=True)
class CameraIntrinsics:
    """Camera intrinsic 3x3 matrix and image dimensions."""

    k_matrix: np.ndarray
    width: int
    height: int

    def __post_init__(self) -> None:
        k = np.asarray(self.k_matrix, dtype=np.float64).reshape(3, 3)
        object.__setattr__(self, "k_matrix", np.ascontiguousarray(k))
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))


@dataclass(frozen=True)
class ProjectedRadarPoints:
    """Result of projecting radar points into a camera image and camera-time ego frame."""

    u: np.ndarray
    v: np.ndarray
    depth: np.ndarray
    in_frustum: np.ndarray
    points_cam: np.ndarray
    points_ego_cam: np.ndarray
    vel_ego_cam: np.ndarray


@dataclass(frozen=True)
class ConflictMatchResult:
    """Many-to-one matching between radar clusters and 2D camera detection boxes."""

    cluster_matched_box_idx: np.ndarray
    box_matched_cluster_idx: np.ndarray
    cluster_to_box_dist_px: np.ndarray


@runtime_checkable
class GeometryBackend(Protocol):
    """Protocol implemented by deterministic NumPy (M2) and C++17 pybind11 (M7) backends."""

    backend_name: str

    def quaternion_to_rotation_matrix(self, quat_wxyz: np.ndarray) -> np.ndarray:
        """Convert scalar-first quaternion `[w, x, y, z]` to a 3x3 rotation matrix."""
        ...

    def project_radar_to_camera(
        self,
        points_xyz: np.ndarray,
        vel_xy_comp: np.ndarray,
        radar_to_ego: RigidTransform,
        ego_radar_to_global: RigidTransform,
        ego_cam_to_global: RigidTransform,
        cam_to_ego: RigidTransform,
        intrinsics: CameraIntrinsics,
        min_depth: float = 1.0,
        border_margin: float = 1.0,
    ) -> ProjectedRadarPoints:
        """Project radar points via `Radar(t_r) -> Ego(t_r) -> Global -> Ego(t_c) -> Cam(t_c)`."""
        ...

    def project_boxes_3d_to_2d(
        self,
        centers_global: np.ndarray,
        sizes_wlh: np.ndarray,
        quats_wxyz: np.ndarray,
        ego_cam_to_global: RigidTransform,
        cam_to_ego: RigidTransform,
        intrinsics: CameraIntrinsics,
        min_depth: float = 0.1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project global 3D boxes to camera-clipped 2D `[x1, y1, x2, y2]` boxes."""
        ...

    def cluster_radar_points(
        self,
        ego_xy: np.ndarray,
        vel_xy: np.ndarray,
        eps_xy: float = 2.0,
        eps_vel: float = 2.0,
    ) -> np.ndarray:
        """Assign deterministic connected-component cluster IDs (`0..K-1`) to radar points."""
        ...

    def match_clusters_to_boxes_2d(
        self,
        cluster_uv: np.ndarray,
        boxes_xyxy: np.ndarray,
        margin_px: float = 20.0,
    ) -> ConflictMatchResult:
        """Match radar cluster centroids `(u, v)` against 2D boxes within `margin_px`."""
        ...

    def compute_iou_matrix(
        self,
        boxes_a: np.ndarray,
        boxes_b: np.ndarray,
    ) -> np.ndarray:
        """Compute pairwise 2D IoU matrix of shape `(len(boxes_a), len(boxes_b))`."""
        ...


def get_geometry_backend(prefer_cpp: bool = True) -> GeometryBackend:
    """Return `CppGeometryBackend` if compiled and preferred, else `NumPyGeometryBackend`."""
    if prefer_cpp:
        try:
            from sotif_mine.geometry.cpp_backend import CppGeometryBackend

            return CppGeometryBackend()
        except (ImportError, ModuleNotFoundError):
            pass
    from sotif_mine.geometry.numpy_backend import NumPyGeometryBackend

    return NumPyGeometryBackend()
