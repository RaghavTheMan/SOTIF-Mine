"""C++17 pybind11 implementation of the deterministic GeometryBackend protocol."""

from __future__ import annotations

from typing import Any

import numpy as np

from sotif_mine.geometry.base import (
    CameraIntrinsics,
    ConflictMatchResult,
    ProjectedRadarPoints,
    RigidTransform,
)

_cpp_ext: Any = None
_IMPORT_ERROR: ImportError | None = None

try:
    from sotif_mine.geometry import _sotif_geom_cpp as _loaded_ext

    _cpp_ext = _loaded_ext
except ImportError as exc:
    _IMPORT_ERROR = exc


def is_cpp_extension_available() -> bool:
    """Return True when the compiled `_sotif_geom_cpp` extension module is importable."""
    return _cpp_ext is not None


class CppGeometryBackend:
    """Drop-in C++17 pybind11 backend for 3D projection, clustering, and conflict matching."""

    backend_name: str = "cpp"

    def __init__(self) -> None:
        if _cpp_ext is None:
            raise ImportError(
                "Compiled C++17 extension '_sotif_geom_cpp' is not available on this platform."
            ) from _IMPORT_ERROR

    def quaternion_to_rotation_matrix(self, quat_wxyz: np.ndarray) -> np.ndarray:
        """Convert scalar-first quaternion `[w, x, y, z]` to a 3x3 rotation matrix."""
        return _cpp_ext.quaternion_to_rotation_matrix(quat_wxyz)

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
        """Project radar points through the full timestamp-compensated nuScenes SE(3) chain."""
        res = _cpp_ext.project_radar_to_camera(
            points_xyz,
            vel_xy_comp,
            radar_to_ego.translation,
            radar_to_ego.rotation_quat,
            ego_radar_to_global.translation,
            ego_radar_to_global.rotation_quat,
            ego_cam_to_global.translation,
            ego_cam_to_global.rotation_quat,
            cam_to_ego.translation,
            cam_to_ego.rotation_quat,
            intrinsics.k_matrix,
            intrinsics.width,
            intrinsics.height,
            min_depth,
            border_margin,
        )
        return ProjectedRadarPoints(*res)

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
        """Project global 3D nuScenes boxes to near-plane-clipped 2D `[x1, y1, x2, y2]` boxes."""
        return _cpp_ext.project_boxes_3d_to_2d(
            centers_global,
            sizes_wlh,
            quats_wxyz,
            ego_cam_to_global.translation,
            ego_cam_to_global.rotation_quat,
            cam_to_ego.translation,
            cam_to_ego.rotation_quat,
            intrinsics.k_matrix,
            intrinsics.width,
            intrinsics.height,
            min_depth,
        )

    def cluster_radar_points(
        self,
        ego_xy: np.ndarray,
        vel_xy: np.ndarray,
        eps_xy: float = 2.0,
        eps_vel: float = 2.0,
    ) -> np.ndarray:
        """Assign deterministic connected-component cluster IDs (`0..K-1`) to radar points."""
        return _cpp_ext.cluster_radar_points(ego_xy, vel_xy, eps_xy, eps_vel)

    def match_clusters_to_boxes_2d(
        self,
        cluster_uv: np.ndarray,
        boxes_xyxy: np.ndarray,
        margin_px: float = 20.0,
    ) -> ConflictMatchResult:
        """Match radar clusters `(u, v)` to 2D boxes within `margin_px` (many-to-one allowed)."""
        res = _cpp_ext.match_clusters_to_boxes_2d(cluster_uv, boxes_xyxy, margin_px)
        return ConflictMatchResult(*res)

    def compute_iou_matrix(
        self,
        boxes_a: np.ndarray,
        boxes_b: np.ndarray,
    ) -> np.ndarray:
        """Compute pairwise 2D IoU matrix of shape `(len(boxes_a), len(boxes_b))`."""
        return _cpp_ext.compute_iou_matrix(boxes_a, boxes_b)
