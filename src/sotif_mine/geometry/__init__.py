"""Deterministic 3D-radar-to-2D-camera geometry, clustering, and conflict engine."""

from sotif_mine.geometry.base import (
    CameraIntrinsics,
    ConflictMatchResult,
    GeometryBackend,
    ProjectedRadarPoints,
    RigidTransform,
    get_geometry_backend,
)
from sotif_mine.geometry.clustering import RadarCluster, build_radar_clusters_for_frame
from sotif_mine.geometry.conflicts import RuntimeConflictSummary, build_runtime_conflicts
from sotif_mine.geometry.cpp_backend import CppGeometryBackend, is_cpp_extension_available
from sotif_mine.geometry.numpy_backend import NumPyGeometryBackend

__all__ = [
    "CameraIntrinsics",
    "ConflictMatchResult",
    "CppGeometryBackend",
    "GeometryBackend",
    "NumPyGeometryBackend",
    "ProjectedRadarPoints",
    "RadarCluster",
    "RigidTransform",
    "RuntimeConflictSummary",
    "build_radar_clusters_for_frame",
    "build_runtime_conflicts",
    "get_geometry_backend",
    "is_cpp_extension_available",
]
