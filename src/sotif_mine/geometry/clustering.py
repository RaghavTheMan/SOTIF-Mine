"""Deterministic radar point clustering and physical telemetry aggregation."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from sotif_mine.geometry.base import GeometryBackend, get_geometry_backend


@dataclass(frozen=True)
class RadarCluster:
    """Deterministic radar cluster projected into a camera frame."""

    cluster_id: str
    sample_data_token: str
    sample_token: str
    scene_token: str
    dataset_version: str
    camera_channel: str
    radar_channel: str
    cluster_point_count: int
    valid_point_count: int
    invalid_point_count: int
    ambig_valid_count: int
    u_center: float
    v_center: float
    u_min: float
    v_min: float
    u_max: float
    v_max: float
    depth_m: float
    range_m: float
    ego_x: float
    ego_y: float
    ego_z: float
    vx_comp_ego: float
    vy_comp_ego: float
    speed_comp_mps: float
    radial_vel_mps: float
    mean_rcs: float
    max_rcs: float
    dominant_dyn_prop: int
    dominant_invalid_state: int
    dominant_ambig_state: int
    member_point_refs_json: str

    def to_row(self) -> dict[str, object]:
        """Convert cluster dataclass into a DuckDB-insertable dictionary."""
        return {
            "cluster_id": self.cluster_id,
            "sample_data_token": self.sample_data_token,
            "sample_token": self.sample_token,
            "scene_token": self.scene_token,
            "dataset_version": self.dataset_version,
            "camera_channel": self.camera_channel,
            "radar_channel": self.radar_channel,
            "cluster_point_count": self.cluster_point_count,
            "valid_point_count": self.valid_point_count,
            "invalid_point_count": self.invalid_point_count,
            "ambig_valid_count": self.ambig_valid_count,
            "u_center": self.u_center,
            "v_center": self.v_center,
            "u_min": self.u_min,
            "v_min": self.v_min,
            "u_max": self.u_max,
            "v_max": self.v_max,
            "depth_m": self.depth_m,
            "range_m": self.range_m,
            "ego_x": self.ego_x,
            "ego_y": self.ego_y,
            "ego_z": self.ego_z,
            "vx_comp_ego": self.vx_comp_ego,
            "vy_comp_ego": self.vy_comp_ego,
            "speed_comp_mps": self.speed_comp_mps,
            "radial_vel_mps": self.radial_vel_mps,
            "mean_rcs": self.mean_rcs,
            "max_rcs": self.max_rcs,
            "dominant_dyn_prop": self.dominant_dyn_prop,
            "dominant_invalid_state": self.dominant_invalid_state,
            "dominant_ambig_state": self.dominant_ambig_state,
            "member_point_refs_json": self.member_point_refs_json,
        }


def _deterministic_int_mode(values: np.ndarray) -> int:
    counts = Counter(int(v) for v in values.tolist())
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


def _deterministic_str_mode(values: list[str]) -> str:
    counts = Counter(values)
    return min(counts.items(), key=lambda item: (-item[1], item[0]))[0]


def build_radar_clusters_for_frame(
    camera_sd_token: str,
    sample_token: str,
    scene_token: str,
    dataset_version: str,
    camera_channel: str,
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    points_ego_cam: np.ndarray,
    vel_ego_cam: np.ndarray,
    rcs: np.ndarray,
    dyn_prop: np.ndarray,
    invalid_state: np.ndarray,
    ambig_state: np.ndarray,
    radar_sd_tokens: list[str],
    point_indices: np.ndarray,
    radar_channels: list[str],
    eps_xy: float = 2.0,
    eps_vel: float = 2.0,
    backend: GeometryBackend | None = None,
) -> list[RadarCluster]:
    """Cluster in-frustum radar points for a single camera frame and aggregate telemetry."""
    n = int(len(u))
    if n == 0:
        return []

    geom = backend if backend is not None else get_geometry_backend(prefer_cpp=True)
    ego_pts = np.asarray(points_ego_cam, dtype=np.float64).reshape(n, 3)
    ego_vel = np.asarray(vel_ego_cam, dtype=np.float64).reshape(n, 2)

    labels = geom.cluster_radar_points(
        ego_pts[:, :2],
        ego_vel,
        eps_xy=eps_xy,
        eps_vel=eps_vel,
    )

    u_arr = np.asarray(u, dtype=np.float64).reshape(n)
    v_arr = np.asarray(v, dtype=np.float64).reshape(n)
    depth_arr = np.asarray(depth, dtype=np.float64).reshape(n)
    rcs_arr = np.asarray(rcs, dtype=np.float64).reshape(n)
    dyn_arr = np.asarray(dyn_prop, dtype=np.int64).reshape(n)
    inv_arr = np.asarray(invalid_state, dtype=np.int64).reshape(n)
    ambig_arr = np.asarray(ambig_state, dtype=np.int64).reshape(n)
    pt_idx_arr = np.asarray(point_indices, dtype=np.int64).reshape(n)

    unique_labels = np.unique(labels)
    prelim_clusters: list[dict[str, object]] = []

    for cid in unique_labels:
        mask = labels == cid
        idxs = np.flatnonzero(mask)
        inv_sub = inv_arr[idxs]
        valid_sub_mask = inv_sub == 0
        valid_count = int(np.sum(valid_sub_mask))
        total_count = int(idxs.size)
        invalid_count = total_count - valid_count
        ambig_valid_count = int(np.sum(ambig_arr[idxs] == 3))

        centroid_idxs = idxs[valid_sub_mask] if valid_count > 0 else idxs
        u_center = float(np.mean(u_arr[centroid_idxs]))
        v_center = float(np.mean(v_arr[centroid_idxs]))
        depth_m = float(np.mean(depth_arr[centroid_idxs]))
        ego_x = float(np.mean(ego_pts[centroid_idxs, 0]))
        ego_y = float(np.mean(ego_pts[centroid_idxs, 1]))
        ego_z = float(np.mean(ego_pts[centroid_idxs, 2]))
        vx_comp_ego = float(np.mean(ego_vel[centroid_idxs, 0]))
        vy_comp_ego = float(np.mean(ego_vel[centroid_idxs, 1]))

        range_m = float(np.hypot(ego_x, ego_y))
        speed_comp_mps = float(np.hypot(vx_comp_ego, vy_comp_ego))
        radial_vel_mps = float(
            (ego_x * vx_comp_ego + ego_y * vy_comp_ego) / max(range_m, 1e-6)
        )

        member_refs = sorted(
            [str(radar_sd_tokens[i]), int(pt_idx_arr[i])] for i in idxs.tolist()
        )
        chan_mode = _deterministic_str_mode([str(radar_channels[i]) for i in idxs.tolist()])

        prelim_clusters.append(
            {
                "radar_channel": chan_mode,
                "cluster_point_count": total_count,
                "valid_point_count": valid_count,
                "invalid_point_count": invalid_count,
                "ambig_valid_count": ambig_valid_count,
                "u_center": u_center,
                "v_center": v_center,
                "u_min": float(np.min(u_arr[idxs])),
                "v_min": float(np.min(v_arr[idxs])),
                "u_max": float(np.max(u_arr[idxs])),
                "v_max": float(np.max(v_arr[idxs])),
                "depth_m": depth_m,
                "range_m": range_m,
                "ego_x": ego_x,
                "ego_y": ego_y,
                "ego_z": ego_z,
                "vx_comp_ego": vx_comp_ego,
                "vy_comp_ego": vy_comp_ego,
                "speed_comp_mps": speed_comp_mps,
                "radial_vel_mps": radial_vel_mps,
                "mean_rcs": float(np.mean(rcs_arr[idxs])),
                "max_rcs": float(np.max(rcs_arr[idxs])),
                "dominant_dyn_prop": _deterministic_int_mode(dyn_arr[idxs]),
                "dominant_invalid_state": _deterministic_int_mode(inv_sub),
                "dominant_ambig_state": _deterministic_int_mode(ambig_arr[idxs]),
                "member_point_refs_json": json.dumps(member_refs),
            }
        )

    prelim_clusters.sort(
        key=lambda c: (
            round(float(c["depth_m"]), 4),
            round(float(c["u_center"]), 2),
            round(float(c["v_center"]), 2),
            str(c["member_point_refs_json"]),
        )
    )

    clusters: list[RadarCluster] = []
    for idx, item in enumerate(prelim_clusters):
        clusters.append(
            RadarCluster(
                cluster_id=f"{camera_sd_token}:c{idx:03d}",
                sample_data_token=camera_sd_token,
                sample_token=sample_token,
                scene_token=scene_token,
                dataset_version=dataset_version,
                camera_channel=camera_channel,
                radar_channel=str(item["radar_channel"]),
                cluster_point_count=int(item["cluster_point_count"]),
                valid_point_count=int(item["valid_point_count"]),
                invalid_point_count=int(item["invalid_point_count"]),
                ambig_valid_count=int(item["ambig_valid_count"]),
                u_center=float(item["u_center"]),
                v_center=float(item["v_center"]),
                u_min=float(item["u_min"]),
                v_min=float(item["v_min"]),
                u_max=float(item["u_max"]),
                v_max=float(item["v_max"]),
                depth_m=float(item["depth_m"]),
                range_m=float(item["range_m"]),
                ego_x=float(item["ego_x"]),
                ego_y=float(item["ego_y"]),
                ego_z=float(item["ego_z"]),
                vx_comp_ego=float(item["vx_comp_ego"]),
                vy_comp_ego=float(item["vy_comp_ego"]),
                speed_comp_mps=float(item["speed_comp_mps"]),
                radial_vel_mps=float(item["radial_vel_mps"]),
                mean_rcs=float(item["mean_rcs"]),
                max_rcs=float(item["max_rcs"]),
                dominant_dyn_prop=int(item["dominant_dyn_prop"]),
                dominant_invalid_state=int(item["dominant_invalid_state"]),
                dominant_ambig_state=int(item["dominant_ambig_state"]),
                member_point_refs_json=str(item["member_point_refs_json"]),
            )
        )
    return clusters
