"""Pure NumPy float64 implementation of the deterministic GeometryBackend protocol."""

from __future__ import annotations

from collections import deque

import numpy as np

from sotif_mine.geometry.base import (
    CameraIntrinsics,
    ConflictMatchResult,
    ProjectedRadarPoints,
    RigidTransform,
)

# nuScenes Box.corners() unit sign offsets for (l, w, h) axes:
# x = +-l/2, y = +-w/2, z = +-h/2.
_BOX_CORNER_SIGNS = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
    ],
    dtype=np.float64,
)

_BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


class NumPyGeometryBackend:
    """Reference float64 NumPy implementation for 3D projection, clustering, and matching."""

    backend_name: str = "numpy"

    def quaternion_to_rotation_matrix(self, quat_wxyz: np.ndarray) -> np.ndarray:
        """Convert scalar-first quaternion `[w, x, y, z]` to a 3x3 rotation matrix."""
        q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(q))
        if norm <= 0.0:
            raise ValueError("Cannot convert zero-norm quaternion to rotation matrix.")
        w, x, y, z = q / norm
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return np.array(
            [
                [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
                [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
                [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
            ],
            dtype=np.float64,
        )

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
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        vel = np.asarray(vel_xy_comp, dtype=np.float64).reshape(-1, 2)
        n = pts.shape[0]
        if vel.shape[0] != n:
            raise ValueError(
                f"Mismatched point ({n}) and velocity ({vel.shape[0]}) counts."
            )

        if n == 0:
            empty_1d = np.empty(0, dtype=np.float64)
            return ProjectedRadarPoints(
                u=empty_1d,
                v=empty_1d.copy(),
                depth=empty_1d.copy(),
                in_frustum=np.empty(0, dtype=bool),
                points_cam=np.empty((0, 3), dtype=np.float64),
                points_ego_cam=np.empty((0, 3), dtype=np.float64),
                vel_ego_cam=np.empty((0, 2), dtype=np.float64),
            )

        r_r2e = self.quaternion_to_rotation_matrix(radar_to_ego.rotation_quat)
        r_er2g = self.quaternion_to_rotation_matrix(ego_radar_to_global.rotation_quat)
        r_ec2g = self.quaternion_to_rotation_matrix(ego_cam_to_global.rotation_quat)
        r_c2e = self.quaternion_to_rotation_matrix(cam_to_ego.rotation_quat)

        # 1. Radar(t_r) -> Ego(t_r)
        p_ego_r = pts @ r_r2e.T + radar_to_ego.translation
        # 2. Ego(t_r) -> Global
        p_global = p_ego_r @ r_er2g.T + ego_radar_to_global.translation
        # 3. Global -> Ego(t_c)  (row @ R == (R.T @ col).T)
        p_ego_c = (p_global - ego_cam_to_global.translation) @ r_ec2g
        # 4. Ego(t_c) -> Camera(t_c)
        p_cam = (p_ego_c - cam_to_ego.translation) @ r_c2e

        # 5. Camera(t_c) -> Image(u, v)
        proj = p_cam @ intrinsics.k_matrix.T
        depth = np.ascontiguousarray(p_cam[:, 2], dtype=np.float64)
        safe_depth = np.where(depth > 1e-9, depth, np.nan)
        u = np.ascontiguousarray(proj[:, 0] / safe_depth, dtype=np.float64)
        v = np.ascontiguousarray(proj[:, 1] / safe_depth, dtype=np.float64)

        # 6. Frustum mask matching NuScenesExplorer.map_pointcloud_to_image conventions.
        in_frustum = (
            (depth > min_depth)
            & (u > border_margin)
            & (u < float(intrinsics.width) - border_margin)
            & (v > border_margin)
            & (v < float(intrinsics.height) - border_margin)
        )

        # 7. Velocity rotation: Radar(t_r) -> Ego(t_r) -> Global -> Ego(t_c).
        r_vel = r_ec2g.T @ r_er2g @ r_r2e
        vel_3d = np.column_stack((vel, np.zeros(n, dtype=np.float64)))
        vel_ego_c = np.ascontiguousarray((vel_3d @ r_vel.T)[:, :2], dtype=np.float64)

        return ProjectedRadarPoints(
            u=u,
            v=v,
            depth=depth,
            in_frustum=np.ascontiguousarray(in_frustum, dtype=bool),
            points_cam=np.ascontiguousarray(p_cam, dtype=np.float64),
            points_ego_cam=np.ascontiguousarray(p_ego_c, dtype=np.float64),
            vel_ego_cam=vel_ego_c,
        )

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
        centers = np.asarray(centers_global, dtype=np.float64).reshape(-1, 3)
        sizes = np.asarray(sizes_wlh, dtype=np.float64).reshape(-1, 3)
        quats = np.asarray(quats_wxyz, dtype=np.float64).reshape(-1, 4)
        m = centers.shape[0]

        if m == 0:
            return (
                np.empty((0, 4), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=bool),
            )

        r_ec2g = self.quaternion_to_rotation_matrix(ego_cam_to_global.rotation_quat)
        r_c2e = self.quaternion_to_rotation_matrix(cam_to_ego.rotation_quat)

        centers_ego = np.ascontiguousarray(
            (centers - ego_cam_to_global.translation) @ r_ec2g, dtype=np.float64
        )
        centers_cam = (centers_ego - cam_to_ego.translation) @ r_c2e
        depths = np.ascontiguousarray(centers_cam[:, 2], dtype=np.float64)
        ranges_ego = np.ascontiguousarray(
            np.hypot(centers_ego[:, 0], centers_ego[:, 1]), dtype=np.float64
        )

        boxes_xyxy = np.zeros((m, 4), dtype=np.float64)
        valid_mask = np.zeros(m, dtype=bool)
        k_mat = intrinsics.k_matrix
        img_w = float(intrinsics.width)
        img_h = float(intrinsics.height)

        for idx in range(m):
            w_val, l_val, h_val = sizes[idx]
            half_extents = np.array([0.5 * l_val, 0.5 * w_val, 0.5 * h_val], dtype=np.float64)
            local_corners = _BOX_CORNER_SIGNS * half_extents
            r_box = self.quaternion_to_rotation_matrix(quats[idx])
            corners_global = local_corners @ r_box.T + centers[idx]
            corners_ego = (corners_global - ego_cam_to_global.translation) @ r_ec2g
            corners_cam = (corners_ego - cam_to_ego.translation) @ r_c2e

            z_vals = corners_cam[:, 2]
            if not np.any(z_vals > min_depth):
                continue

            clipped_pts = [corners_cam[c] for c in range(8) if z_vals[c] >= min_depth]
            for i_edge, j_edge in _BOX_EDGES:
                zi = z_vals[i_edge]
                zj = z_vals[j_edge]
                if (zi >= min_depth) != (zj >= min_depth):
                    denom = zj - zi
                    if abs(denom) > 1e-12:
                        alpha = (min_depth - zi) / denom
                        p_inter = corners_cam[i_edge] + alpha * (
                            corners_cam[j_edge] - corners_cam[i_edge]
                        )
                        clipped_pts.append(p_inter)

            if len(clipped_pts) < 2:
                continue

            pts_arr = np.asarray(clipped_pts, dtype=np.float64)
            proj = pts_arr @ k_mat.T
            u_vals = proj[:, 0] / pts_arr[:, 2]
            v_vals = proj[:, 1] / pts_arr[:, 2]

            raw_x1 = float(np.min(u_vals))
            raw_y1 = float(np.min(v_vals))
            raw_x2 = float(np.max(u_vals))
            raw_y2 = float(np.max(v_vals))

            x1 = float(np.clip(raw_x1, 0.0, img_w))
            y1 = float(np.clip(raw_y1, 0.0, img_h))
            x2 = float(np.clip(raw_x2, 0.0, img_w))
            y2 = float(np.clip(raw_y2, 0.0, img_h))

            if (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0:
                boxes_xyxy[idx] = [x1, y1, x2, y2]
                valid_mask[idx] = True

        return boxes_xyxy, depths, ranges_ego, centers_ego, valid_mask

    def cluster_radar_points(
        self,
        ego_xy: np.ndarray,
        vel_xy: np.ndarray,
        eps_xy: float = 2.0,
        eps_vel: float = 2.0,
    ) -> np.ndarray:
        """Assign deterministic connected-component cluster IDs (`0..K-1`) to radar points."""
        xy = np.asarray(ego_xy, dtype=np.float64).reshape(-1, 2)
        vxy = np.asarray(vel_xy, dtype=np.float64).reshape(-1, 2)
        n = xy.shape[0]
        if vxy.shape[0] != n:
            raise ValueError(f"Mismatched xy ({n}) and vel_xy ({vxy.shape[0]}) counts.")
        if n == 0:
            return np.empty(0, dtype=np.int32)

        dx = xy[:, 0:1] - xy[:, 0:1].T
        dy = xy[:, 1:2] - xy[:, 1:2].T
        dvx = vxy[:, 0:1] - vxy[:, 0:1].T
        dvy = vxy[:, 1:2] - vxy[:, 1:2].T

        adj = ((dx * dx + dy * dy) <= (eps_xy * eps_xy)) & (
            (dvx * dvx + dvy * dvy) <= (eps_vel * eps_vel)
        )

        labels = np.full(n, -1, dtype=np.int32)
        cluster_idx = 0
        for start in range(n):
            if labels[start] != -1:
                continue
            queue: deque[int] = deque([start])
            labels[start] = cluster_idx
            while queue:
                curr = queue.popleft()
                neighbors = np.flatnonzero(adj[curr])
                for nb in neighbors:
                    if labels[nb] == -1:
                        labels[nb] = cluster_idx
                        queue.append(int(nb))
            cluster_idx += 1

        return labels

    def match_clusters_to_boxes_2d(
        self,
        cluster_uv: np.ndarray,
        boxes_xyxy: np.ndarray,
        margin_px: float = 20.0,
    ) -> ConflictMatchResult:
        """Match radar clusters `(u, v)` to 2D boxes within `margin_px` (many-to-one allowed)."""
        uv = np.asarray(cluster_uv, dtype=np.float64).reshape(-1, 2)
        boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
        n_c = uv.shape[0]
        n_b = boxes.shape[0]

        cluster_matched_box_idx = np.full(n_c, -1, dtype=np.int32)
        box_matched_cluster_idx = np.full(n_b, -1, dtype=np.int32)

        if n_c == 0 or n_b == 0:
            return ConflictMatchResult(
                cluster_matched_box_idx=cluster_matched_box_idx,
                box_matched_cluster_idx=box_matched_cluster_idx,
                cluster_to_box_dist_px=np.full(n_c, np.inf, dtype=np.float64),
            )

        u = uv[:, 0:1]
        v = uv[:, 1:2]
        x1 = boxes[:, 0][None, :]
        y1 = boxes[:, 1][None, :]
        x2 = boxes[:, 2][None, :]
        y2 = boxes[:, 3][None, :]

        dx = np.maximum(np.maximum(x1 - u, 0.0), u - x2)
        dy = np.maximum(np.maximum(y1 - v, 0.0), v - y2)
        edge_dist = np.hypot(dx, dy)
        cluster_to_box_dist_px = np.ascontiguousarray(np.min(edge_dist, axis=1), dtype=np.float64)

        box_cx = 0.5 * (x1 + x2)
        box_cy = 0.5 * (y1 + y2)
        center_dist = np.hypot(u - box_cx, v - box_cy)
        box_areas = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(
            boxes[:, 3] - boxes[:, 1], 0.0
        )

        best_cluster_dist_for_box = np.full(n_b, np.inf, dtype=np.float64)

        for c_idx in range(n_c):
            eligible = np.flatnonzero(edge_dist[c_idx] <= margin_px)
            if eligible.size == 0:
                continue
            best_b = int(
                min(
                    eligible,
                    key=lambda b_idx: (
                        float(center_dist[c_idx, b_idx]),
                        float(box_areas[b_idx]),
                        int(b_idx),
                    ),
                )
            )
            cluster_matched_box_idx[c_idx] = best_b
            c_dist = float(center_dist[c_idx, best_b])
            if c_dist < best_cluster_dist_for_box[best_b]:
                best_cluster_dist_for_box[best_b] = c_dist
                box_matched_cluster_idx[best_b] = c_idx

        return ConflictMatchResult(
            cluster_matched_box_idx=cluster_matched_box_idx,
            box_matched_cluster_idx=box_matched_cluster_idx,
            cluster_to_box_dist_px=cluster_to_box_dist_px,
        )

    def compute_iou_matrix(
        self,
        boxes_a: np.ndarray,
        boxes_b: np.ndarray,
    ) -> np.ndarray:
        """Compute pairwise 2D IoU matrix of shape `(len(boxes_a), len(boxes_b))`."""
        a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
        b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
        n_a = a.shape[0]
        n_b = b.shape[0]
        if n_a == 0 or n_b == 0:
            return np.zeros((n_a, n_b), dtype=np.float64)

        inter_x1 = np.maximum(a[:, 0:1], b[:, 0][None, :])
        inter_y1 = np.maximum(a[:, 1:2], b[:, 1][None, :])
        inter_x2 = np.minimum(a[:, 2:3], b[:, 2][None, :])
        inter_y2 = np.minimum(a[:, 3:4], b[:, 3][None, :])

        inter_w = np.maximum(inter_x2 - inter_x1, 0.0)
        inter_h = np.maximum(inter_y2 - inter_y1, 0.0)
        inter_area = inter_w * inter_h

        area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
        area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
        union = area_a[:, None] + area_b[None, :] - inter_area

        iou = np.where(union > 0.0, inter_area / np.maximum(union, 1e-12), 0.0)
        return np.ascontiguousarray(iou, dtype=np.float64)
