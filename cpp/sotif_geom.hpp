#pragma once

#include <cstdint>

namespace sotif_geom {

struct RigidTransform {
    double t[3];
    double q[4];  // scalar-first [w, x, y, z]
};

struct CameraIntrinsics {
    double k[9];  // row-major 3x3
    int width;
    int height;
};

// Convert scalar-first quaternion [w, x, y, z] to row-major 3x3 rotation matrix.
// Throws std::invalid_argument if norm <= 0.
void quaternion_to_rotation_matrix(const double q[4], double out_r[9]);

// Project radar points through Radar(t_r) -> Ego(t_r) -> Global -> Ego(t_c) -> Cam(t_c) -> Image(u, v).
// All output buffers must be pre-allocated by the caller.
void project_radar_to_camera(
    const double* points_xyz,     // (n, 3)
    const double* vel_xy_comp,    // (n, 2)
    int64_t n,
    const RigidTransform& radar_to_ego,
    const RigidTransform& ego_radar_to_global,
    const RigidTransform& ego_cam_to_global,
    const RigidTransform& cam_to_ego,
    const CameraIntrinsics& intrinsics,
    double min_depth,
    double border_margin,
    double* out_u,                // (n,)
    double* out_v,                // (n,)
    double* out_depth,            // (n,)
    bool* out_in_frustum,         // (n,)
    double* out_points_cam,       // (n, 3)
    double* out_points_ego_cam,   // (n, 3)
    double* out_vel_ego_cam       // (n, 2)
);

// Project global 3D boxes (width, length, height; quaternion [w, x, y, z]) to clipped 2D [x1, y1, x2, y2].
// All output buffers must be pre-allocated by the caller.
void project_boxes_3d_to_2d(
    const double* centers_global, // (m, 3)
    const double* sizes_wlh,      // (m, 3)
    const double* quats_wxyz,     // (m, 4)
    int64_t m,
    const RigidTransform& ego_cam_to_global,
    const RigidTransform& cam_to_ego,
    const CameraIntrinsics& intrinsics,
    double min_depth,
    double* out_boxes_xyxy,       // (m, 4)
    double* out_depths,           // (m,)
    double* out_ranges_ego,       // (m,)
    double* out_centers_ego,      // (m, 3)
    bool* out_valid_mask          // (m,)
);

// Deterministic BFS connected-component clustering in (ego_xy, vel_xy) space.
void cluster_radar_points(
    const double* ego_xy,         // (n, 2)
    const double* vel_xy,         // (n, 2)
    int64_t n,
    double eps_xy,
    double eps_vel,
    int32_t* out_labels           // (n,)
);

// Many-to-one matching between radar cluster centroids (u, v) and 2D boxes [x1, y1, x2, y2].
void match_clusters_to_boxes_2d(
    const double* cluster_uv,           // (n_c, 2)
    int64_t n_c,
    const double* boxes_xyxy,           // (n_b, 4)
    int64_t n_b,
    double margin_px,
    int32_t* out_cluster_matched_box,   // (n_c,)
    int32_t* out_box_matched_cluster,   // (n_b,)
    double* out_cluster_to_box_dist_px  // (n_c,)
);

// Pairwise 2D IoU matrix of shape (n_a, n_b).
void compute_iou_matrix(
    const double* boxes_a,        // (n_a, 4)
    int64_t n_a,
    const double* boxes_b,        // (n_b, 4)
    int64_t n_b,
    double* out_iou               // (n_a, n_b)
);

}  // namespace sotif_geom
