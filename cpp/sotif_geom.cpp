#include "sotif_geom.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sotif_geom {

namespace {

constexpr double kBoxCornerSigns[8][3] = {
    {1.0, 1.0, 1.0},
    {1.0, -1.0, 1.0},
    {1.0, -1.0, -1.0},
    {1.0, 1.0, -1.0},
    {-1.0, 1.0, 1.0},
    {-1.0, -1.0, 1.0},
    {-1.0, -1.0, -1.0},
    {-1.0, 1.0, -1.0},
};

constexpr int kBoxEdges[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7},
};

inline void mat3_mul(const double a[9], const double b[9], double out[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r * 3 + c] =
                a[r * 3 + 0] * b[0 * 3 + c] +
                a[r * 3 + 1] * b[1 * 3 + c] +
                a[r * 3 + 2] * b[2 * 3 + c];
        }
    }
}

inline void mat3_transpose(const double a[9], double out[9]) {
    out[0] = a[0]; out[1] = a[3]; out[2] = a[6];
    out[3] = a[1]; out[4] = a[4]; out[5] = a[7];
    out[6] = a[2]; out[7] = a[5]; out[8] = a[8];
}

inline void mat3_vec(const double r[9], const double v[3], double out[3]) {
    out[0] = r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
    out[1] = r[3] * v[0] + r[4] * v[1] + r[5] * v[2];
    out[2] = r[6] * v[0] + r[7] * v[1] + r[8] * v[2];
}

inline void mat3_t_vec(const double r[9], const double v[3], double out[3]) {
    out[0] = r[0] * v[0] + r[3] * v[1] + r[6] * v[2];
    out[1] = r[1] * v[0] + r[4] * v[1] + r[7] * v[2];
    out[2] = r[2] * v[0] + r[5] * v[1] + r[8] * v[2];
}

}  // namespace

void quaternion_to_rotation_matrix(const double q[4], double out_r[9]) {
    const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(norm > 0.0)) {
        throw std::invalid_argument("Cannot convert zero-norm quaternion to rotation matrix.");
    }
    const double w = q[0] / norm;
    const double x = q[1] / norm;
    const double y = q[2] / norm;
    const double z = q[3] / norm;

    const double xx = x * x;
    const double yy = y * y;
    const double zz = z * z;
    const double xy = x * y;
    const double xz = x * z;
    const double yz = y * z;
    const double wx = w * x;
    const double wy = w * y;
    const double wz = w * z;

    out_r[0] = 1.0 - 2.0 * (yy + zz);
    out_r[1] = 2.0 * (xy - wz);
    out_r[2] = 2.0 * (xz + wy);

    out_r[3] = 2.0 * (xy + wz);
    out_r[4] = 1.0 - 2.0 * (xx + zz);
    out_r[5] = 2.0 * (yz - wx);

    out_r[6] = 2.0 * (xz - wy);
    out_r[7] = 2.0 * (yz + wx);
    out_r[8] = 1.0 - 2.0 * (xx + yy);
}

void project_radar_to_camera(
    const double* points_xyz,
    const double* vel_xy_comp,
    int64_t n,
    const RigidTransform& radar_to_ego,
    const RigidTransform& ego_radar_to_global,
    const RigidTransform& ego_cam_to_global,
    const RigidTransform& cam_to_ego,
    const CameraIntrinsics& intrinsics,
    double min_depth,
    double border_margin,
    double* out_u,
    double* out_v,
    double* out_depth,
    bool* out_in_frustum,
    double* out_points_cam,
    double* out_points_ego_cam,
    double* out_vel_ego_cam
) {
    if (n <= 0) {
        return;
    }

    double r_r2e[9], r_er2g[9], r_ec2g[9], r_c2e[9];
    quaternion_to_rotation_matrix(radar_to_ego.q, r_r2e);
    quaternion_to_rotation_matrix(ego_radar_to_global.q, r_er2g);
    quaternion_to_rotation_matrix(ego_cam_to_global.q, r_ec2g);
    quaternion_to_rotation_matrix(cam_to_ego.q, r_c2e);

    // Precompute composed rotation: R_r2ec = R_ec2g^T * R_er2g * R_r2e
    double r_ec2g_t[9], r_tmp[9], r_r2ec[9], r_c2e_t[9];
    mat3_transpose(r_ec2g, r_ec2g_t);
    mat3_mul(r_er2g, r_r2e, r_tmp);
    mat3_mul(r_ec2g_t, r_tmp, r_r2ec);
    mat3_transpose(r_c2e, r_c2e_t);

    // Precompute composed translation: t_r2ec = R_ec2g^T * (R_er2g * t_r2e + t_er2g - t_ec2g)
    double er_t[3], shift[3], t_r2ec[3];
    mat3_vec(r_er2g, radar_to_ego.t, er_t);
    shift[0] = er_t[0] + ego_radar_to_global.t[0] - ego_cam_to_global.t[0];
    shift[1] = er_t[1] + ego_radar_to_global.t[1] - ego_cam_to_global.t[1];
    shift[2] = er_t[2] + ego_radar_to_global.t[2] - ego_cam_to_global.t[2];
    mat3_vec(r_ec2g_t, shift, t_r2ec);

    const double k00 = intrinsics.k[0];
    const double k01 = intrinsics.k[1];
    const double k02 = intrinsics.k[2];
    const double k10 = intrinsics.k[3];
    const double k11 = intrinsics.k[4];
    const double k12 = intrinsics.k[5];

    const double max_u = static_cast<double>(intrinsics.width) - border_margin;
    const double max_v = static_cast<double>(intrinsics.height) - border_margin;
    const double nan_val = std::numeric_limits<double>::quiet_NaN();

    const double tc0 = cam_to_ego.t[0];
    const double tc1 = cam_to_ego.t[1];
    const double tc2 = cam_to_ego.t[2];

    for (int64_t i = 0; i < n; ++i) {
        const double px = points_xyz[i * 3 + 0];
        const double py = points_xyz[i * 3 + 1];
        const double pz = points_xyz[i * 3 + 2];

        const double ex = r_r2ec[0] * px + r_r2ec[1] * py + r_r2ec[2] * pz + t_r2ec[0];
        const double ey = r_r2ec[3] * px + r_r2ec[4] * py + r_r2ec[5] * pz + t_r2ec[1];
        const double ez = r_r2ec[6] * px + r_r2ec[7] * py + r_r2ec[8] * pz + t_r2ec[2];

        out_points_ego_cam[i * 3 + 0] = ex;
        out_points_ego_cam[i * 3 + 1] = ey;
        out_points_ego_cam[i * 3 + 2] = ez;

        const double dx = ex - tc0;
        const double dy = ey - tc1;
        const double dz = ez - tc2;

        const double cx = r_c2e_t[0] * dx + r_c2e_t[1] * dy + r_c2e_t[2] * dz;
        const double cy = r_c2e_t[3] * dx + r_c2e_t[4] * dy + r_c2e_t[5] * dz;
        const double cz = r_c2e_t[6] * dx + r_c2e_t[7] * dy + r_c2e_t[8] * dz;

        out_points_cam[i * 3 + 0] = cx;
        out_points_cam[i * 3 + 1] = cy;
        out_points_cam[i * 3 + 2] = cz;
        out_depth[i] = cz;

        double u = nan_val;
        double v = nan_val;
        if (cz > 1e-9) {
            u = (k00 * cx + k01 * cy + k02 * cz) / cz;
            v = (k10 * cx + k11 * cy + k12 * cz) / cz;
        }
        out_u[i] = u;
        out_v[i] = v;

        out_in_frustum[i] =
            (cz > min_depth) &&
            (u > border_margin) && (u < max_u) &&
            (v > border_margin) && (v < max_v);

        const double vx = vel_xy_comp[i * 2 + 0];
        const double vy = vel_xy_comp[i * 2 + 1];
        out_vel_ego_cam[i * 2 + 0] = r_r2ec[0] * vx + r_r2ec[1] * vy;
        out_vel_ego_cam[i * 2 + 1] = r_r2ec[3] * vx + r_r2ec[4] * vy;
    }
}

void project_boxes_3d_to_2d(
    const double* centers_global,
    const double* sizes_wlh,
    const double* quats_wxyz,
    int64_t m,
    const RigidTransform& ego_cam_to_global,
    const RigidTransform& cam_to_ego,
    const CameraIntrinsics& intrinsics,
    double min_depth,
    double* out_boxes_xyxy,
    double* out_depths,
    double* out_ranges_ego,
    double* out_centers_ego,
    bool* out_valid_mask
) {
    if (m <= 0) {
        return;
    }

    std::fill_n(out_boxes_xyxy, m * 4, 0.0);
    std::fill_n(out_valid_mask, m, false);

    double r_ec2g[9], r_c2e[9];
    quaternion_to_rotation_matrix(ego_cam_to_global.q, r_ec2g);
    quaternion_to_rotation_matrix(cam_to_ego.q, r_c2e);

    const double k00 = intrinsics.k[0];
    const double k01 = intrinsics.k[1];
    const double k02 = intrinsics.k[2];
    const double k10 = intrinsics.k[3];
    const double k11 = intrinsics.k[4];
    const double k12 = intrinsics.k[5];

    const double img_w = static_cast<double>(intrinsics.width);
    const double img_h = static_cast<double>(intrinsics.height);

    for (int64_t idx = 0; idx < m; ++idx) {
        const double* center_g = centers_global + idx * 3;

        // Center: Global -> Ego(t_c) -> Camera(t_c)
        const double cg_diff[3] = {
            center_g[0] - ego_cam_to_global.t[0],
            center_g[1] - ego_cam_to_global.t[1],
            center_g[2] - ego_cam_to_global.t[2],
        };
        double center_ego[3];
        mat3_t_vec(r_ec2g, cg_diff, center_ego);

        out_centers_ego[idx * 3 + 0] = center_ego[0];
        out_centers_ego[idx * 3 + 1] = center_ego[1];
        out_centers_ego[idx * 3 + 2] = center_ego[2];
        out_ranges_ego[idx] = std::hypot(center_ego[0], center_ego[1]);

        const double ce_diff[3] = {
            center_ego[0] - cam_to_ego.t[0],
            center_ego[1] - cam_to_ego.t[1],
            center_ego[2] - cam_to_ego.t[2],
        };
        double center_cam[3];
        mat3_t_vec(r_c2e, ce_diff, center_cam);
        out_depths[idx] = center_cam[2];

        // Corners: sizes_wlh = [w, l, h] -> half_extents = [0.5*l, 0.5*w, 0.5*h]
        const double w_val = sizes_wlh[idx * 3 + 0];
        const double l_val = sizes_wlh[idx * 3 + 1];
        const double h_val = sizes_wlh[idx * 3 + 2];
        const double half_x = 0.5 * l_val;
        const double half_y = 0.5 * w_val;
        const double half_z = 0.5 * h_val;

        double r_box[9];
        quaternion_to_rotation_matrix(quats_wxyz + idx * 4, r_box);

        double corners_cam[8][3];
        bool any_in_front = false;
        for (int c = 0; c < 8; ++c) {
            const double local_p[3] = {
                kBoxCornerSigns[c][0] * half_x,
                kBoxCornerSigns[c][1] * half_y,
                kBoxCornerSigns[c][2] * half_z,
            };
            double rot_p[3];
            mat3_vec(r_box, local_p, rot_p);
            const double corner_g_diff[3] = {
                rot_p[0] + center_g[0] - ego_cam_to_global.t[0],
                rot_p[1] + center_g[1] - ego_cam_to_global.t[1],
                rot_p[2] + center_g[2] - ego_cam_to_global.t[2],
            };
            double corner_ego[3];
            mat3_t_vec(r_ec2g, corner_g_diff, corner_ego);
            const double corner_e_diff[3] = {
                corner_ego[0] - cam_to_ego.t[0],
                corner_ego[1] - cam_to_ego.t[1],
                corner_ego[2] - cam_to_ego.t[2],
            };
            mat3_t_vec(r_c2e, corner_e_diff, corners_cam[c]);
            if (corners_cam[c][2] > min_depth) {
                any_in_front = true;
            }
        }

        if (!any_in_front) {
            continue;
        }

        // At most 8 corners + 12 edge intersections = 20 clipped points.
        double clipped[20][3];
        int clipped_count = 0;
        for (int c = 0; c < 8; ++c) {
            if (corners_cam[c][2] >= min_depth) {
                clipped[clipped_count][0] = corners_cam[c][0];
                clipped[clipped_count][1] = corners_cam[c][1];
                clipped[clipped_count][2] = corners_cam[c][2];
                ++clipped_count;
            }
        }
        for (int e = 0; e < 12; ++e) {
            const int i_edge = kBoxEdges[e][0];
            const int j_edge = kBoxEdges[e][1];
            const double zi = corners_cam[i_edge][2];
            const double zj = corners_cam[j_edge][2];
            if ((zi >= min_depth) != (zj >= min_depth)) {
                const double denom = zj - zi;
                if (std::abs(denom) > 1e-12) {
                    const double alpha = (min_depth - zi) / denom;
                    clipped[clipped_count][0] =
                        corners_cam[i_edge][0] + alpha * (corners_cam[j_edge][0] - corners_cam[i_edge][0]);
                    clipped[clipped_count][1] =
                        corners_cam[i_edge][1] + alpha * (corners_cam[j_edge][1] - corners_cam[i_edge][1]);
                    clipped[clipped_count][2] =
                        corners_cam[i_edge][2] + alpha * (corners_cam[j_edge][2] - corners_cam[i_edge][2]);
                    ++clipped_count;
                }
            }
        }

        if (clipped_count < 2) {
            continue;
        }

        double raw_x1 = std::numeric_limits<double>::infinity();
        double raw_y1 = std::numeric_limits<double>::infinity();
        double raw_x2 = -std::numeric_limits<double>::infinity();
        double raw_y2 = -std::numeric_limits<double>::infinity();

        for (int p = 0; p < clipped_count; ++p) {
            const double px = clipped[p][0];
            const double py = clipped[p][1];
            const double pz = clipped[p][2];
            const double u = (k00 * px + k01 * py + k02 * pz) / pz;
            const double v = (k10 * px + k11 * py + k12 * pz) / pz;
            if (u < raw_x1) raw_x1 = u;
            if (u > raw_x2) raw_x2 = u;
            if (v < raw_y1) raw_y1 = v;
            if (v > raw_y2) raw_y2 = v;
        }

        const double x1 = std::clamp(raw_x1, 0.0, img_w);
        const double y1 = std::clamp(raw_y1, 0.0, img_h);
        const double x2 = std::clamp(raw_x2, 0.0, img_w);
        const double y2 = std::clamp(raw_y2, 0.0, img_h);

        if ((x2 - x1) >= 1.0 && (y2 - y1) >= 1.0) {
            out_boxes_xyxy[idx * 4 + 0] = x1;
            out_boxes_xyxy[idx * 4 + 1] = y1;
            out_boxes_xyxy[idx * 4 + 2] = x2;
            out_boxes_xyxy[idx * 4 + 3] = y2;
            out_valid_mask[idx] = true;
        }
    }
}

void cluster_radar_points(
    const double* ego_xy,
    const double* vel_xy,
    int64_t n,
    double eps_xy,
    double eps_vel,
    int32_t* out_labels
) {
    if (n <= 0) {
        return;
    }

    std::fill_n(out_labels, n, int32_t{-1});
    const double eps_xy_sq = eps_xy * eps_xy;
    const double eps_vel_sq = eps_vel * eps_vel;

    std::vector<int32_t> queue(static_cast<size_t>(n));
    int32_t cluster_idx = 0;

    for (int64_t start = 0; start < n; ++start) {
        if (out_labels[start] != -1) {
            continue;
        }
        size_t head = 0;
        size_t tail = 0;
        out_labels[start] = cluster_idx;
        queue[tail++] = static_cast<int32_t>(start);

        while (head < tail) {
            const int64_t curr = queue[head++];
            const double cx = ego_xy[curr * 2 + 0];
            const double cy = ego_xy[curr * 2 + 1];
            const double cvx = vel_xy[curr * 2 + 0];
            const double cvy = vel_xy[curr * 2 + 1];

            for (int64_t nb = 0; nb < n; ++nb) {
                if (out_labels[nb] != -1) {
                    continue;
                }
                const double dx = cx - ego_xy[nb * 2 + 0];
                const double dy = cy - ego_xy[nb * 2 + 1];
                if (dx * dx + dy * dy > eps_xy_sq) {
                    continue;
                }
                const double dvx = cvx - vel_xy[nb * 2 + 0];
                const double dvy = cvy - vel_xy[nb * 2 + 1];
                if (dvx * dvx + dvy * dvy <= eps_vel_sq) {
                    out_labels[nb] = cluster_idx;
                    queue[tail++] = static_cast<int32_t>(nb);
                }
            }
        }
        ++cluster_idx;
    }
}

void match_clusters_to_boxes_2d(
    const double* cluster_uv,
    int64_t n_c,
    const double* boxes_xyxy,
    int64_t n_b,
    double margin_px,
    int32_t* out_cluster_matched_box,
    int32_t* out_box_matched_cluster,
    double* out_cluster_to_box_dist_px
) {
    const double inf = std::numeric_limits<double>::infinity();
    std::fill_n(out_cluster_matched_box, n_c, int32_t{-1});
    std::fill_n(out_box_matched_cluster, n_b, int32_t{-1});
    std::fill_n(out_cluster_to_box_dist_px, n_c, inf);

    if (n_c <= 0 || n_b <= 0) {
        return;
    }

    std::vector<double> box_cx(static_cast<size_t>(n_b));
    std::vector<double> box_cy(static_cast<size_t>(n_b));
    std::vector<double> box_area(static_cast<size_t>(n_b));
    std::vector<double> best_cluster_dist_for_box(static_cast<size_t>(n_b), inf);

    for (int64_t b = 0; b < n_b; ++b) {
        const double x1 = boxes_xyxy[b * 4 + 0];
        const double y1 = boxes_xyxy[b * 4 + 1];
        const double x2 = boxes_xyxy[b * 4 + 2];
        const double y2 = boxes_xyxy[b * 4 + 3];
        box_cx[b] = 0.5 * (x1 + x2);
        box_cy[b] = 0.5 * (y1 + y2);
        box_area[b] = std::max(x2 - x1, 0.0) * std::max(y2 - y1, 0.0);
    }

    for (int64_t c = 0; c < n_c; ++c) {
        const double u = cluster_uv[c * 2 + 0];
        const double v = cluster_uv[c * 2 + 1];

        double min_edge_dist = inf;
        int64_t best_b = -1;
        double best_cdist = inf;
        double best_area = inf;

        for (int64_t b = 0; b < n_b; ++b) {
            const double x1 = boxes_xyxy[b * 4 + 0];
            const double y1 = boxes_xyxy[b * 4 + 1];
            const double x2 = boxes_xyxy[b * 4 + 2];
            const double y2 = boxes_xyxy[b * 4 + 3];

            const double dx = std::max(std::max(x1 - u, 0.0), u - x2);
            const double dy = std::max(std::max(y1 - v, 0.0), v - y2);
            const double edge_dist = std::hypot(dx, dy);
            if (edge_dist < min_edge_dist) {
                min_edge_dist = edge_dist;
            }

            if (edge_dist <= margin_px) {
                const double cdist = std::hypot(u - box_cx[b], v - box_cy[b]);
                const double area = box_area[b];
                if (best_b == -1 ||
                    cdist < best_cdist ||
                    (cdist == best_cdist && area < best_area)) {
                    best_b = b;
                    best_cdist = cdist;
                    best_area = area;
                }
            }
        }

        out_cluster_to_box_dist_px[c] = min_edge_dist;
        if (best_b >= 0) {
            out_cluster_matched_box[c] = static_cast<int32_t>(best_b);
            if (best_cdist < best_cluster_dist_for_box[best_b]) {
                best_cluster_dist_for_box[best_b] = best_cdist;
                out_box_matched_cluster[best_b] = static_cast<int32_t>(c);
            }
        }
    }
}

void compute_iou_matrix(
    const double* boxes_a,
    int64_t n_a,
    const double* boxes_b,
    int64_t n_b,
    double* out_iou
) {
    if (n_a <= 0 || n_b <= 0) {
        return;
    }

    std::vector<double> area_b(static_cast<size_t>(n_b));
    for (int64_t j = 0; j < n_b; ++j) {
        const double bw = std::max(boxes_b[j * 4 + 2] - boxes_b[j * 4 + 0], 0.0);
        const double bh = std::max(boxes_b[j * 4 + 3] - boxes_b[j * 4 + 1], 0.0);
        area_b[j] = bw * bh;
    }

    for (int64_t i = 0; i < n_a; ++i) {
        const double ax1 = boxes_a[i * 4 + 0];
        const double ay1 = boxes_a[i * 4 + 1];
        const double ax2 = boxes_a[i * 4 + 2];
        const double ay2 = boxes_a[i * 4 + 3];
        const double area_a = std::max(ax2 - ax1, 0.0) * std::max(ay2 - ay1, 0.0);
        double* row = out_iou + i * n_b;

        for (int64_t j = 0; j < n_b; ++j) {
            const double bx1 = boxes_b[j * 4 + 0];
            const double by1 = boxes_b[j * 4 + 1];
            const double bx2 = boxes_b[j * 4 + 2];
            const double by2 = boxes_b[j * 4 + 3];

            const double iw = std::max(std::min(ax2, bx2) - std::max(ax1, bx1), 0.0);
            const double ih = std::max(std::min(ay2, by2) - std::max(ay1, by1), 0.0);
            const double inter = iw * ih;
            const double uni = area_a + area_b[j] - inter;
            row[j] = (uni > 0.0) ? (inter / std::max(uni, 1e-12)) : 0.0;
        }
    }
}

}  // namespace sotif_geom
