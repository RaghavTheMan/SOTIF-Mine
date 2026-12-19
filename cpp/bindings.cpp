#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "sotif_geom.hpp"

namespace py = pybind11;

using ContigDoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

inline void require_fixed_vec(const ContigDoubleArray& arr, py::ssize_t expected, const char* name) {
    if (arr.size() != expected) {
        throw py::value_error(
            std::string(name) + " must have exactly " + std::to_string(expected) + " elements."
        );
    }
}

inline int64_t require_rows_cols(const ContigDoubleArray& arr, py::ssize_t cols, const char* name) {
    if (arr.size() % cols != 0) {
        throw py::value_error(
            std::string(name) + " element count must be divisible by " + std::to_string(cols) + "."
        );
    }
    return static_cast<int64_t>(arr.size() / cols);
}

inline sotif_geom::RigidTransform make_transform(
    const ContigDoubleArray& t_arr,
    const ContigDoubleArray& q_arr,
    const char* name
) {
    require_fixed_vec(t_arr, 3, name);
    require_fixed_vec(q_arr, 4, name);
    sotif_geom::RigidTransform tf{};
    std::memcpy(tf.t, t_arr.data(), 3 * sizeof(double));
    std::memcpy(tf.q, q_arr.data(), 4 * sizeof(double));
    return tf;
}

inline sotif_geom::CameraIntrinsics make_intrinsics(
    const ContigDoubleArray& k_arr,
    int width,
    int height
) {
    require_fixed_vec(k_arr, 9, "k_matrix");
    sotif_geom::CameraIntrinsics intr{};
    std::memcpy(intr.k, k_arr.data(), 9 * sizeof(double));
    intr.width = width;
    intr.height = height;
    return intr;
}

std::string build_compiler_info() {
#if defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER) + " C++17 /O2";
#elif defined(__clang__)
    return std::string("Clang ") + __clang_version__ + " C++17 -O3";
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__ + " C++17 -O3";
#else
    return "Unknown C++17 compiler";
#endif
}

}  // namespace

PYBIND11_MODULE(_sotif_geom_cpp, m) {
    m.doc() = "C++17 pybind11 deterministic geometry kernel for SOTIF-Mine.";
    m.attr("BUILD_INFO") = build_compiler_info();

    m.def(
        "quaternion_to_rotation_matrix",
        [](ContigDoubleArray quat_wxyz) {
            require_fixed_vec(quat_wxyz, 4, "quat_wxyz");
            py::array_t<double> out({3, 3});
            try {
                sotif_geom::quaternion_to_rotation_matrix(quat_wxyz.data(), out.mutable_data());
            } catch (const std::invalid_argument& err) {
                throw py::value_error(err.what());
            }
            return out;
        },
        py::arg("quat_wxyz"),
        "Convert scalar-first quaternion [w, x, y, z] to a 3x3 rotation matrix."
    );

    m.def(
        "project_radar_to_camera",
        [](ContigDoubleArray points_xyz,
           ContigDoubleArray vel_xy_comp,
           ContigDoubleArray r2e_t,
           ContigDoubleArray r2e_q,
           ContigDoubleArray er2g_t,
           ContigDoubleArray er2g_q,
           ContigDoubleArray ec2g_t,
           ContigDoubleArray ec2g_q,
           ContigDoubleArray c2e_t,
           ContigDoubleArray c2e_q,
           ContigDoubleArray k_matrix,
           int width,
           int height,
           double min_depth,
           double border_margin) {
            const int64_t n = require_rows_cols(points_xyz, 3, "points_xyz");
            const int64_t n_vel = require_rows_cols(vel_xy_comp, 2, "vel_xy_comp");
            if (n_vel != n) {
                throw py::value_error(
                    "Mismatched point (" + std::to_string(n) + ") and velocity (" +
                    std::to_string(n_vel) + ") counts."
                );
            }

            const auto r2e = make_transform(r2e_t, r2e_q, "radar_to_ego");
            const auto er2g = make_transform(er2g_t, er2g_q, "ego_radar_to_global");
            const auto ec2g = make_transform(ec2g_t, ec2g_q, "ego_cam_to_global");
            const auto c2e = make_transform(c2e_t, c2e_q, "cam_to_ego");
            const auto intr = make_intrinsics(k_matrix, width, height);

            py::array_t<double> out_u(n);
            py::array_t<double> out_v(n);
            py::array_t<double> out_depth(n);
            py::array_t<bool> out_in_frustum(n);
            py::array_t<double> out_points_cam({n, int64_t{3}});
            py::array_t<double> out_points_ego_cam({n, int64_t{3}});
            py::array_t<double> out_vel_ego_cam({n, int64_t{2}});

            if (n > 0) {
                try {
                    sotif_geom::project_radar_to_camera(
                        points_xyz.data(),
                        vel_xy_comp.data(),
                        n,
                        r2e,
                        er2g,
                        ec2g,
                        c2e,
                        intr,
                        min_depth,
                        border_margin,
                        out_u.mutable_data(),
                        out_v.mutable_data(),
                        out_depth.mutable_data(),
                        out_in_frustum.mutable_data(),
                        out_points_cam.mutable_data(),
                        out_points_ego_cam.mutable_data(),
                        out_vel_ego_cam.mutable_data()
                    );
                } catch (const std::invalid_argument& err) {
                    throw py::value_error(err.what());
                }
            }

            return py::make_tuple(
                out_u,
                out_v,
                out_depth,
                out_in_frustum,
                out_points_cam,
                out_points_ego_cam,
                out_vel_ego_cam
            );
        },
        py::arg("points_xyz"),
        py::arg("vel_xy_comp"),
        py::arg("r2e_t"),
        py::arg("r2e_q"),
        py::arg("er2g_t"),
        py::arg("er2g_q"),
        py::arg("ec2g_t"),
        py::arg("ec2g_q"),
        py::arg("c2e_t"),
        py::arg("c2e_q"),
        py::arg("k_matrix"),
        py::arg("width"),
        py::arg("height"),
        py::arg("min_depth") = 1.0,
        py::arg("border_margin") = 1.0,
        "Project radar points through the timestamp-compensated SE(3) chain."
    );

    m.def(
        "project_boxes_3d_to_2d",
        [](ContigDoubleArray centers_global,
           ContigDoubleArray sizes_wlh,
           ContigDoubleArray quats_wxyz,
           ContigDoubleArray ec2g_t,
           ContigDoubleArray ec2g_q,
           ContigDoubleArray c2e_t,
           ContigDoubleArray c2e_q,
           ContigDoubleArray k_matrix,
           int width,
           int height,
           double min_depth) {
            const int64_t m_count = require_rows_cols(centers_global, 3, "centers_global");
            const int64_t m_sizes = require_rows_cols(sizes_wlh, 3, "sizes_wlh");
            const int64_t m_quats = require_rows_cols(quats_wxyz, 4, "quats_wxyz");
            if (m_sizes != m_count || m_quats != m_count) {
                throw py::value_error(
                    "Mismatched 3D box array counts: centers=" + std::to_string(m_count) +
                    ", sizes=" + std::to_string(m_sizes) +
                    ", quats=" + std::to_string(m_quats) + "."
                );
            }

            const auto ec2g = make_transform(ec2g_t, ec2g_q, "ego_cam_to_global");
            const auto c2e = make_transform(c2e_t, c2e_q, "cam_to_ego");
            const auto intr = make_intrinsics(k_matrix, width, height);

            py::array_t<double> out_boxes({m_count, int64_t{4}});
            py::array_t<double> out_depths(m_count);
            py::array_t<double> out_ranges(m_count);
            py::array_t<double> out_centers_ego({m_count, int64_t{3}});
            py::array_t<bool> out_valid(m_count);

            if (m_count > 0) {
                try {
                    sotif_geom::project_boxes_3d_to_2d(
                        centers_global.data(),
                        sizes_wlh.data(),
                        quats_wxyz.data(),
                        m_count,
                        ec2g,
                        c2e,
                        intr,
                        min_depth,
                        out_boxes.mutable_data(),
                        out_depths.mutable_data(),
                        out_ranges.mutable_data(),
                        out_centers_ego.mutable_data(),
                        out_valid.mutable_data()
                    );
                } catch (const std::invalid_argument& err) {
                    throw py::value_error(err.what());
                }
            }

            return py::make_tuple(out_boxes, out_depths, out_ranges, out_centers_ego, out_valid);
        },
        py::arg("centers_global"),
        py::arg("sizes_wlh"),
        py::arg("quats_wxyz"),
        py::arg("ec2g_t"),
        py::arg("ec2g_q"),
        py::arg("c2e_t"),
        py::arg("c2e_q"),
        py::arg("k_matrix"),
        py::arg("width"),
        py::arg("height"),
        py::arg("min_depth") = 0.1,
        "Project global 3D boxes to near-plane-clipped 2D [x1, y1, x2, y2] boxes."
    );

    m.def(
        "cluster_radar_points",
        [](ContigDoubleArray ego_xy, ContigDoubleArray vel_xy, double eps_xy, double eps_vel) {
            const int64_t n = require_rows_cols(ego_xy, 2, "ego_xy");
            const int64_t n_vel = require_rows_cols(vel_xy, 2, "vel_xy");
            if (n_vel != n) {
                throw py::value_error(
                    "Mismatched xy (" + std::to_string(n) + ") and vel_xy (" +
                    std::to_string(n_vel) + ") counts."
                );
            }
            py::array_t<int32_t> out_labels(n);
            if (n > 0) {
                sotif_geom::cluster_radar_points(
                    ego_xy.data(), vel_xy.data(), n, eps_xy, eps_vel, out_labels.mutable_data()
                );
            }
            return out_labels;
        },
        py::arg("ego_xy"),
        py::arg("vel_xy"),
        py::arg("eps_xy") = 2.0,
        py::arg("eps_vel") = 2.0,
        "Assign deterministic connected-component cluster IDs (0..K-1)."
    );

    m.def(
        "match_clusters_to_boxes_2d",
        [](ContigDoubleArray cluster_uv, ContigDoubleArray boxes_xyxy, double margin_px) {
            const int64_t n_c = require_rows_cols(cluster_uv, 2, "cluster_uv");
            const int64_t n_b = require_rows_cols(boxes_xyxy, 4, "boxes_xyxy");

            py::array_t<int32_t> out_c2b(n_c);
            py::array_t<int32_t> out_b2c(n_b);
            py::array_t<double> out_dist(n_c);

            sotif_geom::match_clusters_to_boxes_2d(
                cluster_uv.data(),
                n_c,
                boxes_xyxy.data(),
                n_b,
                margin_px,
                out_c2b.mutable_data(),
                out_b2c.mutable_data(),
                out_dist.mutable_data()
            );

            return py::make_tuple(out_c2b, out_b2c, out_dist);
        },
        py::arg("cluster_uv"),
        py::arg("boxes_xyxy"),
        py::arg("margin_px") = 20.0,
        "Match radar cluster centroids (u, v) to 2D boxes within margin_px."
    );

    m.def(
        "compute_iou_matrix",
        [](ContigDoubleArray boxes_a, ContigDoubleArray boxes_b) {
            const int64_t n_a = require_rows_cols(boxes_a, 4, "boxes_a");
            const int64_t n_b = require_rows_cols(boxes_b, 4, "boxes_b");
            py::array_t<double> out_iou({n_a, n_b});
            if (n_a > 0 && n_b > 0) {
                sotif_geom::compute_iou_matrix(
                    boxes_a.data(), n_a, boxes_b.data(), n_b, out_iou.mutable_data()
                );
            }
            return out_iou;
        },
        py::arg("boxes_a"),
        py::arg("boxes_b"),
        "Compute pairwise 2D IoU matrix of shape (len(boxes_a), len(boxes_b))."
    );
}
