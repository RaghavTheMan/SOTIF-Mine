"""DuckDB DDL schemas for physically isolated runtime and evaluation stores."""

from __future__ import annotations

import duckdb

RUNTIME_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scenes_runtime (
    scene_token VARCHAR PRIMARY KEY,
    dataset_version VARCHAR NOT NULL,
    scene_name VARCHAR NOT NULL,
    log_token VARCHAR NOT NULL,
    location VARCHAR NOT NULL,
    date_captured VARCHAR NOT NULL,
    nbr_samples INTEGER NOT NULL,
    first_sample_token VARCHAR NOT NULL,
    last_sample_token VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS samples (
    sample_token VARCHAR PRIMARY KEY,
    scene_token VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    timestamp BIGINT NOT NULL,
    prev_sample_token VARCHAR,
    next_sample_token VARCHAR
);

CREATE TABLE IF NOT EXISTS calibrated_sensors (
    calibrated_sensor_token VARCHAR PRIMARY KEY,
    dataset_version VARCHAR NOT NULL,
    sensor_token VARCHAR NOT NULL,
    channel VARCHAR NOT NULL,
    modality VARCHAR NOT NULL,
    tx DOUBLE NOT NULL,
    ty DOUBLE NOT NULL,
    tz DOUBLE NOT NULL,
    qw DOUBLE NOT NULL,
    qx DOUBLE NOT NULL,
    qy DOUBLE NOT NULL,
    qz DOUBLE NOT NULL,
    fx DOUBLE,
    fy DOUBLE,
    cx DOUBLE,
    cy DOUBLE,
    intrinsic_json VARCHAR
);

CREATE TABLE IF NOT EXISTS ego_poses (
    ego_pose_token VARCHAR PRIMARY KEY,
    sample_token VARCHAR NOT NULL,
    scene_token VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    channel VARCHAR NOT NULL,
    timestamp BIGINT NOT NULL,
    tx DOUBLE NOT NULL,
    ty DOUBLE NOT NULL,
    tz DOUBLE NOT NULL,
    qw DOUBLE NOT NULL,
    qx DOUBLE NOT NULL,
    qy DOUBLE NOT NULL,
    qz DOUBLE NOT NULL,
    speed_mps DOUBLE NOT NULL,
    yaw_rad DOUBLE NOT NULL,
    yaw_rate_rad_s DOUBLE NOT NULL,
    accel_mps2 DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS camera_frames (
    sample_data_token VARCHAR PRIMARY KEY,
    sample_token VARCHAR NOT NULL,
    scene_token VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    channel VARCHAR NOT NULL,
    ego_pose_token VARCHAR NOT NULL,
    calibrated_sensor_token VARCHAR NOT NULL,
    timestamp BIGINT NOT NULL,
    filename VARCHAR NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    mean_luma DOUBLE NOT NULL,
    glare_ratio DOUBLE NOT NULL,
    dark_pixel_ratio DOUBLE NOT NULL,
    blur_laplacian DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS radar_sweeps (
    sample_data_token VARCHAR PRIMARY KEY,
    sample_token VARCHAR NOT NULL,
    scene_token VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    channel VARCHAR NOT NULL,
    ego_pose_token VARCHAR NOT NULL,
    calibrated_sensor_token VARCHAR NOT NULL,
    timestamp BIGINT NOT NULL,
    filename VARCHAR NOT NULL,
    num_points INTEGER NOT NULL,
    is_4d BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS radar_points (
    sample_data_token VARCHAR NOT NULL,
    point_idx INTEGER NOT NULL,
    sample_token VARCHAR NOT NULL,
    scene_token VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    channel VARCHAR NOT NULL,
    x FLOAT NOT NULL,
    y FLOAT NOT NULL,
    z FLOAT NOT NULL,
    dyn_prop TINYINT NOT NULL,
    id SMALLINT NOT NULL,
    rcs FLOAT NOT NULL,
    vx FLOAT NOT NULL,
    vy FLOAT NOT NULL,
    vx_comp FLOAT NOT NULL,
    vy_comp FLOAT NOT NULL,
    is_quality_valid TINYINT NOT NULL,
    ambig_state TINYINT NOT NULL,
    x_rms TINYINT NOT NULL,
    y_rms TINYINT NOT NULL,
    invalid_state TINYINT NOT NULL,
    pdh0 TINYINT NOT NULL,
    vx_rms TINYINT NOT NULL,
    vy_rms TINYINT NOT NULL,
    elevation_deg FLOAT,
    PRIMARY KEY (sample_data_token, point_idx)
);
"""

EVAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS eval_scenes (
    scene_token VARCHAR PRIMARY KEY,
    dataset_version VARCHAR NOT NULL,
    scene_name VARCHAR NOT NULL,
    location VARCHAR NOT NULL,
    date_captured VARCHAR NOT NULL,
    description VARCHAR NOT NULL,
    is_night BOOLEAN NOT NULL,
    is_rain BOOLEAN NOT NULL,
    split VARCHAR
);

CREATE TABLE IF NOT EXISTS gt_boxes_3d (
    annotation_token VARCHAR PRIMARY KEY,
    sample_token VARCHAR NOT NULL,
    scene_token VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    instance_token VARCHAR NOT NULL,
    category_name VARCHAR NOT NULL,
    canonical_class VARCHAR,
    is_exclusion_mask BOOLEAN NOT NULL,
    visibility_level INTEGER NOT NULL,
    num_lidar_pts INTEGER NOT NULL,
    num_radar_pts INTEGER NOT NULL,
    tx DOUBLE NOT NULL,
    ty DOUBLE NOT NULL,
    tz DOUBLE NOT NULL,
    size_w DOUBLE NOT NULL,
    size_l DOUBLE NOT NULL,
    size_h DOUBLE NOT NULL,
    qw DOUBLE NOT NULL,
    qx DOUBLE NOT NULL,
    qy DOUBLE NOT NULL,
    qz DOUBLE NOT NULL,
    attribute_names_json VARCHAR NOT NULL
);
"""


def init_runtime_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create runtime-only DuckDB tables (zero GT boxes, zero human captions)."""
    conn.execute(RUNTIME_SCHEMA_SQL)


def init_eval_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create physically isolated evaluation DuckDB tables."""
    conn.execute(EVAL_SCHEMA_SQL)
