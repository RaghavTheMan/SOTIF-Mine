"""Ego-pose yaw extraction and finite-difference kinematics."""

from __future__ import annotations

import math
from typing import Any


def quaternion_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    """Convert nuScenes scalar-first quaternion `(w, x, y, z)` to yaw in radians."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _wrap_angle(delta: float) -> float:
    """Wrap an angle difference into `[-pi, pi]`."""
    return (delta + math.pi) % (2.0 * math.pi) - math.pi


def compute_channel_kinematics(
    poses: list[dict[str, Any]],
) -> dict[str, tuple[float, float, float, float]]:
    """Compute `(speed_mps, yaw_rad, yaw_rate_rad_s, accel_mps2)` per `ego_pose_token`.

    `poses` must belong to a single `(scene_token, channel)` sequence and contain
    keys `ego_pose_token`, `timestamp` (microseconds), `tx`, `ty`, `qw`, `qx`, `qy`, `qz`.
    """
    if not poses:
        return {}

    ordered = sorted(poses, key=lambda p: (int(p["timestamp"]), str(p["ego_pose_token"])))
    n = len(ordered)
    yaws = [
        quaternion_to_yaw(float(p["qw"]), float(p["qx"]), float(p["qy"]), float(p["qz"]))
        for p in ordered
    ]

    if n == 1:
        tok = str(ordered[0]["ego_pose_token"])
        return {tok: (0.0, yaws[0], 0.0, 0.0)}

    speeds: list[float] = [0.0] * n
    yaw_rates: list[float] = [0.0] * n

    for i in range(n):
        prev_idx = max(0, i - 1)
        next_idx = min(n - 1, i + 1)
        dt = (int(ordered[next_idx]["timestamp"]) - int(ordered[prev_idx]["timestamp"])) / 1e6
        if dt <= 1e-6:
            continue
        dx = float(ordered[next_idx]["tx"]) - float(ordered[prev_idx]["tx"])
        dy = float(ordered[next_idx]["ty"]) - float(ordered[prev_idx]["ty"])
        speeds[i] = math.hypot(dx, dy) / dt
        dyaw = _wrap_angle(yaws[next_idx] - yaws[prev_idx])
        yaw_rates[i] = dyaw / dt

    accels: list[float] = [0.0] * n
    for i in range(n):
        prev_idx = max(0, i - 1)
        next_idx = min(n - 1, i + 1)
        dt = (int(ordered[next_idx]["timestamp"]) - int(ordered[prev_idx]["timestamp"])) / 1e6
        if dt <= 1e-6:
            continue
        accels[i] = (speeds[next_idx] - speeds[prev_idx]) / dt

    return {
        str(ordered[i]["ego_pose_token"]): (speeds[i], yaws[i], yaw_rates[i], accels[i])
        for i in range(n)
    }
