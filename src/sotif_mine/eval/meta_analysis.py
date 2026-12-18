"""Meta-first nuScenes v1.0-trainval blob recommendation analysis (ADR-007)."""

from __future__ import annotations

import json
import tarfile
from itertools import combinations
from pathlib import Path
from typing import Any

SCENES_PER_BLOB_PART = 85
NUM_BLOB_PARTS = 10


def _read_scenes_and_logs(meta_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream-read only `scene.json` and `log.json` from `v1.0-trainval_meta.tgz` or directory."""
    if meta_path.is_dir():
        candidates = [
            meta_path / "v1.0-trainval",
            meta_path,
        ]
        for cand in candidates:
            scene_file = cand / "scene.json"
            log_file = cand / "log.json"
            if scene_file.is_file() and log_file.is_file():
                scenes = json.loads(scene_file.read_text(encoding="utf-8"))
                logs = json.loads(log_file.read_text(encoding="utf-8"))
                return scenes, logs
        raise FileNotFoundError(f"Could not locate scene.json and log.json in {meta_path}")

    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata archive not found: {meta_path}")

    scenes: list[dict[str, Any]] | None = None
    logs: list[dict[str, Any]] | None = None
    with tarfile.open(meta_path, mode="r|gz", bufsize=1024 * 1024) as tf:
        for member in tf:
            if not member.isreg():
                continue
            norm = member.name.replace("\\", "/").lstrip("./")
            if norm.endswith("/scene.json") or norm == "scene.json":
                src = tf.extractfile(member)
                if src is not None:
                    scenes = json.load(src)
            elif norm.endswith("/log.json") or norm == "log.json":
                src = tf.extractfile(member)
                if src is not None:
                    logs = json.load(src)
            if scenes is not None and logs is not None:
                break

    if scenes is None or logs is None:
        raise ValueError(f"Missing scene.json or log.json inside {meta_path}")
    return scenes, logs


def _score_blob_pair(p1: dict[str, Any], p2: dict[str, Any]) -> dict[str, Any]:
    """Score a 2-part combination by night, rain, night+rain, day-dry, and city diversity."""
    night = int(p1["night_scenes"]) + int(p2["night_scenes"])
    rain = int(p1["rain_scenes"]) + int(p2["rain_scenes"])
    night_rain = int(p1["night_rain_scenes"]) + int(p2["night_rain_scenes"])
    day_dry = int(p1["day_dry_scenes"]) + int(p2["day_dry_scenes"])
    total_scenes = int(p1["scene_count"]) + int(p2["scene_count"])
    cities = sorted(
        {loc.split("-")[0] for loc in (p1["locations"] + p2["locations"])}
    )
    locations = sorted(set(p1["locations"] + p2["locations"]))
    # Balanced coverage score: rewards night, rain, night+rain, non-zero day-dry baseline,
    # and multi-city (Boston + Singapore) generalization without sacrificing dark/wet conditions.
    balance_bonus = min(night, rain) * 2.5 + min(day_dry, 25) * 1.0
    score = round(
        night * 1.5
        + rain * 1.8
        + night_rain * 3.0
        + balance_bonus
        + (25.0 if len(cities) >= 2 else 0.0),
        2,
    )
    return {
        "parts": [int(p1["part_id"]), int(p2["part_id"])],
        "blobs": [str(p1["blob_filename"]), str(p2["blob_filename"])],
        "total_scenes": total_scenes,
        "total_keyframes": int(p1["total_keyframes"]) + int(p2["total_keyframes"]),
        "est_camera_frames": int(p1["est_camera_frames"]) + int(p2["est_camera_frames"]),
        "est_radar_sweeps": int(p1["est_radar_sweeps"]) + int(p2["est_radar_sweeps"]),
        "night_scenes": night,
        "rain_scenes": rain,
        "night_rain_scenes": night_rain,
        "day_dry_scenes": day_dry,
        "cities": cities,
        "locations": locations,
        "both_local_present": bool(p1["local_archive_present"] and p2["local_archive_present"]),
        "diversity_score": score,
    }


def inspect_trainval_meta(
    meta_path: Path,
    raw_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Analyze `v1.0-trainval_meta.tgz` to recommend 2 night/rain-rich blob parts."""
    scenes, logs = _read_scenes_and_logs(meta_path)
    log_map = {str(lg["token"]): lg for lg in logs}

    expected_min = SCENES_PER_BLOB_PART * NUM_BLOB_PARTS
    if len(scenes) < expected_min:
        raise ValueError(
            f"Expected at least {expected_min} scenes in trainval metadata, got {len(scenes)}"
        )

    parts: list[dict[str, Any]] = []
    for part_idx in range(1, NUM_BLOB_PARTS + 1):
        start = (part_idx - 1) * SCENES_PER_BLOB_PART
        end = part_idx * SCENES_PER_BLOB_PART
        chunk = scenes[start:end]

        night_count = 0
        rain_count = 0
        night_rain_count = 0
        day_dry_count = 0
        total_keyframes = 0
        locs: set[str] = set()

        for sc in chunk:
            desc = str(sc.get("description", "")).lower()
            is_night = "night" in desc
            is_rain = "rain" in desc
            if is_night:
                night_count += 1
            if is_rain:
                rain_count += 1
            if is_night and is_rain:
                night_rain_count += 1
            if not is_night and not is_rain:
                day_dry_count += 1
            total_keyframes += int(sc.get("nbr_samples", 0))
            lg = log_map.get(str(sc.get("log_token", "")), {})
            if "location" in lg:
                locs.add(str(lg["location"]))

        blob_name = f"v1.0-trainval{part_idx:02d}_blobs.tgz"
        blob_path = raw_dir / blob_name
        local_present = blob_path.is_file()
        local_bytes = int(blob_path.stat().st_size) if local_present else 0

        parts.append(
            {
                "part_id": part_idx,
                "blob_filename": blob_name,
                "scene_count": len(chunk),
                "first_scene": str(chunk[0]["name"]),
                "last_scene": str(chunk[-1]["name"]),
                "total_keyframes": total_keyframes,
                "est_camera_frames": total_keyframes * 6,
                "est_radar_sweeps": total_keyframes * 5,
                "night_scenes": night_count,
                "rain_scenes": rain_count,
                "night_rain_scenes": night_rain_count,
                "day_dry_scenes": day_dry_count,
                "locations": sorted(locs),
                "local_archive_present": local_present,
                "local_archive_bytes": local_bytes,
            }
        )

    pair_rankings = [_score_blob_pair(p1, p2) for p1, p2 in combinations(parts, 2)]
    pair_rankings.sort(
        key=lambda item: (
            -float(item["diversity_score"]),
            -int(item["night_scenes"]),
            -int(item["rain_scenes"]),
            item["parts"],
        )
    )

    recommended = pair_rankings[0]
    report = {
        "schema_version": "1.0",
        "dataset_version": "v1.0-trainval",
        "meta_source": str(meta_path.resolve()),
        "total_scenes_in_meta": len(scenes),
        "total_logs_in_meta": len(logs),
        "parts": parts,
        "recommended_pair": recommended,
        "top_5_pairs": pair_rankings[:5],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
