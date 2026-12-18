"""Scene-disjoint stratified dev/test splits for isolated evaluation."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import duckdb


def _stratum_key(is_night: bool, is_rain: bool, location: str) -> str:
    tod = "night" if is_night else "day"
    wx = "rain" if is_rain else "dry"
    city = location.split("-")[0]
    return f"{tod}_{wx}__{city}"


def _condition_key(is_night: bool, is_rain: bool) -> str:
    return f"{'night' if is_night else 'day'}_{'rain' if is_rain else 'dry'}"


def _summarize_scenes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cond_counts = {"day_dry": 0, "day_rain": 0, "night_dry": 0, "night_rain": 0}
    loc_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        cond_counts[_condition_key(bool(r["is_night"]), bool(r["is_rain"]))] += 1
        loc_counts[str(r["location"])] += 1
    return {
        "scene_count": len(rows),
        "conditions": cond_counts,
        "locations": dict(sorted(loc_counts.items())),
    }


def build_stratified_splits(
    eval_db_path: Path,
    *,
    version: str = "v1.0-trainval",
    output_path: Path | None = None,
    mini_eval_db_path: Path | None = None,
    dev_ratio: float = 0.40,
    seed: int = 42,
) -> dict[str, Any]:
    """Create deterministic scene-disjoint stratified `dev` / `test` splits in `eval_scenes`."""
    if not eval_db_path.is_file():
        raise FileNotFoundError(f"Eval DuckDB not found: {eval_db_path}")

    mini_scene_names: set[str] = set()
    mini_scene_tokens: set[str] = set()
    if mini_eval_db_path is not None and mini_eval_db_path.is_file():
        m_conn = duckdb.connect(str(mini_eval_db_path), read_only=True)
        try:
            m_rows = m_conn.execute(
                "SELECT scene_token, scene_name FROM eval_scenes "
                "WHERE dataset_version = 'v1.0-mini';"
            ).fetchall()
            for tok, name in m_rows:
                mini_scene_tokens.add(str(tok))
                mini_scene_names.add(str(name))
        finally:
            m_conn.close()

    conn = duckdb.connect(str(eval_db_path))
    try:
        rows = conn.execute(
            """
            SELECT
                scene_token, scene_name, location, date_captured,
                is_night, is_rain
            FROM eval_scenes
            WHERE dataset_version = ?
            ORDER BY scene_name, scene_token;
            """,
            [version],
        ).fetchall()
        if not rows:
            raise ValueError(f"No eval_scenes rows found for dataset_version={version!r}")

        scenes: list[dict[str, Any]] = []
        for tok, name, loc, dt, is_night, is_rain in rows:
            scenes.append(
                {
                    "scene_token": str(tok),
                    "scene_name": str(name),
                    "location": str(loc),
                    "date_captured": str(dt),
                    "is_night": bool(is_night),
                    "is_rain": bool(is_rain),
                    "stratum": _stratum_key(bool(is_night), bool(is_rain), str(loc)),
                    "condition": _condition_key(bool(is_night), bool(is_rain)),
                }
            )

        rng = random.Random(seed)
        by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sc in scenes:
            by_stratum[sc["stratum"]].append(sc)

        dev_scenes: list[dict[str, Any]] = []
        test_scenes: list[dict[str, Any]] = []
        mini_pinned: list[str] = []

        for stratum in sorted(by_stratum.keys()):
            group = list(by_stratum[stratum])
            rng.shuffle(group)

            pinned = [
                s
                for s in group
                if s["scene_token"] in mini_scene_tokens or s["scene_name"] in mini_scene_names
            ]
            unpinned = [
                s
                for s in group
                if s["scene_token"] not in mini_scene_tokens
                and s["scene_name"] not in mini_scene_names
            ]

            target_dev = max(1, round(len(group) * dev_ratio))
            if len(group) >= 2:
                target_dev = min(target_dev, len(group) - 1)

            chosen_dev = list(pinned)
            for s in pinned:
                mini_pinned.append(s["scene_name"])

            need_dev = max(0, target_dev - len(chosen_dev))
            # Never leave test empty if group has >= 2 scenes.
            if len(unpinned) > 0 and len(chosen_dev) + need_dev >= len(group) and len(group) >= 2:
                need_dev = max(0, len(unpinned) - 1)

            chosen_dev.extend(unpinned[:need_dev])
            chosen_test = unpinned[need_dev:]
            dev_scenes.extend(chosen_dev)
            test_scenes.extend(chosen_test)

        dev_tokens = {s["scene_token"] for s in dev_scenes}
        test_tokens = {s["scene_token"] for s in test_scenes}
        if not dev_tokens.isdisjoint(test_tokens):
            raise RuntimeError("Split overlap detected between dev and test!")
        if len(dev_tokens) + len(test_tokens) != len(scenes):
            raise RuntimeError("Split partition mismatch against total scenes!")

        for required_cond in ("day_dry", "day_rain", "night_dry", "night_rain"):
            dev_c = sum(1 for s in dev_scenes if s["condition"] == required_cond)
            test_c = sum(1 for s in test_scenes if s["condition"] == required_cond)
            if dev_c == 0 or test_c == 0:
                raise ValueError(
                    f"Condition {required_cond!r} missing from dev ({dev_c}) or test ({test_c})"
                )

        conn.begin()
        try:
            conn.executemany(
                "UPDATE eval_scenes SET split = ? WHERE dataset_version = ? AND scene_token = ?;",
                [
                    *[("dev", version, s["scene_token"]) for s in dev_scenes],
                    *[("test", version, s["scene_token"]) for s in test_scenes],
                ],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        conn.close()

    dev_scenes_sorted = sorted(dev_scenes, key=lambda s: s["scene_name"])
    test_scenes_sorted = sorted(test_scenes, key=lambda s: s["scene_name"])

    report = {
        "schema_version": "1.0",
        "dataset_version": version,
        "seed": seed,
        "dev_ratio_target": dev_ratio,
        "total_scenes": len(scenes),
        "mini_pinned_to_dev_scenes": sorted(set(mini_pinned)),
        "dev_summary": _summarize_scenes(dev_scenes_sorted),
        "test_summary": _summarize_scenes(test_scenes_sorted),
        "dev_scene_tokens": [s["scene_token"] for s in dev_scenes_sorted],
        "test_scene_tokens": [s["scene_token"] for s in test_scenes_sorted],
        "dev_scenes": dev_scenes_sorted,
        "test_scenes": test_scenes_sorted,
    }

    out_path = output_path if output_path is not None else eval_db_path.parent / "splits.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
