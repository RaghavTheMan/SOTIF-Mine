# STATE.md — Session Handoff

- **Current Phase:** Phase 3 — Milestone Execution Loop
- **Last Completed Milestone:** M1 — Streaming Extraction & Isolated Dual-DB Ingestion (`v1.0-mini`) (`passed`)
- **Next Milestone:** M2 — Deterministic Geometry, Frozen RT-DETRv2 & Conflict Engine (NumPy) (pending user approval)
- **Latest Verified Commit:** M1 implementation (pending commit below, see `git log -1 --oneline`)
- **Verified Environment & M1 Ingestion Metrics:**
  - OS / Env: Windows 11 (PowerShell 5.1), Python `3.11.18` via `uv`, NVIDIA GeForce RTX 4070 (`11.99 GiB` VRAM)
  - Extracted (`data/extracted/v1.0-mini`): `13` metadata JSONs, `2,424` camera keyframes, `2,020` radar keyframes (`458.7 MB` extracted; `26,767` non-keyframe/LiDAR/map files skipped)
  - Runtime DB (`data/runtime/sotif_runtime.duckdb`): `10` `scenes_runtime`, `404` `samples`, `110` `calibrated_sensors`, `4,444` `ego_poses`, `2,424` `camera_frames`, `2,020` `radar_sweeps`, `170,241` `radar_points` (all 18 fields + `NULL` `elevation_deg`; 21 nuScenes `NaN` empty-sweep sentinels mapped to 0 points)
  - Eval DB (`eval/sotif_eval.duckdb`): `10` `eval_scenes`, `18,538` `gt_boxes_3d` (with 6-class canonical mapping & `is_exclusion_mask`)
  - Parity & Memory: `170,241 / 170,241` radar points across `2,020 / 2,020` sweeps match `nuscenes-devkit` `RadarPointCloud.from_file()` (`disable_filters()`) with `0.0` max abs diff; streaming ingest peak RSS `749.73 MB` (`< 2,048 MB`)
  - Quality Gates: `uv run ruff check .` (`0` errors), `uv run pytest -q` (`20 passed`)
- **Key Notes & Carry-Forwards:**
  - `v1.0-trainval_meta.tgz` remains untouched in workspace root (read-only metadata inspection only; will be inspected/moved properly in M5).
  - Read-only `v1.0-trainval_meta.tgz` side check: **Part 10** (`scene-1007`..`scene-1110`: 85 night, 16 rain, 16 night+rain) + **Part 06** (`scene-0535`..`scene-0655`: 56 rain) give the strongest night + rain coverage (with Part 09 / Part 05 noted for boundary/rain alternatives).
  - M4 carry-forward: benchmark `qwen3-vl:8b` (including `think: false` if supported) vs. `qwen2.5vl:7b` on 10 frames before locking critic VLM.
- **Active Blockers:** None.
- **Next Resume Command:** `uv run pytest -q` followed by executing Milestone 2 upon user sign-off.
