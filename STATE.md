# STATE.md — Session Handoff

- **Current Phase:** Phase 3 — Milestone Execution Loop
- **Last Completed Milestone:** M5 — Full-Scale Trainval Corpus Ingestion, Query Suite & 50-Frame Oracle Audit (`passed`)
- **Next Milestone:** M6 — Module A Scientific Evaluation, Controlled Ablations & Error Analysis (`pending`, start in fresh session)
- **Latest Verified Commit:** See `git log -1 --oneline`
- **Verified Environment & `v1.0-mini` CI Stores (preserved untouched):**
  - OS / Env: Windows 11 (PowerShell 5.1), Python `3.11.18` via `uv`, NVIDIA GeForce RTX 4070 (`11.99 GiB` VRAM)
  - Extracted (`data/extracted/v1.0-mini`): `13` metadata JSONs, `2,424` camera keyframes, `2,020` radar keyframes (`458.7 MB`)
  - Runtime DB (`data/runtime/sotif_runtime.duckdb`): `10` `scenes_runtime`, `404` `samples`, `2,424` `camera_frames`, `2,020` `radar_sweeps`, `170,241` `radar_points`
  - Eval DB (`eval/sotif_eval.duckdb`): `10` `eval_scenes`, `18,538` `gt_boxes_3d`
  - LanceDB (`data/runtime/sotif_vectors.lance`): `2,424` `frame_vectors` + `9,175` `roi_vectors` (`35.36 MB`)
  - Locked Critic VLM (`configs/m4_vlm_locked.yaml`): `qwen2.5vl:7b` (`think=None`)
- **Verified M5 Full-Scale `v1.0-trainval` Artifacts & Metrics (version-scoped):**
  - Raw Archives (`data/raw/`): `v1.0-trainval_meta.tgz`, `v1.0-trainval06_blobs.tgz` (27.5 GB), `v1.0-trainval10_blobs.tgz` (41.7 GB)
  - Meta-First Analysis (`eval/trainval/meta_blob_analysis.json`): Part 10 + Part 06 ranked `#1` (`diversity_score=535.1`, `170` scenes: `85` night, `72` rain, `16` night+rain, `29` day-dry across `boston-seaport`, `singapore-hollandvillage`, `singapore-queenstown`)
  - Selective Extraction (`data/extracted/v1.0-trainval`): `13` meta JSONs, `41,184` camera keyframes, `34,315` radar keyframes (`454,276` non-keyframe/LiDAR files skipped), `9.41 GB` extracted, `887.59 MB` peak RSS
  - Dual-DB Streaming Ingest (`1,774.2 MB` peak RSS `< 10 GB`):
    - Runtime DB (`data/runtime/trainval/sotif_runtime.duckdb`): `170` `scenes_runtime`, `6,864` `samples`, `9,350` `calibrated_sensors`, `75,504` `ego_poses`, `41,184` `camera_frames`, `34,320` `radar_sweeps`, `2,772,135` `radar_points`
    - Eval DB (`eval/trainval/sotif_eval.duckdb`): `170` `eval_scenes`, `183,319` `gt_boxes_3d`
  - Stage 1 RT-DETRv2 Detection (scene-checkpointed, `24m48s`): `41,184` frames, `568,704` total detections, `386,207` canonical detections, `2,008.09 MB` peak VRAM (`3,132.0 MB` reserved, `< 4 GB`)
  - Deterministic Conflicts & Isolated Oracle (`NumPyGeometryBackend`, `6m24s`): `1,213,880` `radar_clusters`, `1,261,389` `projected_conflicts` (`799,646` `UNMATCHED_RADAR_IN_FRUSTUM`, `47,509` `UNMATCHED_CAMERA_DETECTION`, `414,234` `CROSS_MODAL_MATCH`); `221,553` `gt_boxes_2d_proj`, `1,261,389` `eval_conflict_oracle` (`11,835` `CAMERA_MISS_RADAR_CATCH`, `459,424` `RADAR_GHOST_CLUTTER`, `12,088` `RADAR_MISS_CAMERA_CATCH`, `330,547` `CONSISTENT_AGREEMENT`, `17,452` `EXCLUDED_UNMAPPED_OBJECT`, `430,043` `AMBIGUOUS_HEAVY_OCCLUSION`)
  - Stage 1 SigLIP2 Indexing (`data/runtime/trainval/sotif_vectors.lance`, scene-checkpointed, `29m46s`): `41,184` `frame_vectors` + `154,033` capped `roi_vectors` (`768`-d, `414,234` `CROSS_MODAL_MATCH` excluded), `1,336.88 MB` peak VRAM (`2,032.0 MB` reserved), `1,725.25 MB` peak RSS
  - Scene-Disjoint Stratified Splits (`eval/trainval/splits.json`): `68` `dev` (`12` day-dry, `22` day-rain, `28` night-dry, `6` night-rain; `5` overlapping `v1.0-mini` scenes pinned to `dev`) / `102` `test` (`17` day-dry, `34` day-rain, `41` night-dry, `10` night-rain), `0` scene/frame overlap
  - 4-Regime Benchmark Query Suite (`eval/trainval/benchmark_queries.json`): `80` deterministic queries (`20` `visual_semantic`, `20` `kinematic_radar`, `20` `cross_modal_conflict`, `20` `unanswerable_abstention`)
  - Human 50-Frame Oracle Spot-Check Audit (`eval/trainval/oracle_spotcheck_50.json`, `eval/trainval/oracle_spotcheck_audit.json`, single-annotator across `50` unique frames / `50` unique scenes):
    - Counts: `39` Correct / `4` Incorrect / `7` Uncertain (`50` reviewed)
    - Decided precision: `39/43 = 90.70%` (Wilson 95% CI `[78.40%, 96.32%]`, **PASS >= 85% gate**)
    - Strict all-frame rate: `39/50 = 78.00%` (Wilson 95% CI `[64.76%, 87.25%]`)
    - Per-label breakdown (decided precision / strict rate):
      - `CAMERA_MISS_RADAR_CATCH`: `13/13 = 100.0%` (CI `[77.19%, 100.0%]`; `13/15 = 86.67%` strict, `2` uncertain)
      - `RADAR_GHOST_CLUTTER`: `11/12 = 91.67%` (CI `[64.61%, 98.51%]`; `11/15 = 73.33%` strict, `1` incorrect, `3` uncertain)
      - `RADAR_MISS_CAMERA_CATCH`: `8/10 = 80.00%` (CI `[49.02%, 94.33%]`; `8/10 = 80.00%` strict, `2` incorrect)
      - `CONSISTENT_AGREEMENT`: `3/4 = 75.00%` (CI `[30.06%, 95.44%]`; `3/5 = 60.00%` strict, `1` incorrect, `1` uncertain)
      - `EXCLUDED_UNMAPPED_OBJECT`: `4/4 = 100.0%` (CI `[51.01%, 100.0%]`; `4/5 = 80.00%` strict, `1` uncertain)
    - Observed edge cases / caveats: single-annotator visual audit; 2D depth-overlap occlusion (`sc_35`); fast-passing motion blur / radar-camera timestamp lag (`sc_37`); `bev_margin` false agreement (`sc_45`); dark/low-luma nighttime visual ambiguity (`7/7` uncertain frames at night, `5/7` in `night_rain`).
  - Verification Gates: `uv run ruff check .` (`0` errors), `uv run pytest -q` (`47 passed`, `0` failures).
- **Active Blockers:** None.
- **Next Resume Command (Fresh Session for M6):**
  1. Run `uv run pytest -q` to verify clean baseline (`47 passed`).
  2. Read `SPEC.md` Section 4, `milestones.json` (`M6`), `configs/m4_vlm_locked.yaml`, and `eval/trainval/oracle_spotcheck_audit.json`.
  3. Tune thresholds, prompts, and RRF weights strictly on `v1.0-trainval` `dev` (`68` scenes), freeze `configs/frozen_test.yaml`, and execute B1 / B2 / B3 / S4 ablations on Held-Out `test` (`102` scenes) with bootstrap 95% CIs, plots, and >= 10 categorized failure cases in `research/eval_report.md`.
