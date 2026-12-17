# AGENTS.md — SOTIF-Mine Repository Rulebook

> Immutable during active sessions. Update only between sessions for permanent repo rules.

## Directory Map
- `src/sotif_mine/` — Core Python package (`ingest/`, `geometry/`, `perception/`, `indexing/`, `retrieval/`, `agent/`, `eval/`, `api/`).
- `tests/` — Pytest suite (unit, leakage-isolation, geometry parity, E2E smoke).
- `configs/` — Frozen experiment & retrieval configs (`configs/frozen_test.yaml`).
- `data/raw/` — Raw downloaded dataset archives (gitignored).
- `data/extracted/` — Selectively extracted `samples/CAM_*`, `samples/RADAR_*`, and metadata (gitignored).
- `data/runtime/` — Runtime-only stores: `sotif_runtime.duckdb` and `sotif_vectors.lance` (gitignored).
- `eval/` — Physically isolated ground-truth store (`sotif_eval.duckdb`), splits, query suite, spot-checks.
- `experiments/` — Reproducible Module A runs (`experiments/<exp_id>/`) with configs, logs, predictions, plots.
- `logs/` — Redirected verbose install/build/test logs (gitignored).
- `research/` — Evaluation reports and error analyses.
- `cpp/` & `web/` — Late-milestone C++17 `pybind11` kernel (M7) and static Foxglove-style React/TS inspector (M8).

## Environment & Exact Commands
- **Host:** Native Windows 11, PowerShell 5.1, `uv` Python `3.11`, RTX 4070 (12 GB VRAM), 16 GB RAM.
- **Local LLM/VLM:** Ollama at `http://127.0.0.1:11434` (`SOTIF_OLLAMA_URL` override).
- **Sync deps:** `uv sync --dev`
- **Lint:** `uv run ruff check .`
- **Test:** `uv run pytest -q`
- **Env check:** `uv run sotif doctor`

## Hard Project Invariants
1. **Zero Runtime GT Leakage:** 3D GT boxes, oracle labels, and `scene.description` reside exclusively in `eval/sotif_eval.duckdb`. Runtime code (`ingest` runtime tables, `retrieval/`, `agent/`, `api/`) must never open `eval/` paths; enforce via `assert_runtime_path_allowed()`.
2. **Strict COCO <-> nuScenes Class Alignment:** Conflict labeling (`CAMERA_MISS_RADAR_CATCH`, `RADAR_MISS_CAMERA_CATCH`) covers only the 6 canonical overlapping classes (`pedestrian`, `bicycle`, `motorcycle`, `car`, `bus`, `truck`). Unmapped nuScenes categories (barriers, cones, debris, racks, strollers) are excluded from Camera-Miss labels and retained in `eval/` as an exclusion mask so real barrier/cone reflections are never labeled `RADAR_GHOST_CLUTTER`.
3. **Full Radar Signal Hygiene & 4D Readiness:** Preserve all 18 nuScenes radar fields (`x, y, z, dyn_prop, id, rcs, vx, vy, vx_comp, vy_comp, is_quality_valid, ambig_state, x_rms, y_rms, invalid_state, pdh0, vx_rms, vy_rms`) plus nullable 4D-ready `elevation_deg`.
4. **No Human Captions at Runtime:** `scene.description` and human weather/time tags are strictly banned from `sotif_runtime.duckdb`.
5. **Strict Scene-Disjoint Stratified Splits:** `dev` and `test` splits share zero scenes; both must contain night and rain scenes. Tune thresholds, prompts, and RRF weights strictly on `dev` and freeze before running `test`.
6. **Hardware Discipline (12 GB VRAM / 16 GB RAM):** Stream ingestion in chunks; never load full datasets or `nuscenes-devkit` dicts into RAM. Run Stage 1 (RT-DETRv2 / SigLIP2 image encoding on GPU) and Stage 2 (CPU SigLIP2 text encoding + Ollama VLM on GPU) in strictly separate processes.

## Context & Log Hygiene
- Run tests and installs with quiet flags (`pytest -q --tb=short`); redirect verbose install/run output to `logs/` and inspect only exit codes and targeted error slices.
- Never weaken assertions, skip failing tests, or fabricate metrics. All reported benchmark numbers must come from real executed scripts logged in `experiments/`.
