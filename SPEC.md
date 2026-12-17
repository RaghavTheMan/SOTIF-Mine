# SOTIF-Mine — Technical Specification & Architecture

## 1. Classification & Scope
- **Classification:** `HYBRID` (`ML-PROTOTYPE` + `ACADEMIC-RESEARCH` evaluation rigor under Module A; Module B full LaTeX publication package is **inactive** + local interactive `SOFTWARE` inspection tool).
- **Problem Statement:** ADAS perception validation engineers sift through synchronized Camera + Radar logs to find ISO 21448 (SOTIF) triggering conditions, especially cross-modal disagreements (camera misses in night/rain/glare caught by radar, radar multipath ghost targets, and low-RCS VRU radar misses). Visual-only RAG hallucinates 3D distances and misses radar Doppler/RCS; pure SQL cannot inspect image pixels to disambiguate a dark-road pedestrian from a guardrail multipath ghost at `(u, v)`.
- **Target Audience:** WNC (Wistron NeWeb Corp.) AMA Business Group engineering leads (Automotive Imaging Radar, Camera Modules, ADAS Field Validation), Taiwan AI/ADAS graduate research labs (NTU, NYCU, NTHU, NCKU), and Applied AI / Multimodal RAG hiring managers.

### Scope Boundaries
- **MVP (M0–M6):** Dual-scale streaming nuScenes ingestion (`v1.0-mini` + 1–2 `v1.0-trainval` parts, `samples/` keyframes only), physically isolated runtime/`eval/` DuckDB stores, NumPy deterministic 3D-radar-to-2D-camera projection & conflict engine, frozen `PekingU/rtdetr_v2_r50vd` + `google/siglip2-base-patch16-384` + DuckDB + LanceDB hybrid retrieval, Ollama VLM agentic triage loop with calibrated abstention, 50-frame manual oracle spot-check, and Module A 4-way ablation suite on Held-Out Test.
- **Full Portfolio Scope (M7–M8):** Swappable C++17 `pybind11` deterministic projection/conflict kernel (`atol=1e-6` parity + latency benchmark + automatic NumPy fallback), FastAPI + single-page React/TS Foxglove-style inspector served as static assets from FastAPI, and final reproducibility audit.
- **Out-of-Scope:** Module B LaTeX paper package; live ROS2 vehicle streaming; model training/fine-tuning; runtime LiDAR ingestion; paid cloud APIs; gated VoD/TJ4DRadSet ingestion (4D schema & adapter interface only).

---

## 2. Hard Project Invariants
1. **Zero Runtime GT Leakage:** 3D GT boxes, oracle conflict labels, and `scene.description` reside solely in `eval/sotif_eval.duckdb`.
2. **Strict COCO <-> nuScenes Class Alignment:** Conflict labeling (`CAMERA_MISS_RADAR_CATCH`, `RADAR_MISS_CAMERA_CATCH`) covers only the 6 overlapping canonical classes:
   - `pedestrian` (`person` <-> `human.pedestrian.{adult,child,construction_worker,police_officer}`)
   - `bicycle` (`bicycle` <-> `vehicle.bicycle`)
   - `motorcycle` (`motorcycle` <-> `vehicle.motorcycle`)
   - `car` (`car` <-> `vehicle.car`, `vehicle.emergency.police`)
   - `bus` (`bus` <-> `vehicle.bus.{bendy,rigid}`)
   - `truck` (`truck` <-> `vehicle.{truck,construction,trailer,emergency.ambulance}`)
   - Unmapped nuScenes objects (`movable_object.*` barriers/cones/debris, racks, strollers) are excluded from Camera-Miss labels and retained as a spatial exclusion mask so real barrier/cone returns are never mislabeled `RADAR_GHOST_CLUTTER`.
3. **Full Radar Signal Hygiene & 4D Readiness:** All 18 nuScenes radar fields plus nullable `elevation_deg` are preserved.
4. **No Human Captions at Runtime:** `scene.description` and weather/time text tags are banned from `sotif_runtime.duckdb`.
5. **Strict Scene-Disjoint Stratified Splits:** Zero scene overlap between `dev` and `test`; both splits contain night and rain scenes. Thresholds, prompts, and RRF weights are tuned strictly on `dev` and frozen before `test`.
6. **Hardware Discipline (12 GB VRAM / 16 GB RAM):** Streaming chunked ingestion; Stage 1 (RT-DETRv2, then SigLIP2 image encoding) and Stage 2 (CPU SigLIP2 text encoding + Ollama VLM) run in strictly separate processes.

---

## 3. Technical Architecture & Schemas

### Pipeline Overview
1. **Stage 1 (Offline GPU Batch, Separate Process):**
   - Selective streaming tar extractor extracts only `samples/CAM_*`, `samples/RADAR_*`, and JSON metadata.
   - Streaming loader populates `data/runtime/sotif_runtime.duckdb` (observable signals only) and `eval/sotif_eval.duckdb` (3D GT + `scene.description`).
   - Frozen `PekingU/rtdetr_v2_r50vd` (`fp16`) detects 2D COCO objects in camera frames.
   - Deterministic Geometry Engine (`GeometryBackend` protocol: `NumPyGeometryBackend` in M2, `CppGeometryBackend` in M7) projects radar points (`Radar(t_r) -> Ego(t_r) -> Global -> Ego(t_c) -> Camera(t_c) -> Image(u,v)`) and computes observable conflict candidates + isolated eval oracle labels.
   - Frozen `google/siglip2-base-patch16-384` (`fp16`) indexes full frames and conflict ROI crops into disk-backed `data/runtime/sotif_vectors.lance`.
2. **Stage 2 (Runtime Query, Agentic Triage & Inspector UI):**
   - Query Planner (Ollama structured JSON) decomposes natural-language SOTIF queries into visual sub-queries + DuckDB SQL filters.
   - SigLIP2 text encoder runs on **CPU (0 MB VRAM)** against `sotif_vectors.lance`.
   - Hybrid RRF fuses LanceDB visual hits + DuckDB observable radar/conflict hits.
   - Deterministic Geometric Verifier renders exact projected radar overlay crops + measured radar telemetry (`range`, `vx_comp`, `vy_comp`, `rcs`, `invalid_state`, `ambig_state`).
   - Local VLM Critic (Ollama, strict Pydantic JSON + calibrated abstention) synthesizes root-cause & SOTIF assessment grounded strictly in tool telemetry and images.
   - FastAPI + static React/TS Foxglove-style inspector serves live queries, camera overlays, synchronized BEV, and grounded agent traces in a single Python process.

### Dual DuckDB Schema Summary
- **`data/runtime/sotif_runtime.duckdb`:** `scenes_runtime` (no `description`), `samples`, `ego_poses` (with derived speed/yaw-rate/accel), `calibrated_sensors`, `camera_frames` (pixel stats `mean_luma`, `glare_ratio`, `blur_laplacian`), `detector_boxes_2d`, `radar_points` (18 fields + nullable `elevation_deg`), `radar_clusters`, `projected_conflicts` (`UNMATCHED_RADAR_IN_FRUSTUM`, `UNMATCHED_CAMERA_DETECTION`, `CROSS_MODAL_MATCH`).
- **`eval/sotif_eval.duckdb`:** `eval_scenes` (`description`, `is_night`, `is_rain`, `split`), `gt_boxes_3d`, `gt_boxes_2d_proj`, `eval_conflict_oracle` (`CAMERA_MISS_RADAR_CATCH`, `RADAR_GHOST_CLUTTER`, `RADAR_MISS_CAMERA_CATCH`, `CONSISTENT_AGREEMENT`, `AMBIGUOUS_HEAVY_OCCLUSION`).

---

## 4. Module A — Evaluation & 4-Way Ablation Matrix
- **Hypotheses:**
  - `H1`: Hybrid SigLIP2 + DuckDB SQL retrieval outperforms both Visual-only RAG and Telemetry-only SQL on cross-modal SOTIF queries (`Recall@10`, `MRR`, `mAP`).
  - `H2`: Deterministic projected radar overlays + measured telemetry yield higher `Attribution F1` and near-100% `Numeric/Spatial Faithfulness` vs. ungrounded VLMs.
  - `H3`: Calibrated abstention rules improve `Abstention Accuracy` without collapsing true-conflict recall.
- **Ablation Systems (Frozen Held-Out `test` Split):**
  - `B1 — Visual-Only RAG`: SigLIP2 frame retrieval + VLM critic on raw image only.
  - `B2 — Telemetry-Only SQL`: Query Planner -> DuckDB observable radar/detector/conflict SQL only.
  - `B3 — Hybrid Non-Agentic`: Fixed SigLIP2 + DuckDB RRF + deterministic conflict rule (no query decomposition or VLM critic).
  - `S4 — Full Agentic SOTIF-Mine`: Planner -> Hybrid RRF -> Deterministic Verifier -> Local VLM Critic with calibrated abstention.
- **Two-Tier Deterministic-Oracle Benchmark (Zero LLM-as-a-Judge):**
  - **Tier 1:** ~60–100 NL queries across 4 regimes (Visual-semantic, Kinematic/radar, Cross-modal conflict, Unanswerable/abstention) scored exhaustively on `Recall@5/10/20`, `MRR`, `mAP` with bootstrap 95% CIs.
  - **Tier 2:** ~150–300 top-K query-frame pairs + abstention set scored programmatically for Macro/Per-class `Attribution F1`, `Abstention Accuracy`, and `Numeric/Spatial Faithfulness` (`+-0.2 m`, `+-0.2 m/s`, `+-0.5 dBsm`).
  - **Oracle Gate (M5):** 50-frame stratified manual spot-check (`eval/oracle_spotcheck_50.json`), requiring `>= 85%` oracle precision before M6 evaluation.

---

## 5. Decision Log (ADRs)
- **ADR-001 (Dual-Scale Corpus):** Use `nuScenes v1.0-mini` (10 scenes) for fast dev/CI + 1–2 `v1.0-trainval` blob parts (~85–170 scenes, keyframes only) on `G:` for held-out evaluation; defer gated VoD/TJ4DRadSet while keeping a 4D-ready radar schema & adapter interface.
- **ADR-002 (Conflict Ground-Truthing):** Audit frozen Apache-2.0 `PekingU/rtdetr_v2_r50vd` against raw nuScenes radar geometry and isolated 3D GT boxes with strict 6-class COCO↔nuScenes alignment and barrier/cone ghost-exclusion masking.
- **ADR-003 (Zero LLM-as-a-Judge Benchmark):** Two-tier deterministic oracle + 50-frame manual spot-check; ban `scene.description` at runtime; enforce stratified scene-disjoint `dev`/`test` splits.
- **ADR-004 (Native Windows + Dual-Backend Geometry):** Run primary Python `3.11` (`uv`) + Ollama pipeline on Native Windows; build `NumPyGeometryBackend` first (M2) and `CppGeometryBackend` (`pybind11`, `atol=1e-6` parity + latency benchmark + automatic fallback) in M7.
- **ADR-005 (FastAPI + Static React/TS Inspector):** Schedule UI late (M8) as a single-page read-only Foxglove-style inspector built to static assets served directly by FastAPI (single lightweight process alongside Ollama).
- **ADR-006 (M4 VLM Smoke Selection Gate):** Explicitly benchmark `qwen3-vl:8b` (testing `think: false` if supported in Ollama) vs. `qwen2.5vl:7b` on a 10-frame smoke benchmark for JSON schema reliability, latency, and VRAM headroom before locking the M4/M6 critic model.
- **ADR-007 (M5 Meta-First Blob Recommendation):** Inspect `v1.0-trainval_meta.tgz` first to rank blob parts by night + rain coverage before extracting `v1.0-trainval` blobs.

---

## 6. Risk Register
1. **Night/rain imbalance across trainval blobs** -> Inspect `v1.0-trainval_meta.tgz` first (ADR-007) to select 2 night/rain-rich blob parts.
2. **VLM thinking tokens or JSON schema non-compliance** -> Empirical 10-frame smoke benchmark comparing `qwen3-vl:8b` (`think: false`) vs. `qwen2.5vl:7b` in M4 (ADR-006).
3. **Oracle false positives from occluded/unmapped 3D GT** -> Enforce `visibility_level >= 2`, `num_lidar_pts >= 1`, 6-class mapping, barrier/cone exclusion mask, and 50-frame manual spot-check (`>= 85%` target).
4. **16 GB RAM / 12 GB VRAM contention** -> Streaming DuckDB/tar ingestion, capped GPU batch sizes, strict Stage 1 / Stage 2 process separation, static UI served from FastAPI.
5. **Missing Windows C++ compiler in M7** -> Compile & benchmark `pybind11` module via VS Build Tools or WSL2 `Ubuntu-24.04` while keeping automatic NumPy fallback.
