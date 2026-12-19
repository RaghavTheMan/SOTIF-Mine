# SOTIF-Mine

**Multimodal ADAS Corner-Case Retrieval & Radar-vs-Camera Sensor-Conflict Triage Agent**

SOTIF-Mine indexes synchronized automotive camera and radar logs (nuScenes `v1.0-mini` and night/rain-rich `v1.0-trainval` Parts `06 + 10`) into physically isolated runtime and evaluation DuckDB stores, fuses **SigLIP2** visual embeddings (disk-backed LanceDB) with deterministic **radar-to-camera projection & conflict telemetry** (Reciprocal Rank Fusion), and runs a **local VLM triage critic** (`qwen2.5vl:7b` via Ollama) with calibrated abstention and strict numeric citation verification. A **C++17 `pybind11` geometry kernel** accelerates the deterministic projection/clustering/matching pipeline by **16.76×** (p50) with automatic NumPy fallback, and a single-process **FastAPI + Foxglove-style React/TypeScript inspector** visualizes synchronized camera overlays, ego-frame BEV radar clusters, Doppler velocity vectors, and grounded agent traces.

---

## Live Inspector UI

Served directly as built static assets (`web/dist/`) from a single Python process (`uv run sotif serve` — zero resident Node dev server). Reviewers can run live `S4` queries through Ollama or instantaneously inspect 6 curated Held-Out `test` cases (`CAMERA_MISS_RADAR_CATCH`, `RADAR_GHOST_CLUTTER`, `RADAR_MISS_CAMERA_CATCH`, `CONSISTENT_AGREEMENT`, `BEYOND_RELIABLE_RANGE` abstention, and 4D elevation query-guard abstention).

![SOTIF-Mine Inspector — Camera Miss Caught by Radar (cm_20)](docs/assets/inspector_camera_miss.png)

*Held-Out `test` case `cm_20` (`scene-1018`, `singapore-queenstown`, `CAM_BACK`, luma `35.8`): nighttime motorcycle at `5.49 m`, `7.23 m/s`, `-1.0 dBsm` missed by camera detector but caught by radar (`cf000`). Clicking any conflict marker, ROI, BEV cluster, or table row synchronizes Camera Projection Overlay ↔ BEV ↔ Telemetry ↔ Grounded Trace (`PASS · 7 matched / 0 mismatch / 0 fabricated`).*

![SOTIF-Mine Inspector — Calibrated Range Abstention (abs_11)](docs/assets/inspector_abstention.png)

*Held-Out `test` case `abs_11` (`scene-1073`, `singapore-hollandvillage`, `CAM_BACK_RIGHT`): unmatched radar target `cf020` at `55.99 m` clearly sits outside the dashed red `50m cutoff` ring on the ego-frame BEV canvas, triggering deterministic `BEYOND_RELIABLE_RANGE` calibrated abstention.*

---

## Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1 — Offline GPU Batch (Separate Process)"]
        A["Selective tar extractor\n(CAM_* / RADAR_* keyframes)"] --> B["RT-DETRv2 fp16\n(PekingU/rtdetr_v2_r50vd)"]
        A --> C["Streaming Dual-DB Ingest"]
        B --> D["Geometry Engine\n(C++17 pybind11 / NumPy fallback)"]
        C --> D
        D --> E["SigLIP2 Image Encoder\n(google/siglip2-base-patch16-384)"]
    end

    subgraph STORES["Physically Isolated Stores"]
        RT[("Runtime Only\nsotif_runtime.duckdb\nsotif_vectors.lance")]
        EV[("Isolated Eval Only\nsotif_eval.duckdb\n(3D GT + scene.description)")]
    end

    C --> RT
    C -. "eval-only" .-> EV
    D --> RT
    D -. "oracle labels" .-> EV
    E --> RT

    subgraph S2["Stage 2 — Runtime Query & Inspector (0 MB PyTorch VRAM)"]
        Q["Natural-Language SOTIF Query"] --> P["Ollama Query Planner\n(qwen2.5vl:7b JSON)"]
        P --> VIS["CPU SigLIP2 Text Encoder\n(LanceDB Frame + ROI)"]
        P --> SQL["DuckDB Observable SQL\n(Radar / Kinematics / Pixel Stats)"]
        VIS --> RRF["Hybrid RRF Fusion"]
        SQL --> RRF
        RT --> VIS
        RT --> SQL
        RRF --> V["Deterministic Geometric Verifier\n(Overlays + Exact Telemetry)"]
        V --> CR["VLM Critic + Specialized Schemas\n& Calibrated Abstention"]
    end

    CR --> UI["FastAPI + Static React/TS Inspector\n(Camera Overlay ↔ BEV ↔ Trace)"]
```

### Hard Engineering Invariants
1. **Zero Runtime GT Leakage:** 3D GT boxes, oracle conflict labels, and `scene.description` reside solely in `eval/sotif_eval.duckdb`. Runtime packages (`indexing/`, `retrieval/`, `agent/`, `api/`) are blocked from `eval/` via `assert_runtime_path_allowed()` and statically verified by `tests/test_leakage_isolation.py`. Precomputed showcase cases strip all oracle/GT keys via an explicit runtime-only whitelist.
2. **Strict 6-Class COCO ↔ nuScenes Alignment:** Conflict attribution covers only `{pedestrian, bicycle, motorcycle, car, bus, truck}`. Unmapped nuScenes objects (barriers, cones, debris, racks, strollers) are retained solely in `eval/` as a spatial exclusion mask so real barrier/cone reflections are never mislabeled `RADAR_GHOST_CLUTTER`.
3. **Full Radar Signal Hygiene & 4D Readiness:** All 18 nuScenes radar fields (`x, y, z, dyn_prop, id, rcs, vx, vy, vx_comp, vy_comp, is_quality_valid, ambig_state, x_rms, y_rms, invalid_state, pdh0, vx_rms, vy_rms`) plus nullable `elevation_deg` are preserved. Queries requesting 4D elevation angles trigger calibrated abstention (`OUT_OF_CORPUS_OR_NO_EVIDENCE`).
4. **No Human Captions at Runtime:** `scene.description` and human weather/time tags are banned from `sotif_runtime.duckdb`.
5. **12 GB VRAM / 16 GB RAM Discipline:** Stage 1 (RT-DETRv2: `2.0 GB` peak VRAM, SigLIP2 image encoding: `1.3 GB` peak VRAM) and Stage 2 (CPU SigLIP2 text encoding: `0` CUDA bytes, Ollama `qwen2.5vl:7b`: `7.14 GiB` peak VRAM) run in strictly separate processes. Streaming dual-DB ingestion peaked at `1.77 GB` RSS.

---

## Verified Benchmark Results

Full methodology, freeze SHA-256 (`f68f47e6134ca893b4365fcb9abd51e070faf5e2cf66de5da8afe93718caacb1`), bootstrap CIs, and 12 categorized failure cases are documented in [`research/eval_report.md`](research/eval_report.md). All reported numbers come from logged executions under `experiments/`.

### 1. M5 Full-Scale Corpus & 50-Frame Human Oracle Spot-Check
- **Corpus (`v1.0-trainval` Parts `06 + 10`):** `170` scenes (`85` night, `72` rain, `16` night+rain, `29` day-dry across `boston-seaport`, `singapore-hollandvillage`, `singapore-queenstown`), `41,184` camera keyframes, `34,320` radar sweeps (`2,772,135` radar points), `568,704` RT-DETRv2 detections, `1,261,389` projected conflicts, `154,033` capped conflict ROI vectors (`768`-d LanceDB).
- **Scene-Disjoint Stratified Splits (`eval/trainval/splits.json`):** `68` `dev` / `102` `test` (`0` scene or frame overlap; `5` scenes shared with `v1.0-mini` pinned to `dev`).
- **50-Frame Manual Oracle Audit (`eval/trainval/oracle_spotcheck_audit.json`):**
  - Decided precision: **`39/43 = 90.70%`** (Wilson 95% CI `[78.40%, 96.32%]` — passes `>= 85%` gate)
  - Strict all-frame rate: **`39/50 = 78.00%`** (Wilson 95% CI `[64.76%, 87.25%]`)
  - Per-label decided precision: `CAMERA_MISS_RADAR_CATCH` `13/13 (100.0%)`, `RADAR_GHOST_CLUTTER` `11/12 (91.7%)`, `RADAR_MISS_CAMERA_CATCH` `8/10 (80.0%)`, `CONSISTENT_AGREEMENT` `3/4 (75.0%)`, `EXCLUDED_UNMAPPED_OBJECT` `4/4 (100.0%)`
  - **Caveat:** Single-annotator visual audit; `7/7` uncertain frames occurred at night (`5/7` in `night_rain`).

### 2. M6 Held-Out `test` 4-Way Ablation (`102` Scenes, Frozen Config)

**Tier 1 — Retrieval (`60` answerable `test` queries, capped `Recall@k`, `n_boot=2000`):**

| System | Overall `Recall@10` | Overall `MRR@20` | Overall `mAP@20` | Cross-Modal `Recall@10` | Mean Latency |
| --- | :---: | :---: | :---: | :---: | :---: |
| `B1` Visual-Only RAG | `0.4067` | `0.5246` | `0.3296` | `0.2950` | `13,579 ms` |
| `B2` Telemetry-Only SQL | `0.3767` | `0.4635` | `0.3194` | `0.3950` | `1,425 ms` |
| `B3` Hybrid Non-Agentic | `0.4233` | `0.5597` | `0.3126` | `0.3050` | `1,448 ms` |
| **`S4` Full Agentic SOTIF-Mine** | **`0.5167`** | **`0.6191`** | **`0.4269`** | **`0.4550`** | `12,769 ms` |

- Paired bootstrap `S4` gains on overall `Recall@10`: **`+0.1100` vs `B1`** (`p=0.011`), **`+0.1400` vs `B2`** (`p<0.001`), **`+0.0933` vs `B3`** (`p=0.029`).
- Overall `mAP@20`: **`+0.0973` vs `B1`** (`p=0.022`), **`+0.1075` vs `B2`** (`p=0.005`), **`+0.1142` vs `B3`** (`p=0.005`).

![Tier 1 Retrieval by Regime](experiments/m6_heldout_test/plots/tier1_retrieval_by_regime.png)

**Tier 2 — Paired Balanced H2 Diagnostic (`60` canonical + `15` `AMBIGUOUS_HEAVY_OCCLUSION`) & Query Abstention (`80` `test` queries):**

| System | Bal. Full F1 | Bal. Sel. F1 | Adm. % | Ambig. Abstain % | Faith. Pass % | Query Abs. Acc | Query Abs. F1 | True-Conflict Rec |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` Visual-Only | `0.1000` | `0.1000` | `52.0%` | `73.3%` | `85.3%`* | `0.3750` | `0.4444` | `0.4000` |
| `B2` Telemetry-SQL | N/A | N/A | N/A | N/A | N/A | `0.7875` | `0.5641` | `0.9500` |
| `B3` Non-Agentic Rule | **`0.7709`** | **`0.7709`** | `100.0%` | `0.0%` | N/A | `0.7500` | `0.0000` | `1.0000` |
| **`S4` Full Agentic** | `0.5406` | `0.6667` | **`100.0%`** | **`86.7%`** | **`96.0%`** | **`0.8250`** | **`0.7200`** | **`0.9500`** |

*\*`B1` matched `0` telemetry values and passed only by abstaining on `64/75` conflicts, missing core citations on all `11` non-abstained frames. `S4` achieved **`467` exact numeric matches, `0` fabricated values, and `0` structured field mismatches** across all `255` evaluated conflicts (the `3` balanced failures were free-text prose unit-slip regex artifacts such as writing `"50.0 m/s"` for the `"50.0 m"` range cutoff).*

**Honest Hypothesis Verdicts:**
- **`H1` (Hybrid Retrieval): SUPPORTED** — `S4` leads across overall `Recall@10`, `MRR@20`, and `mAP@20` with statistically significant paired bootstrap gains over `B1`, `B2`, and `B3`.
- **`H2` (Grounded Verification & Attribution): PARTIALLY SUPPORTED** — Specialized Pydantic schemas raise physical admissibility from `52.0%` (`B1`) to **`100.0%`** (`S4`), faithfulness reaches **`96.0%`** (`0` structured mismatches/fabrications), and ambiguous abstention jumps from `0.0%` (`B3`) to **`86.7%`** (`S4`). However, on the `60` canonical balanced conflicts, the dev-tuned deterministic radar rule (`B3`) achieves higher canonical Macro-F1 (`0.7709`) than `S4` (`0.5406` full, `0.6667` selective) because `qwen2.5vl:7b` is conservative on small/dark `CAMERA_MISS_RADAR_CATCH` crops (`0/15` TP in the balanced diagnostic, `23/60` abstained) — at the cost of `B3` having `0.0%` abstention on both ambiguous conflicts and unanswerable queries.
- **`H3` (Calibrated Abstention): SUPPORTED** — `S4` achieves the best abstention accuracy (`0.8250`), F1 (`0.7200`), and reason match (`0.8500`, `17/20`) while preserving `95.0%` (`19/20`) true-conflict recall.

![Tier 2 Attribution, Faithfulness, and Abstention](experiments/m6_heldout_test/plots/tier2_attribution_faithfulness_abstention.png)

![Confusion Matrices: B1 vs S4](experiments/m6_heldout_test/plots/confusion_matrices_b1_vs_s4.png)

### 3. M7 C++17 `pybind11` Deterministic Geometry Kernel
Compiled in WSL2 `Ubuntu-24.04` (`GCC 13.3.0`, C++17 strict IEEE-754 `-O3 -Wall -Wextra -Wpedantic`, zero `-ffast-math`; CPU: `AMD Ryzen 5 5600X`) and verified against `NumPyGeometryBackend` on `240` real `v1.0-mini` frames (`1,200` sweeps, `83,118` radar points, `6,759` clusters, `3,552` GT 3D boxes):

- **Numerical Parity (`atol=1e-6`):** `passed=true`, **`0` bool/int mismatches** (`u_in_frustum` max error `3.51e-11 px`, `v_in_frustum` `1.17e-11 px`, `depth/cam/ego` `1.42e-13 m`, `vel` `1.42e-14 m/s`, `iou_matrix` `0.0`).
- **Automatic Fallback:** On native Windows without a compiled `.pyd`, `get_geometry_backend()` automatically falls back to `NumPyGeometryBackend`.

| Stage (`240` frames × `5` repeats) | C++17 p50 | NumPy p50 | p50 Speedup | Batch Speedup | C++17 Throughput |
| --- | :---: | :---: | :---: | :---: | :---: |
| `project_radar_to_camera` (5 sweeps/frame) | `23.23 us` | `283.90 us` | **`12.22×`** | `12.19×` | `40,952 fps` |
| `cluster_radar_points` | `2.77 us` | `92.58 us` | **`33.47×`** | `25.37×` | `162,241 fps` |
| `match_clusters_to_boxes_2d` | `2.43 us` | `72.70 us` | **`29.94×`** | `25.04×` | `286,437 fps` |
| **`combined_runtime_frame_pipeline`** | **`29.41 us`** | **`492.93 us`** | **`16.76×`** | **`17.34×`** | **`28,880 fps`** |
| `project_boxes_3d_to_2d` | `4.65 us` | `650.06 us` | **`139.80×`** | `122.54×` | `187,557 fps` |
| `compute_iou_matrix` | `0.88 us` | `18.81 us` | **`21.39×`** | `12.67×` | — |

Raw results: [`experiments/geom_benchmark/results.json`](experiments/geom_benchmark/results.json).

---

## Quickstart & Reproducibility

### Prerequisites
- Python `3.11` with [`uv`](https://docs.astral.sh/uv/)
- Node.js `20+` & `npm` (only needed to build static `web/dist/` assets; not needed at runtime)
- Local [Ollama](https://ollama.com/) with `qwen2.5vl:7b` pulled (`ollama pull qwen2.5vl:7b`) for live `S4` queries (not needed for inspecting precomputed Held-Out `test` showcase cases)
- NVIDIA GPU (`>= 8 GB` VRAM recommended; tested on RTX 4070 `12 GB`)

### Install, Build & Launch Inspector
```powershell
# 1. Install Python dependencies (including FastAPI & Uvicorn)
uv sync --dev

# 2. Verify CUDA, DuckDB, LanceDB, and Ollama
uv run sotif doctor

# 3. Build static Foxglove-style inspector UI (zero resident Node server)
cd web
npm install
npm run build
cd ..

# 4. Launch single-process FastAPI + static UI inspector at http://127.0.0.1:8000
uv run sotif serve
```

### Full Pipeline CLI Reference
```powershell
# Ingest & build Stage 1 stores (v1.0-mini or v1.0-trainval)
uv run sotif inspect-meta --meta data/raw/v1.0-trainval_meta.tgz
uv run sotif ingest --version v1.0-mini
uv run sotif detect --version v1.0-mini
uv run sotif build-conflicts --version v1.0-mini
uv run sotif index --version v1.0-mini

# Stage 2 retrieval & live agentic triage
uv run sotif retrieve --mode hybrid --query "pedestrian at night" --version v1.0-trainval
uv run sotif triage --query "camera misses moving object within 30m" --version v1.0-trainval

# Module A reproducible evaluation (frozen Held-Out test config)
uv run sotif eval --split test --config configs/frozen_test.yaml
```

### Optional: Build C++17 `pybind11` Geometry Kernel (Linux / WSL2)
```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
pytest -q tests/test_cpp_parity.py tests/test_geometry.py
```

### Verification Commands
```powershell
uv run ruff check .
uv run pytest -q
```

---

## Repository Map

| Path | Description |
| --- | --- |
| `src/sotif_mine/ingest/` | Selective streaming tar extractor, isolated dual-DB loader, ego kinematics, pixel stats, 4D radar adapter |
| `src/sotif_mine/geometry/` | `GeometryBackend` protocol, `NumPyGeometryBackend`, `CppGeometryBackend`, clustering & conflict builder |
| `src/sotif_mine/perception/` | Stage 1 frozen RT-DETRv2 2D detector (`fp16`, scene-checkpointed) |
| `src/sotif_mine/indexing/` | Stage 1 frozen SigLIP2 full-frame & conflict-ROI LanceDB indexer |
| `src/sotif_mine/retrieval/` | CPU SigLIP2 visual retriever, DuckDB telemetry SQL retriever, Hybrid RRF fusion |
| `src/sotif_mine/agent/` | Query Planner, Deterministic Geometric Verifier, specialized-schema VLM Critic, calibrated abstention |
| `src/sotif_mine/eval/` | Isolated oracle builder, splits, 80-query benchmark suite, faithfulness scorer, ablation runner & plots |
| `src/sotif_mine/api/` | Runtime-isolated FastAPI backend, sanitized Held-Out showcase loader, frame/BEV hydrator |
| `cpp/` | Cross-platform C++17 `pybind11` projection, clustering, matching, 3D→2D box & IoU kernel |
| `web/` | Single-page Vite + React 18 + TypeScript 5 Foxglove-style inspector UI (builds to `web/dist/`) |
| `configs/frozen_test.yaml` | Frozen M6 evaluation config (`SHA-256` logged prior to Held-Out `test`) |
| `research/eval_report.md` | Full Module A scientific evaluation report with 12 real categorized failure cases |
| `experiments/` | Reproducible M4/M6/M7 experiment logs, JSON summaries, and 300-DPI plots |
| `SPEC.md` | Technical specification, invariants, schemas, and Architecture Decision Records (ADRs) |
| `tests/` | Unit, leakage-isolation, split-integrity, geometry parity, E2E agent, and FastAPI tests |
