# SOTIF-Mine

**Multimodal ADAS Corner-Case Retrieval & Radar-vs-Camera Sensor-Conflict Triage Agent**

SOTIF-Mine indexes synchronized automotive camera and radar logs (nuScenes `v1.0-mini` and night/rain-rich `v1.0-trainval` Parts `06 + 10`) into physically isolated runtime and evaluation DuckDB stores, fuses **SigLIP 2** visual embeddings (disk-backed LanceDB) with deterministic **radar-to-camera projection & conflict telemetry** (Reciprocal Rank Fusion), and runs **local open-weight VLM triage critics** (`qwen2.5vl:7b` and `gemma3:12b` via Ollama) with conflict-type-specialized Pydantic JSON schemas, calibrated abstention, and strict numeric citation verification. A **C++17 `pybind11` geometry kernel** (strict IEEE-754, zero `-ffast-math`) accelerates the combined runtime pipeline by **15.81×** (p50, **23,657 FPS**) on `600` held-out `v1.0-trainval` frames (`200.70×` on 3D→2D GT box projection) with automatic NumPy fallback, and a single-process **FastAPI + Foxglove-style React/TypeScript inspector** visualizes synchronized camera overlays, ego-frame BEV radar clusters, Doppler velocity vectors, and grounded agent traces. Full submission-ready manuscripts are included under `paper/` (`paper/main.pdf` for Elsevier *Robotics and Autonomous Systems*, `paper/main_techrxiv.pdf` for IEEE TechRxiv).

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
5. **12 GB VRAM / 16 GB RAM Discipline:** Stage 1 (RT-DETRv2: `2.0 GB` peak VRAM, SigLIP 2 image encoding: `1.3 GB` peak VRAM) and Stage 2 (CPU SigLIP 2 text encoding: `0` CUDA bytes; Ollama `qwen2.5vl:7b`: `7.14 GiB` peak VRAM, `gemma3:12b`: `9.54 GiB` peak VRAM) run in strictly separate processes. Streaming dual-DB ingestion peaked at `1.77 GB` RSS.

---

## Verified Benchmark Results

Full frozen configs (`configs/frozen_test.yaml`, SHA-256 `f68f47e6...caacb1`; `configs/frozen_test_v2.yaml`, SHA-256 `63c0e0cb...f9886`), bootstrap CIs, external validity audits, and 12 categorized failure cases are documented in [`paper/main.pdf`](paper/main.pdf), [`paper/main_techrxiv.pdf`](paper/main_techrxiv.pdf), and [`research/eval_report.md`](research/eval_report.md). All reported numbers come from logged executions under `experiments/` and `eval/`.

### 1. Full-Scale Corpus & Multi-Rater 50-Frame Human Oracle Audit
- **Corpus (`v1.0-trainval` Parts `06 + 10`):** `170` scenes (`85` night, `72` rain, `16` night-rain, `29` day-dry across Boston Seaport, Singapore Holland Village, and Singapore Queenstown), `41,184` camera keyframes, `34,320` radar sweeps (`2,772,135` radar points), `568,704` RT-DETRv2 detections (`386,207` canonical), `1,261,389` projected conflicts, `154,033` capped conflict ROI vectors (`768`-d LanceDB).
- **Scene-Disjoint Stratified Splits (`eval/trainval/splits.json`):** `68` `dev` / `102` `test` (`0` scene or frame overlap; `5` scenes shared with `v1.0-mini` pinned to `dev`).
- **Multi-Rater 50-Frame Human Oracle Audit (`eval/trainval/oracle_spotcheck_multirater_audit.json`):**
  - **R1 (unblinded 3D GT verification):** **`39/43 = 90.7%`** decided precision (Wilson 95% CI `[78.4%, 96.3%]`, passes `>= 85%` gate); `39/50 = 78.0%` strict all-frame rate. Per-label decided precision: Camera-Miss `13/13 (100.0%)`, Radar-Ghost `11/12 (91.7%)`, Radar-Miss `8/10 (80.0%)`, Consistent `3/4 (75.0%)`, Excluded (Unmapped) `4/4 (100.0%)`. All `7/7` uncertain frames occurred at night (`5/7` in night-rain).
  - **R2 (blinded 6-class annotation, GT/oracle stripped):** **`27/50 = 54.0%`** (CI `[40.4%, 67.0%]`, `κ = 0.4221`), `2/50 (4.0%)` physically inadmissible labels, `10/10 (100.0%)` on Radar-Miss.
  - **R3 (blinded 6-class annotation, GT/oracle stripped):** **`20/46 = 43.5%`** decided (CI `[30.2%, 57.8%]`, `40.0%` strict, `κ = 0.2707`), `14/50 (28.0%)` physically inadmissible labels (`10/10` Radar-Miss labeled Consistent, `3` Radar-Ghost labeled Radar-Miss, `1` BEV-margin edge case).
  - **Consensus & Reliability:** R2=R3 consensus (`n = 15` decided) reached **`11/15 = 73.3%`** (CI `[48.0%, 89.1%]`), and at least one blinded rater matched the oracle on `36/50 (72.0%)` frames. Pairwise R2–R3 6-class `κ = 0.1655` (`n = 50`); 3-way Oracle–R2–R3 Fleiss' `κ = 0.2537` / Krippendorff's `α = 0.2587` (6-class). **Caveat:** R1 carries 3D-GT confirmation-bias risk; the blinded pass highlights both rubric errors and genuine unmatched-radar ambiguity under night/rain rather than independently certifying R1.

### 2. Held-Out `test` Ablation (`102` Scenes, Frozen Configs)

**Tier 1 — Retrieval (`60` answerable `test` queries, capped `Recall@k`, `n_boot = 2,000`):**

| System | Overall `Recall@10` [95% CI] | Overall `MRR@20` | Overall `mAP@20` [95% CI] | Cross-Modal `Recall@10` | Mean Latency |
| --- | :---: | :---: | :---: | :---: | :---: |
| `B1` Visual-Only RAG | `0.4067 [0.305, 0.508]` | `0.5246` | `0.3296 [0.233, 0.438]` | `0.2950` | `13.58 s` |
| `B2` Telemetry-Only SQL | `0.3767 [0.273, 0.483]` | `0.4635` | `0.3194 [0.224, 0.424]` | `0.3950` | `1.43 s` |
| `B3` Hybrid Non-Agentic | `0.4233 [0.320, 0.525]` | `0.5597` | `0.3126 [0.227, 0.410]` | `0.3050` | `1.45 s` |
| **`S4` Full Agentic** | **`0.5167 [0.408, 0.617]`** | **`0.6191`** | **`0.4269 [0.329, 0.534]`** | **`0.4550`** | `12.77 s` |

- Prespecified primary `Recall@10` contrasts (**Holm–Bonferroni adjusted**): **`S4 − B1 = +0.1100` (`p_Holm = 0.0220`)**, **`S4 − B2 = +0.1400` (`p_Holm < 0.001`)**, **`S4 − B3 = +0.0933` (`p_Holm = 0.0290`)**.
- Exploratory unadjusted overall `mAP@20` gains: **`+0.0973` vs `B1`** (`p = 0.022`), **`+0.1075` vs `B2`** (`p = 0.005`), **`+0.1142` vs `B3`** (`p = 0.005`).

![Tier 1 Retrieval by Regime](experiments/m6_heldout_test/plots/tier1_retrieval_by_regime.png)

**Tier 2 — Paired Balanced H2 Diagnostic (`60` canonical across `47` scenes + `15` Ambiguous-Occlusion across `13` scenes):**

| System | Bal. Full F1 [Scene-Clust. 95% CI] | Sel. F1 | Cov. | Adm. | CM F1 | Ghost F1 | Ambig. Abs. | Faith. | Struct. Mism./Fab. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` Visual-Only | `0.1000 [0.059, 0.134]` | `0.1000` | `1.000` | `52.0%` | `0.400` | `0.000` | `73.3%` | `85.3%`* | `0/0` |
| `B3` Rule (No Gates) | `0.7709 [0.678, 0.867]` | `0.7709` | `1.000` | `100.0%` | `0.435` | `0.649` | `0.0%` | N/A | N/A |
| `B3+Gates` | `0.6066 [0.468, 0.721]` | `0.7804` | `0.617` | `100.0%` | `0.364` | `0.417` | `80.0%` | N/A | N/A |
| `S4 (Qwen2.5-VL-7B)` | `0.5406 [0.458, 0.612]` | `0.6667` | `0.617` | `100.0%` | `0.000` | `0.516` | `86.7%` | `96.0%` | `0/0` |
| **`S4 (Gemma 3 12B)`** | **`0.6255 [0.501, 0.734]`** | **`0.8611`** | `0.567` | **`100.0%`** | `0.400` | `0.560` | `80.0%` | **`98.7%`** | **`0/0`** |
| `S5 (Qwen2.5-VL-7B)` | `0.6066 [0.479, 0.729]` | `0.7804` | `0.617` | `100.0%` | `0.364` | `0.417` | `80.0%` | `98.7%` | `0/0` |
| `S5 (Gemma 3 12B)` | `0.5753 [0.451, 0.689]` | `0.7333` | `0.617` | `100.0%` | `0.444` | `0.211` | `80.0%` | `98.7%` | `0/0` |

*\*`B1` matched `0` telemetry values and passed only by abstaining on `64/75` conflicts, missing core citations on all `11` non-abstained frames. Every `S4`/`S5` variant achieved **`0` structured mismatches and `0` fabrications** (remaining failures were free-text prose unit slips such as `"50.0 m/s"` for `"50.0 m"`).*

**Query-Driven Abstention & Latency (`80` `test` queries: `60` answerable, `20` unanswerable):**

| System | Attr. F1 | Faith. | Abst. Acc. | Abst. Rec. | Abst. F1 | Reason Match | True-Conf. Rec. | Mean/Med. (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` Visual-Only | `0.0174` | `88.75%` | `0.3750` | `1.0000` | `0.4444` | `0.0000` | `0.4000` | `13.58 / 13.57` |
| `B2` Telemetry-SQL | `0.6978` | N/A | `0.7875` | `0.5500` | `0.5641` | `0.5000` | `0.9500` | `1.43 / 1.27` |
| `B3` Hybrid | `0.4477` | N/A | `0.7500` | `0.0000` | `0.0000` | `0.0000` | `1.0000` | `1.45 / 1.43` |
| `B3+Gates` | `0.4178` | N/A | `0.8375` | `0.6500` | `0.6667` | `0.5000` | `0.9500` | `1.59 / 1.60` |
| **`S4 (Qwen2.5-VL-7B)`** | `0.6032` | `95.56%` | `0.8250` | **`0.9000`** | **`0.7200`** | **`0.8500`** | **`0.9500`** | `12.77 / 15.73` |
| `S5 (Gemma 3 12B)`† | `0.5766` | **`99.44%`** | `0.8250` | `0.8500` | `0.7083` | `0.8000` | `0.9500` | reused `S4` |

*†`S5 (Gemma 3 12B)` reuses the frozen `S4` retrieval results.*

**Honest Hypothesis Verdicts:**
- **`H1` (Hybrid Retrieval): SUPPORTED** — `S4` leads overall `Recall@10` (`p_Holm <= 0.0290` vs. all three baselines) and `mAP@20` (`0.4269`).
- **`H2` (Grounded Verification & Attribution): PARTIALLY SUPPORTED** — Specialized schemas raise physical admissibility from `52.0%` (`B1`) to **`100.0%`** with **`0/0` structured mismatches/fabrications** across both `Qwen2.5-VL-7B` and `Gemma 3 12B`. Once identical abstention gates are enforced, unprimed `S4 (Gemma 3 12B)` attains higher point-estimate full (`0.6255` vs. `0.6066`) and selective Macro-F1 (`0.8611` at `56.7%` coverage vs. `0.7804` at `61.7%`) than `B3+Gates` with **overlapping 95% CIs**, while ungated `B3` keeps higher canonical Macro-F1 (`0.7709`) at `0.0%` ambiguous abstention. Rule-primed **`S5`** indicates **directional, capability-dependent prior anchoring** (non-significant at `n = 60`): `S5 (Qwen)` lifts full Macro-F1 (`+0.0660`, `p = 0.190`) by tracking `B3+Gates` verbatim (`Δ = 0.0000`), whereas `S5 (Gemma)` declines (`-0.0502`, `p = 0.390`) with Radar-Ghost F1 dropping `0.560 → 0.211`.
- **`H3` (Calibrated Abstention): SUPPORTED** — `S4` achieves the highest abstention F1 (`0.7200`), recall (`0.9000`, `18/20`), and reason match (`0.8500`, `17/20`) while keeping `95.0%` (`19/20`) true-conflict recall.

![Tier 2 Attribution, Faithfulness, and Abstention](experiments/m6_heldout_test/plots/tier2_attribution_faithfulness_abstention.png)

![Confusion Matrices: B1 vs S4](experiments/m6_heldout_test/plots/confusion_matrices_b1_vs_s4.png)

### 3. Second 2D Detector Audit (`Faster R-CNN R50-FPN v2`, BSD-3-Clause, 75 Balanced Frames)
Executed on the 75 balanced held-out `test` frames (`670.2 MiB` peak VRAM, `12.53 FPS`; `experiments/roi_upgrade/roi4_second_detector_audit.json`):
- **Threshold `0.45` (nominal):** **`10/15 (66.7%)`** shared Camera-Miss (Wilson 95% CI `[41.7%, 84.8%]`; `7/15` at `0.30`, `10/15` at `0.50`).
- **Radar-Ghost:** **`13/15 (86.7%)`** remained unmatched across all thresholds (`0.30`, `0.45`, `0.50`).
- **Cross-detector box agreement (`IoU >= 0.50`):** `14/15 (93.3%)` on both Radar-Miss and Consistent at threshold `0.45`.

### 4. C++17 `pybind11` Deterministic Geometry Kernel (`600` `v1.0-trainval` Held-Out Frames)
Compiled in WSL2 `Ubuntu-24.04` (`GCC 13.3.0`, C++17 strict IEEE-754 `-O3 -Wall -Wextra -Wpedantic`, zero `-ffast-math`; CPU: `AMD Ryzen 5 5600X`) and verified against `NumPyGeometryBackend` over preloaded in-memory arrays (`600` held-out `test` frames, `2,988` sweeps, `163,428` radar points, `21,432` GT 3D boxes):

- **Numerical Parity (`atol = 1e-6`):** `passed=true`, **`0` bool/int mismatches** (max in-frustum `u` error `1.14 × 10⁻¹⁰ px`).
- **Automatic Fallback:** On native Windows without a compiled `.pyd`, `get_geometry_backend()` automatically falls back to `NumPyGeometryBackend`.

| Stage (`600` held-out `v1.0-trainval` frames) | C++17 p50 | NumPy p50 | p50 Speedup | Batch Speedup | C++17 FPS |
| --- | :---: | :---: | :---: | :---: | :---: |
| Project radar to camera | `24.29 us` | `303.75 us` | **`12.50×`** | `12.54×` | `32,123` |
| Connected-component clustering | `2.21 us` | `86.21 us` | **`38.92×`** | `27.94×` | `174,449` |
| Match clusters to 2D boxes | `4.13 us` | `72.09 us` | **`17.46×`** | `15.50×` | `153,140` |
| **Combined runtime pipeline** | **`33.41 us`** | **`528.23 us`** | **`15.81×`** | **`16.50×`** | **`23,657`** |
| Project 3D GT boxes to 2D | `8.45 us` | `1695.90 us` | **`200.70×`** | `211.03×` | `105,075` |
| Compute 2D IoU matrix | `1.75 us` | `20.02 us` | **`11.44×`** | `8.28×` | `430,897` |

- **Synthetic dense scaling (no real elevation coordinates):** C++17 clustering preserved **`40.67×`** speedup at `N = 500` points/frame (`192.59 us` vs `7,832.65 us`) and **`26.51×`** at `N = 2,000` points/frame (`3,786.06 us` vs `100,370.41 us`). Raw results: [`experiments/geom_benchmark/results_trainval.json`](experiments/geom_benchmark/results_trainval.json).

---

## Quickstart & Reproducibility

### Prerequisites
- Python `3.11` with [`uv`](https://docs.astral.sh/uv/)
- Node.js `20+` & `npm` (only needed to build static `web/dist/` assets; not needed at runtime)
- Local [Ollama](https://ollama.com/) with `qwen2.5vl:7b` (and optionally `gemma3:12b`) pulled (`ollama pull qwen2.5vl:7b; ollama pull gemma3:12b`) for live `S4`/`S5` queries (not needed for inspecting precomputed Held-Out `test` showcase cases)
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
| `paper/` | Elsevier RAS (`main.tex` / `main.pdf`) & IEEE TechRxiv (`main_techrxiv.tex` / `main_techrxiv.pdf`) manuscripts, vector figures, booktabs tables, and verified `references.bib` |
| `scripts/` | Reproducible asset builders (`build_paper_assets.py`), reference verifier (`verify_references.py`), and multi-rater κ auditor (`compute_annotator_kappa.py`) |
| `configs/frozen_test.yaml`, `configs/frozen_test_v2.yaml` | Frozen evaluation configs (`SHA-256` logged prior to held-out `test`) |
| `research/eval_report.md` | Full scientific evaluation report with 12 real categorized failure cases |
| `experiments/` | Reproducible evaluation logs, multi-VLM / `B3+Gates` / Faster R-CNN v2 / `v1.0-trainval` C++17 benchmarks, JSON summaries, and plots |
| `SPEC.md` | Technical specification, invariants, schemas, and Architecture Decision Records (ADRs) |
| `tests/` | Unit, leakage-isolation, split-integrity, geometry parity, E2E agent, and FastAPI tests |
