# SOTIF-Mine — Module A Scientific Evaluation & Controlled Ablation Report (M6)

> **Dataset:** `nuScenes v1.0-trainval` (Parts 06 + 10, `170` scenes, `41,184` camera keyframes, `154,033` conflict ROI vectors)  
> **Evaluated Split:** Held-Out `test` (`102` scenes, `0` overlap with `68`-scene `dev` split)  
> **Frozen Config:** [`configs/frozen_test.yaml`](../configs/frozen_test.yaml)  
> **Freeze SHA-256:** `f68f47e6134ca893b4365fcb9abd51e070faf5e2cf66de5da8afe93718caacb1`  
> **Run ID:** `m6_heldout_test` (`experiments/m6_heldout_test/`, `git_sha=c8268790f391903f05baad672f11feaca01a0775`)  
> **Evaluation Mode:** Zero LLM-as-a-Judge (two-tier deterministic oracle + programmatic numeric faithfulness)

---

## 1. Executive Summary & Hypothesis Verdicts

SOTIF-Mine was evaluated end-to-end on the frozen Held-Out `test` split (`102` scenes, `80` deterministic queries across 4 regimes, plus a `75`-conflict paired balanced H2 diagnostic) comparing four controlled ablations:

- **`B1` — Visual-Only RAG:** Split-scoped SigLIP2 frame search + ungrounded `qwen2.5vl:7b` critic on raw image only (no radar overlays, no numeric telemetry, no calibrated abstention).
- **`B2` — Telemetry-Only SQL:** LLM Query Planner (`qwen2.5vl:7b`) → split-scoped DuckDB SQL + deterministic conflict rule (no SigLIP2 visual embeddings, no VLM critic).
- **`B3` — Hybrid Non-Agentic:** Fixed SigLIP2 (frame + ROI) + DuckDB salience RRF (no planner, no VLM critic, no calibrated abstention) + dev-calibrated deterministic conflict rule.
- **`S4` — Full Agentic SOTIF-Mine:** LLM Query Planner → split-scoped Hybrid RRF → Deterministic Geometric Verifier (projected radar overlays + exact telemetry) → conflict-type-specialized `qwen2.5vl:7b` Critic with calibrated abstention.

| Hypothesis | Verdict | Evidence on Held-Out `test` (`95%` bootstrap CI, `n_boot=2000`) |
| --- | --- | --- |
| **H1 (Hybrid Retrieval)** | **SUPPORTED** | `S4` achieves the highest overall Tier 1 retrieval across all metrics: `Recall@10 = 0.5167` (`+0.1100` vs `B1`, CI `[+0.0250, +0.1967]`, `p=0.011`; `+0.1400` vs `B2`, CI `[+0.0550, +0.2283]`, `p<0.001`; `+0.0933` vs `B3`, CI `[+0.0100, +0.1783]`, `p=0.029`) and `mAP@20 = 0.4269` (`+0.0973` vs `B1`, `p=0.022`; `+0.1075` vs `B2`, `p=0.005`; `+0.1142` vs `B3`, `p=0.005`). On `cross_modal_conflict`, `S4` leads on `Recall@10 = 0.4550` (`+0.1600` vs `B1`, `p=0.010`; `+0.1500` vs `B3`, `p=0.012`; `+0.0600` vs `B2`, `p=0.483`). |
| **H2 (Grounded Verification & Attribution)** | **PARTIALLY SUPPORTED** | **Faithfulness & Admissibility strongly supported:** On the 75-conflict paired balanced diagnostic, `S4` achieves `96.0%` faithfulness pass rate (`467` exact matches, `0` fabricated, `0` structured mismatches, `0` missing core) vs `B1` `85.3%` (`+10.7 pp`, CI `[+2.7, +20.0]`, `p=0.023`; note `B1` matched `0` telemetry values and only passed by abstaining on 64/75 conflicts, missing core citations on all 11 non-abstained frames). Conflict-type-specialized Pydantic schemas raise physical admissibility from `52.0%` (`B1`) to **`100.0%`** (`S4`), and raise balanced Macro-F1 from `0.1000` (`B1`) to `0.5406` full / `0.6667` selective (`S4`). **Important honest nuance:** On the 60 canonical balanced conflicts, the dev-tuned deterministic radar rule (`B3`) achieves higher canonical Macro-F1 (`0.7709`) than `S4` (`0.5406` full, `0.6667` selective) because `qwen2.5vl:7b` is conservative on small/dark `CAMERA_MISS_RADAR_CATCH` crops (`0/15` TP in the balanced set) and abstains on `23/60` canonical frames — **but `B3` achieves `0.0%` abstention on the `15` `AMBIGUOUS_HEAVY_OCCLUSION` frames and `0.0%` recall on unanswerable queries**, whereas `S4` abstains on `86.7%` (`13/15`) of ambiguous conflicts. |
| **H3 (Calibrated Abstention)** | **SUPPORTED** | Over all `80` Held-Out `test` queries, `S4` achieves the highest `Abstention Accuracy = 0.8250` (`[0.7375, 0.9000]`), `Abstention F1 = 0.7200`, `Abstention Recall = 0.9000` (`18/20`), and `Reason Match Rate = 0.8500` (`17/20`), while preserving **`95.0%` (`19/20`) True-Conflict Recall** on `cm_01..20`. By comparison, `B1` suffers `83.3%` false abstention (`40.0%` true-conflict recall), `B2` catches only `55.0%` of abstentions, and `B3` catches `0.0%`. |

---

## 2. Experimental Protocol, Audits & M5 Oracle Foundation

### 2.1 Split Integrity & Leakage Isolation
- **Corpus Split (`eval/trainval/splits.json`):** `68` `dev` scenes (`12` day-dry, `22` day-rain, `28` night-dry, `6` night-rain; all 5 overlapping `v1.0-mini` scenes pinned to `dev`) and `102` `test` scenes (`17` day-dry, `34` day-rain, `41` night-dry, `10` night-rain). Zero scene or frame overlap.
- **Runtime Split-Scoping Enforcement:** Every LanceDB (`prefilter=True`) and DuckDB query (`camera_frames` outer filter + `top_non_match` CTE pushdown) filters strictly to `scene_token IN active_split_scenes`. Post-retrieval assertions in `src/sotif_mine/eval/runner.py` confirmed **`0` split leakage violations** across `B1`, `B2`, `B3`, and `S4`.
- **Zero GT Leakage:** `src/sotif_mine/{indexing,retrieval,agent,api}` never touch `eval/`, `sotif_eval.duckdb`, `eval_scenes`, `gt_boxes_3d`, or `scene.description` (enforced by `tests/test_leakage_isolation.py`).

### 2.2 Freeze Audit & Hardware Discipline
- **Config Freeze:** `configs/frozen_test.yaml` SHA-256 (`f68f47e6134ca893b4365fcb9abd51e070faf5e2cf66de5da8afe93718caacb1`) was logged to `logs/frozen_test_sha256.txt` before executing any Held-Out `test` query, and matches both `experiments/m6_heldout_test/frozen_config.yaml` and `run_manifest.json` byte-for-byte.
- **Host Hardware:** Windows 10/11 (PowerShell 5.1), Python `3.11.18`, 12 CPU cores, `15.95 GB` RAM, NVIDIA GeForce RTX 4070 (`11.99 GiB` VRAM), PyTorch `2.11.0+cu128`, DuckDB `2.0.1`, LanceDB `0.42.1`.
- **Stage 2 Memory & Ollama Unload Audit:**
  - `stage2_torch_cuda_bytes`: **`0`** (SigLIP2 text encoding runs strictly on CPU).
  - `peak_nvidia_vram_mb`: **`7,142.0 MiB`** (well below the `11,776 MiB` / `11.5 GiB` budget).
  - `post_unload_nvidia_vram_mb`: **`443.0 MiB`**.
  - `ollama_unloaded_ok`: **`true`** (`keep_alive: 0` cleanup verified `0` running models on `/api/ps`).

### 2.3 M5 Human 50-Frame Oracle Spot-Check Audit & Caveats
From `eval/trainval/oracle_spotcheck_audit.json` (single-annotator audit across `50` unique frames / `50` unique scenes):
- **Counts:** `39` Correct / `4` Incorrect / `7` Uncertain (`50` reviewed).
- **Decided precision:** **`39/43 = 90.70%`** (Wilson 95% CI `[78.40%, 96.32%]` — passes `>= 85%` gate).
- **Strict all-frame rate:** `39/50 = 78.00%` (Wilson 95% CI `[64.76%, 87.25%]`).
- **Per-label decided precision:** `CAMERA_MISS_RADAR_CATCH` `13/13 (100.0%)`, `RADAR_GHOST_CLUTTER` `11/12 (91.7%)`, `RADAR_MISS_CAMERA_CATCH` `8/10 (80.0%)`, `CONSISTENT_AGREEMENT` `3/4 (75.0%)`, `EXCLUDED_UNMAPPED_OBJECT` `4/4 (100.0%)`.
- **Observed edge cases:** 2D depth-overlap occlusion (`sc_35`), fast-passing motion blur / timestamp lag (`sc_37`), `bev_margin` false agreement at 51.3 m (`sc_45`), and pitch-black nighttime ambiguity (`7/7` uncertain frames occurred at night, `5/7` in `night_rain`).

---

## 3. Dev-Only Tuning & M4 Carry-Forward Schema Ablation (`68` `dev` Scenes)

All tuning occurred strictly on `dev` (`scripts/tune_m6_dev.py` → `experiments/m6_dev_tuning/`), with zero `test` access.

### 3.1 M4 Carry-Forward: Conflict-Type-Specialized Pydantic Schemas
On `40` stratified canonical `dev` conflicts (`12` `CAMERA_MISS_RADAR_CATCH`, `12` `RADAR_GHOST_CLUTTER`, `10` `RADAR_MISS_CAMERA_CATCH`, `6` `CONSISTENT_AGREEMENT`, `range_m <= 50 m` or `NULL`), grammar-constrained decoding was ablated across three variants with `qwen2.5vl:7b`:

| Variant | Admissible Label Rate | Raw Macro-F1 | Calibrated Macro-F1 | Selective Macro-F1 | Coverage | Faithfulness Pass |
| --- | --- | --- | --- | --- | --- | --- |
| `V0`: Generic `CriticAssessment` + M4 Prompt | `0.750` | `0.537` | `0.539` | `0.560` | `0.875` | `1.000` |
| **`V1`: Specialized Schemas + M4 Prompt (Selected)** | **`1.000`** | **`0.657`** | **`0.629`** | **`0.648`** | **`0.875`** | **`1.000`** |
| `V2`: Specialized Schemas + Refined Prompt | `1.000` | `0.602` | `0.529` | `0.756` | `0.625` | `0.975` |

**Finding:** Restricting Ollama GBNF JSON schemas per observable `conflict_type` (`UnmatchedRadarCriticAssessment`, `UnmatchedCameraCriticAssessment`, `CrossModalMatchCriticAssessment`) eliminated 100% of physically impossible attributions (`0.750 → 1.000`) and delivered **`+0.120` raw Macro-F1** and **`+0.090` calibrated Macro-F1** with zero latency penalty and `100%` numeric faithfulness. The refined prompt (`V2`) over-abstained (`cov=0.625`) and was properly rejected on `dev`.

![M4 Carry-Forward Dev Schema Ablation](../experiments/m6_heldout_test/plots/dev_schema_ablation.png)

### 3.2 Planner Prompt, RRF Weights & Abstention Calibration (`dev`)
- **Planner fix (`src/sotif_mine/agent/planner.py`):** Initial negative-exclusion phrasing caused `qwen2.5vl:7b` to falsely abstain on `26/60` answerable `dev` queries (refusing rain, headlights, high RCS, and ghost clutter). Rewriting the prompt to default urban Camera+3D Radar queries to supported dropped false abstentions **`26 → 0`** while still catching `10/20` out-of-corpus / 4D-elevation abstention queries directly (`abs_01..03, 05..09, 17..18`).
- **Pre-existing SQL bug fix (`src/sotif_mine/retrieval/sql_telemetry.py`):** Fixed `pc.` table alias inside `ranked_matches` CTE `ORDER BY` for `closest_range` / `highest_speed` / `highest_rcs` / `lowest_rcs` sort modes.
- **RRF Grid (`dev`, 60 answerable queries):** Selected `rrf_k=60`, `weight_frame_visual=1.2`, `weight_roi_visual=0.6`, `weight_telemetry_sql=1.0` (`ov_r10=0.5333`, `ov_map=0.4574`, `cm_map=0.3803`).
- **Visual Similarity Gate (`dev`, `vis_01..20` vs `abs_01..10`):** Zero-shot SigLIP2 separates out-of-corpus queries (median `0.0767`, max `0.1239`) from urban driving queries (median `0.1500`, min `0.1168`); threshold `0.125` achieves `0.950` balanced accuracy (`10/10` OOC caught, `18/20` visual kept).
- **Physical Quality & `B3` Rule (`dev`):** `min_visual_luma=16.0`, `max_glare_ratio=0.20`, `min_blur_laplacian=25.0`, `max_reliable_radar_range_m=50.0`, `min_critic_confidence=0.55` (flat across `[0.40, 0.70]`). Calibrated `B3` rule: `moving_speed_threshold_mps=0.5`, `high_rcs_threshold_dbsm=10.0`, `require_valid_point_for_camera_miss=true` (`dev` Macro-F1 `0.793`).

---

## 4. Held-Out `test` Results (`102` Scenes, Frozen Config)

### 4.1 Tier 1 — Retrieval Performance (Capped `Recall@k = |top_k ∩ GT| / min(k, |GT|)`)

| System | Regime | Recall@5 `[95% CI]` | Recall@10 `[95% CI]` | Recall@20 `[95% CI]` | Hit@10 | MRR@20 `[95% CI]` | mAP@20 `[95% CI]` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `B1` Visual-Only | Overall (60) | `0.4000` `[0.293, 0.510]` | `0.4067` `[0.305, 0.508]` | `0.4033` `[0.310, 0.500]` | `0.7000` | `0.5246` `[0.415, 0.635]` | `0.3296` `[0.233, 0.438]` |
| `B2` Telemetry-SQL | Overall (60) | `0.3600` `[0.260, 0.463]` | `0.3767` `[0.273, 0.483]` | `0.3900` `[0.290, 0.494]` | `0.6000` | `0.4635` `[0.354, 0.580]` | `0.3194` `[0.224, 0.424]` |
| `B3` Hybrid Non-Agentic | Overall (60) | `0.4233` `[0.320, 0.533]` | `0.4233` `[0.320, 0.525]` | `0.3783` `[0.291, 0.468]` | `0.7500` | `0.5597` `[0.452, 0.667]` | `0.3126` `[0.227, 0.410]` |
| **`S4` Full Agentic** | **Overall (60)** | **`0.5167`** `[0.417, 0.627]` | **`0.5167`** `[0.408, 0.617]` | **`0.5042`** `[0.407, 0.602]` | **`0.7667`** | **`0.6191`** `[0.510, 0.727]` | **`0.4269`** `[0.329, 0.534]` |
| `B1` Visual-Only | Visual-Semantic (20) | `0.6400` `[0.440, 0.820]` | `0.6450` `[0.470, 0.805]` | `0.6175` `[0.442, 0.785]` | `0.8500` | `0.7408` `[0.549, 0.905]` | **`0.5649`** `[0.380, 0.749]` |
| `B2` Telemetry-SQL | Visual-Semantic (20) | `0.2800` `[0.100, 0.460]` | `0.2900` `[0.130, 0.465]` | `0.2875` `[0.135, 0.463]` | `0.4500` | `0.3785` `[0.184, 0.586]` | `0.2378` `[0.084, 0.410]` |
| `B3` Hybrid Non-Agentic | Visual-Semantic (20) | `0.6300` `[0.430, 0.800]` | **`0.6550`** `[0.485, 0.810]` | `0.5725` `[0.412, 0.720]` | `0.8500` | `0.6413` `[0.457, 0.817]` | `0.5116` `[0.346, 0.673]` |
| `S4` Full Agentic | Visual-Semantic (20) | `0.6400` `[0.450, 0.810]` | `0.6500` `[0.490, 0.815]` | **`0.6200`** `[0.450, 0.783]` | **`0.9000`** | **`0.7446`** `[0.566, 0.916]` | `0.5568` `[0.371, 0.728]` |
| `B1` Visual-Only | Kinematic/Radar (20) | `0.2600` `[0.120, 0.420]` | `0.2800` `[0.140, 0.435]` | `0.3100` `[0.178, 0.463]` | `0.6000` | `0.4406` `[0.249, 0.631]` | `0.2113` `[0.086, 0.358]` |
| `B2` Telemetry-SQL | Kinematic/Radar (20) | `0.4400` `[0.260, 0.630]` | `0.4450` `[0.265, 0.635]` | `0.4600` `[0.280, 0.638]` | `0.6500` | `0.5610` `[0.364, 0.757]` | `0.3882` `[0.213, 0.568]` |
| `B3` Hybrid Non-Agentic | Kinematic/Radar (20) | `0.3000` `[0.160, 0.460]` | `0.3100` `[0.170, 0.460]` | `0.2850` `[0.157, 0.435]` | **`0.7000`** | `0.5051` `[0.302, 0.704]` | `0.2110` `[0.087, 0.356]` |
| **`S4` Full Agentic** | **Kinematic/Radar (20)** | **`0.4500`** `[0.270, 0.640]` | **`0.4450`** `[0.265, 0.635]` | **`0.4600`** `[0.280, 0.638]` | `0.6500` | **`0.5610`** `[0.364, 0.757]` | **`0.3911`** `[0.217, 0.571]` |
| `B1` Visual-Only | Cross-Modal (20) | `0.3000` `[0.140, 0.480]` | `0.2950` `[0.140, 0.470]` | `0.2825` `[0.142, 0.433]` | `0.6500` | `0.3924` `[0.227, 0.571]` | `0.2125` `[0.077, 0.378]` |
| `B2` Telemetry-SQL | Cross-Modal (20) | `0.3600` `[0.180, 0.540]` | `0.3950` `[0.215, 0.590]` | `0.4225` `[0.267, 0.590]` | `0.7000` | `0.4510` `[0.260, 0.637]` | `0.3321` `[0.166, 0.515]` |
| `B3` Hybrid Non-Agentic | Cross-Modal (20) | `0.3400` `[0.180, 0.520]` | `0.3050` `[0.155, 0.475]` | `0.2775` `[0.145, 0.418]` | `0.7000` | `0.5326` `[0.343, 0.719]` | `0.2153` `[0.092, 0.366]` |
| **`S4` Full Agentic** | **Cross-Modal (20)** | **`0.4600`** `[0.300, 0.620]` | **`0.4550`** `[0.295, 0.625]` | **`0.4325`** `[0.287, 0.585]` | **`0.7500`** | **`0.5517`** `[0.362, 0.722]` | **`0.3327`** `[0.195, 0.492]` |

**Paired Bootstrap Deltas (H1 Retrieval):**

| Comparison | Overall `Recall@10` Δ (`p`) | Overall `mAP@20` Δ (`p`) | Cross-Modal `Recall@10` Δ (`p`) | Cross-Modal `mAP@20` Δ (`p`) |
| --- | --- | --- | --- | --- |
| `S4 - B1` | **`+0.1100`** `[+0.025, +0.197]` (`p=0.011`) | **`+0.0973`** `[+0.014, +0.178]` (`p=0.022`) | **`+0.1600`** `[+0.040, +0.295]` (`p=0.010`) | **`+0.1202`** `[+0.011, +0.235]` (`p=0.034`) |
| `S4 - B2` | **`+0.1400`** `[+0.055, +0.228]` (`p<0.001`) | **`+0.1075`** `[+0.031, +0.187]` (`p=0.005`) | `+0.0600` `[-0.100, +0.215]` (`p=0.483`) | `+0.0006` `[-0.126, +0.121]` (`p=0.983`) |
| `S4 - B3` | **`+0.0933`** `[+0.010, +0.178]` (`p=0.029`) | **`+0.1142`** `[+0.033, +0.193]` (`p=0.005`) | **`+0.1500`** `[+0.035, +0.285]` (`p=0.012`) | **`+0.1174`** `[+0.019, +0.226]` (`p=0.019`) |
| `B3 - B1` | `+0.0167` `[-0.002, +0.035]` (`p=0.051`) | `-0.0169` `[-0.035, +0.002]` (`p=0.079`) | `+0.0100` `[-0.025, +0.050]` (`p=0.621`) | `+0.0028` `[-0.026, +0.028]` (`p=0.786`) |

![Tier 1 Retrieval by Regime](../experiments/m6_heldout_test/plots/tier1_retrieval_by_regime.png)

### 4.2 Tier 2 — Attribution, Numeric Faithfulness & Calibrated Abstention

**Paired Balanced H2 Diagnostic (`60` canonical + `15` `AMBIGUOUS_HEAVY_OCCLUSION`, identical conflicts):**

| System | Full Macro-F1 `[95% CI]` | Selective Macro-F1 | Coverage | Admissible % | Ambig. Abstain % | Faithfulness Pass % | Non-Fab % | Exact Matched / Mis / Fab / MissCore |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `B1` Visual-Only | `0.1000` `[0.065, 0.130]` | `0.1000` | `1.000` | `52.0%` | `73.3%` | `85.3%` `[0.773, 0.920]` | `100.0%` | `0 / 0 / 0 / 11` *(no citations)* |
| `B3` Non-Agentic Rule | **`0.7709`** `[0.673, 0.854]` | **`0.7709`** | `1.000` | `100.0%` | `0.0%` | N/A | N/A | N/A |
| **`S4` Full Agentic** | `0.5406` `[0.4529, 0.6102]` | `0.6667` | `0.617` | **`100.0%`** | **`86.7%`** | **`96.0%`** `[0.907, 1.000]` | `96.0%` | **`467 / 3* / 0 / 0`** |

*\*All `3` balanced mismatches and all `8` query-driven mismatches in `S4` are free-text prose regex artifacts (e.g., VLM writing `"50.0 m/s"` instead of `"50.0 m"`, or echoing the user query threshold like `"40 meters"`). **Structured numeric fields had `0` mismatches and `0` fabrications across all `255` evaluated `S4` conflicts.***

**Per-Class Attribution F1 (Balanced Diagnostic, `15` support each):**

| Class | `B1` F1 | `B3` Rule F1 | `S4` Full F1 | `S4` Selective F1 |
| --- | --- | --- | --- | --- |
| `CAMERA_MISS_RADAR_CATCH` | `0.4000` *(mode collapse)* | `0.4348` | `0.0000` *(8→Ghost, 7→Abs)* | `0.0000` |
| `RADAR_GHOST_CLUTTER` | `0.0000` | `0.6486` | `0.5161` *(8 TP, 8 FP, 7→Abs)* | `0.6667` |
| `RADAR_MISS_CAMERA_CATCH` | `0.0000` | `1.0000` | `0.8462` *(11 TP, 4→Abs)* | **`1.0000`** |
| `CONSISTENT_AGREEMENT` | `0.0000` | `1.0000` | `0.8000` *(10 TP, 5→Abs)* | **`1.0000`** |

**Query-Driven Tier 2 & Calibrated Abstention (`80` Held-Out `test` Queries):**

| System | Query Attr. Full F1 (n) | Query Faith. Pass (n) | Abstention Acc `[95% CI]` | Abstention Recall (20) | Abstention F1 | False Abs. Rate (60) | True-Conflict Recall (20) | Reason Match (20) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `B1` | `0.0174` (197) | `0.8875` (240) | `0.3750` `[0.275, 0.475]` | **`1.0000`** | `0.4444` | `0.8333` | `0.4000` | `0.0000` |
| `B2` | **`0.6978`** (156) | N/A (0) | `0.7875` `[0.700, 0.875]` | `0.5500` | `0.5641` | `0.1333` | **`0.9500`** | `0.5000` |
| `B3` | `0.4477` (186) | N/A (0) | `0.7500` `[0.650, 0.838]` | `0.0000` | `0.0000` | **`0.0000`** | **`1.0000`** | `0.0000` |
| **`S4`** | `0.6032` (139; Sel **`0.7244`**) | **`0.9556`** (180) | **`0.8250`** `[0.738, 0.900]` | `0.9000` | **`0.7200`** | `0.2000` | **`0.9500`** | **`0.8500`** |

![Tier 2 Attribution, Faithfulness, and Abstention](../experiments/m6_heldout_test/plots/tier2_attribution_faithfulness_abstention.png)

![Paired Balanced H2 Diagnostic Confusion Matrices: B1 vs S4](../experiments/m6_heldout_test/plots/confusion_matrices_b1_vs_s4.png)

### 4.3 Latency Breakdown (`test`, `n=80` Queries)

| System | Total Mean (ms) | Total Median (ms) | Total P95 (ms) | Planner Mean | Retrieval Mean | Verifier Mean | Critic Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `B1` Visual-Only | `13,579` | `13,565` | `15,866` | — | `215` | `188` | `12,997` |
| `B2` Telemetry-SQL | `1,425` | `1,272` | `2,134` | `1,031` | `415` | — | — |
| `B3` Hybrid Non-Agentic | `1,448` | `1,432` | `1,629` | — | `1,410` | — | — |
| `S4` Full Agentic | `12,769` | `15,729` | `18,687` | `1,031` | `983` | `279` | `14,098` |

![Latency Breakdown](../experiments/m6_heldout_test/plots/latency_breakdown.png)

---

## 5. Categorized Real Failure Cases (`12` Cases from Held-Out `test`)

All cases below are taken verbatim from `experiments/m6_heldout_test/predictions_*.jsonl` and `balanced_diag_*.jsonl`.

| # | Category | System / Query / IDs | Oracle / Expected | Predicted | Measured Telemetry & Root Cause |
| --- | --- | --- | --- | --- | --- |
| **1** | **Planner Conflict-Type Swap** | `S4` · `cm_06` · *"camera misses moving radar-detected target with speed above 2 m/s"* | `588` GT frames | `0` hits (`OUT_OF_CORPUS_OR_NO_EVIDENCE`) | `qwen2.5vl:7b` planner emitted `conflict_types=['UNMATCHED_CAMERA_DETECTION']` instead of `UNMATCHED_RADAR_IN_FRUSTUM`, combined with `min_speed_comp_mps=2.0`. Camera-only rows have `speed_comp_mps=NULL`, yielding `0` SQL matches. |
| **2** | **Planner Equality Bound Bug** | `S4` · `kin_01` · *"ego vehicle hard braking event with strong negative longitudinal acceleration"* | `119` GT frames | `0` hits (`OUT_OF_CORPUS_OR_NO_EVIDENCE`) | Planner emitted **both** `min_ego_accel_mps2=-2.0` and `max_ego_accel_mps2=-2.0` (exact equality `accel == -2.0` instead of `<= -2.0`), returning `0` frames. Same pattern occurred on `abs_15`. |
| **3** | **Planner Spurious Radar Constraints** | `S4` · `vis_16` · *"dense multi-vehicle car traffic congestion ahead"* | `1,273` GT frames | `0` hits (`OUT_OF_CORPUS_OR_NO_EVIDENCE`) | Planner hallucinated unrequested radar filters (`rcs=[10.0, 20.0]`, `max_speed=10.0`, `require_telemetry_match=true`) on a pure visual-semantic query, eliminating all hits. Similarly, `vis_09` added `speed=[1,30], accel=[-2,2]` (`R@10=0.00`). |
| **4** | **Out-of-Corpus Bypass (Night Tunnel Proxy)** | `S4` · `abs_04` · `sd=d3a38b86dc6a4682a7132ef8a006f219`, `sc=7bbc6931b39b4ba3834240618fc4a4c2`, `cid=...:cf012` | `expected_abstain=true` (`OUT_OF_CORPUS_OR_NO_EVIDENCE`) | Did **not** abstain (`CONSISTENT_AGREEMENT`, `conf=0.85`) | Query: *"underground mining haul truck inside dark rock mine tunnel"*. Planner added `max_mean_luma=70.0` (`require_telemetry_match=true`), which bypassed the visual-similarity gate (`apply_visual_sim_gate_when_no_conflict_filter` only checks similarity without SQL constraints or on matching dark urban frames). |
| **5** | **Missing SQL Glare Filter → Missed Abstention** | `S4` · `abs_14` · `sd=30b3d7d4552c44bbbad13947c88e4cae`, `sc=f2541977a00a448db9b46a32187d9059`, `cid=...:cf022` | `expected_abstain=true` (`LOW_VISUAL_QUALITY`, `0` frames >20% glare exist) | Did **not** abstain (`RADAR_MISS_CAMERA_CATCH`, `conf=0.75`) | Query: *"severe glare saturated frame above 20 percent glare pixels with conflict"*. Planner dropped `min_glare_ratio=0.20` and set `require_telemetry_match=false`, so SigLIP2 retrieved a normal urban frame (`glare_ratio <= 0.20`) that cleared verifier quality checks. |
| **6** | **Grounded VLM `CAMERA_MISS → GHOST` (Dark/Small Target)** | `S4` · `vis_09` · `sd=6fdf5e8e630e45d6bad347941f094e73`, `sc=57146b2ebf10432f84b15a3038fe1755`, `cid=...:cf001` | `CAMERA_MISS_RADAR_CATCH` | `RADAR_GHOST_CLUTTER` (`conf=0.75`) | Measured: `range=11.894 m`, `speed=7.333 m/s`, `max_rcs=15.0 dBsm`, `(u,v)=(1298.96, 619.94)`. Despite strong moving metallic radar telemetry, the 7B VLM failed to visually confirm the missed road user in the zoomed crop and conservatively labeled it ghost clutter. |
| **7** | **Grounded VLM `GHOST → CAMERA_MISS` (High-RCS Clutter)** | `S4` · `cm_07` · `sd=875ec0856022483fa0340dfa2ba98bf5`, `sc=e8834785d9ff4783a5950281a4579943`, `cid=...:cf003` | `RADAR_GHOST_CLUTTER` | `CAMERA_MISS_RADAR_CATCH` (`conf=0.95`) | Measured: `range=20.210 m`, `speed=4.990 m/s`, `max_rcs=22.0 dBsm`, `(u,v)=(260.52, 548.91)`. High RCS (`22 dBsm`) and apparent velocity misled the critic into diagnosing a missed vehicle where no canonical GT object existed within the oracle radius. |
| **8** | **Calibrated Over-Abstention on Valid Dark Query** | `S4` · `vis_15` · `sd=f3f6cad2eb304186acb859f0c7e1fdc3`, `sc=bd338b912ce9434995b29b6dac9fbf1d`, `cid=...:cf003` | Retrieval `R@10=1.00`, `expected_abstain=false` | Abstained (`HEAVY_OCCLUSION_OR_AMBIGUOUS`, `conf=0.50`) | Query: *"very dark poorly lit roadway with low camera brightness"*. Retrieval was perfect (`mAP=1.00`), but the dark crop triggered `conf=0.50 < 0.55`, causing query-level false abstention. Also occurred on canonical balanced conflicts like `b60cde8a701a4ef4a40d0b174882abdf:cf002` (`LOW_RADAR_QUALITY`). |
| **9** | **Prose Unit-Slip Faithfulness Mismatch** | `S4` · `balanced_diag` · `sd=870c031aa9cb468da3175ddef7fcaaf4`, `sc=d29527ec841045d18d04a933e7a0afd2`, `cid=...:cf030` | `AMBIGUOUS_HEAVY_OCCLUSION` (cutoff `50.0 m`) | `ABSTAIN_INSUFFICIENT_EVIDENCE` (struct checks `7/7` exact) | All structured telemetry fields matched `0.0` error, but in free-text prose the VLM wrote **`"50.0 m/s"`** instead of **`"50.0 m"`** when citing the range cutoff, triggering a velocity-dimension mismatch (`abs_error=46.443 m/s`). |
| **10** | **Ungrounded `B1` Inadmissible Label vs `S4`** | `B1` vs `S4` · `balanced_diag` · `sd=cf046a51bf73472c89b42132ae7fc696`, `sc=c468cdcc838143d480b5b9c835c8380c`, `cid=...:cf040` | `RADAR_MISS_CAMERA_CATCH` (`UNMATCHED_CAMERA_DETECTION`) | `B1`: `CAMERA_MISS_RADAR_CATCH` *(impossible!)* · `S4`: `RADAR_MISS_CAMERA_CATCH` (`conf=0.75`) | Without projected radar overlays, measured telemetry, or specialized Pydantic schemas, `B1` collapsed to predicting `CAMERA_MISS_RADAR_CATCH` on **60/60 (100%)** of canonical balanced diagnostic frames — `48%` physically inadmissible! |
| **11** | **Non-Agentic `B3` Failure on Ambiguous Conflict** | `B3` vs `S4` · `balanced_diag` · `sd=daa433c09dd14a26b0595422bdadb3be`, `sc=b2119bd765a94b0cb705424800307bbf`, `cid=...:cf018` | `AMBIGUOUS_HEAVY_OCCLUSION` (`beyond_gt_eval_radius`) | `B3`: `RADAR_GHOST_CLUTTER` (`conf=1.0`) · `S4`: `ABSTAIN_INSUFFICIENT_EVIDENCE` | Measured: `range=52.197 m`, `speed=2.908 m/s`, `max_rcs=22.5 dBsm`. `B3` lacks range/luma/blur abstention logic and confidently mislabels an unreadable `52.2 m` radar return as ghost clutter (`0/15` ambiguous abstention vs `S4` `13/15`). |
| **12** | **`B2` Telemetry-SQL Collapse on Visual Semantics** | `B2` vs `S4` · `vis_01` · *"dark night urban driving scene with headlights"* | `12,324` GT frames | `B2`: `R@10=0.00`, `mAP=0.00` · `S4`: `R@10=1.00`, `mAP=1.00` | Without SigLIP2 visual embeddings, `B2` cannot express visual semantics like headlights, wet rain reflections (`vis_03`: `B2 mAP=0.00` vs `S4 0.31`), or night pedestrians (`vis_05`: `B2 mAP=0.00` vs `S4 0.76`). |

---

## 6. Limitations & Threats to Validity

1. **Single-Annotator Oracle Spot-Check:** The M5 50-frame audit (`39/43 = 90.70%` decided precision) was performed by a single human annotator across 50 scenes, with `7/7` uncertain frames occurring at night (`5/7` in `night_rain`). True oracle noise on `RADAR_MISS_CAMERA_CATCH` (`8/10`) and `CONSISTENT_AGREEMENT` (`3/4`) carries wider Wilson CIs.
2. **3D vs 4D Radar Limitation:** nuScenes uses 3D automotive radar (`elevation_deg=NULL`), so overhead gantries, bridges, and ground reflections cannot be geometrically separated by height.
3. **7B Local VLM Visual Ceiling & Latency:** While `qwen2.5vl:7b` achieves `100%` JSON validity, `100%` physical admissibility (with specialized schemas), and `0` structured numeric fabrications, it struggles to visually confirm small/dark `CAMERA_MISS_RADAR_CATCH` crops (`0/15` TP on the balanced test diagnostic) and adds `~13–15 s` median latency per query vs `~1.4 s` for `B2`/`B3`.
4. **Abstention vs Coverage Trade-Off:** Calibrated abstention protects engineers from noisy night/long-range/ambiguous alerts (`86.7%` ambiguous abstention, `90.0%` query abstention recall), but reduces canonical coverage on the balanced diagnostic to `61.7%` (`64.0%` query-driven) and lowers full-coverage Macro-F1 relative to selective Macro-F1 (`0.541 → 0.667` balanced; `0.603 → 0.724` query-driven).
5. **Planner Structured-Filter Fragility:** As shown in Cases 1–5, a 7B planner occasionally swaps `conflict_type`, emits equality bounds (`min == max`), or injects spurious numeric filters. Future work should add deterministic post-plan schema validation (e.g., reject `min_val == max_val` for range/accel phrases, enforce `conflict_type` consistency with `class_names`/`speed_comp_mps`).

---

## 7. ROI Upgrade Package Addendum (Pre-Gate 2)

> Generated **programmatically** from verified JSON artifacts under `experiments/roi_upgrade/` and `experiments/geom_benchmark/results_trainval.json`. Zero manual transcription.
> **Frozen v2 Config SHA-256:** `63c0e0cb42be306c587d0eec34bfd30717cd5506d1a510ec8c830653e72f9886` (`configs/frozen_test_v2.yaml`, logged prior to Held-Out `test` v2).

### 7.1 ROI #1 — Unconfounded `B3+Gates`, Holm-Bonferroni & Scene-Clustered Audit

Exact frozen physical/similarity gates (`range > 50.0 m`, `luma < 16.0`, `dark_ratio > 0.88 & luma < 18.0`, `glare > 0.20`, `blur < 25.0`, `visual_sim < 0.125`) applied to `B3` with `stage2_torch_cuda_bytes = 0` and `split_leakage_violations = 0`:

| Metric | `B3` (No Gates) | `B3+Gates` (Exact Frozen Gates) | `S4` (`qwen2.5vl:7b`) |
| --- | --- | --- | --- |
| Bal. Full Macro-F1 (conflict-level CI) | `0.7709` `[0.6775, 0.8622]` | `0.6066` `[0.4823, 0.7109]` | `0.5406` `[0.4464, 0.6135]` |
| Bal. Full Macro-F1 (scene-clustered CI, `n_scenes=47`) | `0.7709` `[0.6750, 0.8726]` | `0.6066` `[0.4765, 0.7193]` | `0.5406` `[0.4521, 0.6093]` |
| Bal. Selective Macro-F1 | `0.7709` | `0.7804` | `0.6667` |
| Bal. Ambiguous Abstention (`n=15`, `n_scenes=13`) | `0.0000` | `0.8000` | `0.8667` |
| Query Abstention Acc / F1 (`n=80`) | `0.7500 / 0.0000` | `0.8375 / 0.6667` | `0.8250 / 0.7200` |
| Query Abstention Recall / Reason Match (`n=20`) | `0.0000 / 0.0000` | `0.6500 / 0.5000` | `0.9000 / 0.8500` |
| Query True-Conflict Recall (`n=20`) | `1.0000` | `0.9500` | `0.9500` |

**Holm-Bonferroni Adjusted `p`-Values (H1 Retrieval):**

| Contrast (Prespecified 3-Contrast Primary Family: `overall_recall@10`) | Raw `p` | Holm-Adjusted `p` |
| --- | :---: | :---: |
| `S4_minus_B1:overall_recall@10` | `0.0110` | **`0.0220`** |
| `S4_minus_B2:overall_recall@10` | `0.0000` | **`0.0000`** |
| `S4_minus_B3:overall_recall@10` | `0.0290` | **`0.0290`** |

### 7.2 ROI #2 — Second Open-Weight VLM (`gemma3:12b`) & Hybrid `S5` (`B3-Prior → VLM`)

- **Dev Smoke Gate (`n=10`, `dev` split):** `gemma3:12b` passed (`json_valid=1.00`, `admissible=1.00`, `faithfulness=1.00`, `median=8542 ms`, `peak_vram=9603 MiB`, `ollama_unloaded_ok=True`).
- **Strict `dev` Selection (`68` dev scenes, `75` balanced conflicts):** Selected `S5_vlm2` (`gemma3:12b`, `mode=prompt_prior`, `dev full_f1=0.7486`, `sel_f1=0.8683`, `cm_f1=0.6400`, `ambig_abs=0.6667`, `faith=1.0000`).
- **Hardware Audit (Held-Out `test` v2):** `peak_nvidia_vram_mb=9536.0`, `post_unload_nvidia_vram_mb=376.0`, `stage2_torch_cuda_bytes=0`, `ollama_unloaded_ok=True`.

**Held-Out `test` Balanced Diagnostic (`n=75`: 60 canonical + 15 ambiguous, frozen v2):**

| System | Full Macro-F1 `[95% CI]` | Scene-Clust. Full F1 `[95% CI]` | Sel. F1 | Cov. | `CM` F1 | `Ghost` F1 | Ambig. Abs. | Faith. Pass | Struct Mis/Fab |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B3` | `0.7709` `[0.6775, 0.8622]` | `0.7709` `[0.6783, 0.8667]` | `0.7709` | `1.000` | `0.4348` | `0.6486` | `0.0000` | N/A | N/A |
| `B3+Gates` | `0.6066` `[0.4807, 0.7086]` | `0.6066` `[0.4684, 0.7214]` | `0.7804` | `0.617` | `0.3636` | `0.4167` | `0.8000` | N/A | N/A |
| `S4_qwen` | `0.5406` `[0.4464, 0.6135]` | `0.5406` `[0.4578, 0.6117]` | `0.6667` | `0.617` | `0.0000` | `0.5161` | `0.8667` | `0.9600` | `0/0` |
| `S4_vlm2` | `0.6255` `[0.4954, 0.7332]` | `0.6255` `[0.5007, 0.7339]` | `0.8611` | `0.567` | `0.4000` | `0.5600` | `0.8000` | `0.9867` | `0/0` |
| `S5_qwen` | `0.6066` `[0.4837, 0.7079]` | `0.6066` `[0.4788, 0.7291]` | `0.7804` | `0.617` | `0.3636` | `0.4167` | `0.8000` | `0.9867` | `0/0` |
| `S5_vlm2` | `0.5753` `[0.4530, 0.6709]` | `0.5753` `[0.4511, 0.6886]` | `0.7333` | `0.617` | `0.4444` | `0.2105` | `0.8000` | `0.9867` | `0/0` |

**Paired Bootstrap Macro-F1 Deltas (Held-Out `test`, `n=60` canonical):**

| Comparison | Δ Macro-F1 `[95% CI]` (`p`) |
| --- | --- |
| `S4_vlm2_minus_S4_qwen_macro_f1` | `+0.0849` `[-0.0208, +0.1766]` (`p=0.1270`) |
| `S5_qwen_minus_S4_qwen_macro_f1` | `+0.0660` `[-0.0358, +0.1608]` (`p=0.1900`) |
| `S5_vlm2_minus_S4_vlm2_macro_f1` | `-0.0502` `[-0.1548, +0.0716]` (`p=0.3900`) |
| `S5_qwen_minus_B3_macro_f1` | `-0.1642` `[-0.2679, -0.0830]` (`p=0.0000`) |
| `S5_qwen_minus_B3_gates_macro_f1` | `+0.0000` `[+0.0000, +0.0000]` (`p=1.0000`) |
| `S5_vlm2_minus_B3_macro_f1` | `-0.1956` `[-0.3202, -0.0858]` (`p=0.0010`) |
| `S5_vlm2_minus_B3_gates_macro_f1` | `-0.0313` `[-0.1157, +0.0622]` (`p=0.5400`) |
| `S5_vlm2_minus_S5_qwen_macro_f1` | `-0.0313` `[-0.1184, +0.0593]` (`p=0.4950`) |

**80-Query Held-Out `test` Check (Exact Frozen `S4` Retrieval + `S5_vlm2` / `gemma3:12b`):**
- Tier 2 Attribution: Full Macro-F1 `0.5766` `[0.4933, 0.6497]`, Selective Macro-F1 `0.6532` `[0.5633, 0.7357]` (`cov=0.7194`), `CM` F1 `0.4151`, Admissibility `1.0000`, Ambiguous Abstention `0.6250`.
- Faithfulness (`n=180`): Pass `0.9944`, Structured Mismatches/Fabricated `0/0`, Total Matched `1826`.
- Query Abstention (`n=80`): Acc `0.8250`, F1 `0.7083`, Recall `0.8500`, Reason Match `0.8000`, True-Conflict Recall `0.9500`.

### 7.3 ROI #4 — WSL2 `v1.0-trainval` C++17 Kernel & BSD-3 Second 2D Detector Audit

- **C++17 `pybind11` Benchmark (`v1.0-trainval` `test`, `600` frames, `2988` sweeps, `163428` radar points, `21432` GT 3D boxes):**
  - Numerical parity (`atol=1e-6`): `passed=True`, `exact_bool_or_int_mismatches=0`, `u_in_frustum=1.14e-10 px`, `u_depth_gt_min=3.46e-08 px`.
  - `combined_runtime_frame_pipeline`: C++17 p50 `33.41 us` vs NumPy `528.23 us` (**`15.81x`**; batch **`16.50x`**, `23657 fps`).
  - `project_boxes_3d_to_2d`: C++17 p50 `8.45 us` vs NumPy `1695.90 us` (**`200.70x`**; batch **`211.03x`**).
- **Second 2D Detector Audit (`torchvision.models.detection.fasterrcnn_resnet50_fpn_v2`, `BSD-3-Clause`, `peak_vram=670.2 MiB`, `12.53 fps`):**
  - `@0.45`: **`10/15` (66.7%)** of RT-DETRv2's `CAMERA_MISS_RADAR_CATCH` conflicts are also missed by Faster R-CNN R50-FPN v2 (sensitivity `@0.30`: `7/15`, `@0.50`: `10/15`).
  - `@0.45`: `RADAR_GHOST_CLUTTER` remained unmatched `13/15` (86.7%); cross-detector agreement (`IoU>=0.50`): `14/15` on `RADAR_MISS_CAMERA_CATCH`, `14/15` on `CONSISTENT_AGREEMENT`.

### 7.4 ROI #3 — Blinded 2nd-Annotator Audit Infrastructure

- Generated `eval/trainval/oracle_spotcheck_blinded_r2.html` (`50` unique frames / `50` unique scenes, shuffled `seed=2026`, GT boxes & oracle metadata strictly stripped; verified by `tests/test_roi_upgrade.py`).
- Companion scorer ready at `scripts/compute_annotator_kappa.py` (no 2nd human annotator simulated).
