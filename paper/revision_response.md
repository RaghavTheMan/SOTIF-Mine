# Point-by-Point Revision Response — Gate 4 (SOTIF-Mine)

**Target Venues:** Elsevier *Robotics and Autonomous Systems* (`paper/main.tex`) & IEEE TechRxiv (`paper/main_techrxiv.tex`)  
**Basis:** Internal adversarial mock peer review (`paper/mock_peer_review.md`) and post-review forensic consistency audit  
**Policy Compliance:** All revisions rely strictly on existing verified repository code and JSON artifacts. Zero new experiments were fabricated and zero benchmark metrics were altered.

---

## Revision Summary & Master Status Tracker

| Concern ID | Severity / Blocking | Action | Modified File(s) | Status |
| --- | --- | --- | --- | --- |
| `R1-M1` | Major (Blocking) | Added full SE(3) timestamp-compensation chain, $R_{\mathrm{vel}}$, separate `area >= 400 px^2` rule, single-linkage connected-component clustering (`min_samples = 1`, $O(N^2)$), and exact oracle visibility/BEV/IoU thresholds | `sections/03_methodology.tex`, `sections/05_results.tex`, `tables/tab5_cpp_geometry_benchmark.tex`, `scripts/build_paper_assets.py` | Resolved |
| `R1-M2` | Major (Blocking) | Separated untrained-rater rubric/UI collapse (R3's 10/10 `RADAR_MISS -> CONSISTENT`, 0/50 `EXCLUDED`, and `sc_45` BEV-margin edge case vs.\ R2's 10/10 `RADAR_MISS`) from `UNMATCHED_RADAR_IN_FRUSTUM` perceptual ambiguity; stated epistemic bound on R1 confirmation bias | `sections/04_experimental_protocol.tex`, `sections/05_results.tex`, `sections/06_discussion.tex`, `sections/07_conclusion.tex`, `main.tex`, `main_techrxiv.tex` | Resolved |
| `R1-M3` | Major (Non-blocking) | Disentangled 4D schema readiness and synthetic dense point-count tests ($O(N^2)$ scaling) from real elevation-resolved 4D radar; documented cross-OS WSL2 in-memory microbenchmark vs.\ VLM-bound Stage 2 latency | `sections/04_experimental_protocol.tex`, `sections/05_results.tex`, `sections/06_discussion.tex`, `tables/tab5_cpp_geometry_benchmark.tex`, `scripts/build_paper_assets.py` | Resolved |
| `R1-m1` | Minor | Added 75-frame balanced subset scope (`0/15` in `night_rain`), Wilson 95% CI `[41.7%, 84.8%]`, and `gt_iou50` counts (`3/15` at 0.45, `5/15` at 0.30) | `sections/01_introduction.tex`, `sections/05_results.tex`, `sections/06_discussion.tex`, `sections/07_conclusion.tex` | Resolved |
| `R2-M1` | Major (Blocking) | Fixed inverted Figure 4 caption from "misses 0/15" to "recalls 0/15 `CAMERA_MISS` cases (8 labeled ghost, 7 abstained)" | `sections/05_results.tex` | Resolved |
| `R2-M2` | Major (Blocking) | Reframed `S4 (Gemma 3 12B)` vs.\ `B3+Gates` as higher point-estimate full/selective Macro-F1 with overlapping 95% CIs and explicit coverage (56.7% vs.\ 61.7%); softened Highlight #4; framed `S5` prior anchoring as directional and hypothesis-generating | `main.tex`, `main_techrxiv.tex`, `highlights.txt`, `sections/01_introduction.tex`, `sections/05_results.tex`, `sections/06_discussion.tex`, `sections/07_conclusion.tex` | Resolved |
| `R2-M3` | Major (Blocking) | Distinguished Holm-adjusted primary `overall_recall@10` contrasts from unadjusted exploratory `mAP@20`/per-regime $p$-values; disclosed 15-contrast Holm sensitivity; explicitly interpreted `S4 - B2` cross-modal non-significance (`p = 0.483`) | `sections/04_experimental_protocol.tex`, `sections/05_results.tex` | Resolved |
| `R2-m1` | Minor | Fixed `S5_vlm2` Ghost F1 half-to-even rounding (`0.210 -> 0.211`, exact `0.2105`) via `ROUND_HALF_UP`; added record- vs.\ field-level faithfulness counts; added joint-bootstrap note to Table 3 | `scripts/build_paper_assets.py`, `tables/tab3_balanced_h2_multi_vlm.tex`, `sections/05_results.tex`, `sections/06_discussion.tex` | Resolved |
| `R3-M1` | Major (Blocking) | Eliminated all overfull `\hbox` warnings and severe Fig. 7 caption underfulls in both PDFs; silenced `hyperref` warnings in `main.tex`; removed `\IEEEmembership{[AFFILIATION]}` misuse in `main_techrxiv.tex` | `main.tex`, `main_techrxiv.tex`, `sections/01_introduction.tex`, `sections/03_methodology.tex`, `sections/04_experimental_protocol.tex`, `sections/05_results.tex`, `tables/tab3_balanced_h2_multi_vlm.tex` | Resolved |
| `R3-M2` | Major (Non-blocking) | Added explicit `\section*{Funding}` and licenses for `qwen2.5vl:7b` (`Apache-2.0`) and `gemma3:12b` (`Gemma Terms of Use`) | `sections/08_declarations.tex` | Resolved |
| `R3-m1` | Minor | Smoothed three stiff prose transitions (`nuanced verdict`, `Taken together,`, `Crucially,`); documented harmless BibTeX `empty pages` notices while preserving 45/45 verified `references.bib` parity | `sections/05_results.tex`, `sections/06_discussion.tex` | Resolved |

---

## Response to Reviewer 1

Thank you for checking our projection math, clustering implementation, oracle rules, multi-rater audit breakdown, and systems-benchmarking boundaries against the source code and JSON artifacts.

### `R1-M1` — Timestamp-Compensated SE(3) Projection, Clustering, and Oracle Specification
- **Action:** Revised Sections 3.2 and 3.3 (`sections/03_methodology.tex`), Section 5.5 (`sections/05_results.tex`), and Table 5 (`tables/tab5_cpp_geometry_benchmark.tex`, regenerated from `scripts/build_paper_assets.py`) to match `numpy_backend.py`, `conflicts.py`, and `oracle.py` verbatim.
- **Key revised text (`sections/03_methodology.tex`):** *"For each camera keyframe, all five calibrated radar sweeps in the sample undergo full ego-motion timestamp compensation through the SE(3) chain $\mathrm{Radar}(t_r) \rightarrow \mathrm{Ego}(t_r) \rightarrow \mathrm{Global} \rightarrow \mathrm{Ego}(t_c) \rightarrow \mathrm{Camera}(t_c) \rightarrow \mathrm{Image}(u, v)$ using pinhole intrinsics, while compensated horizontal velocity rotates via $R_{\mathrm{vel}} = R_{\mathrm{ec2g}}^{\top} R_{\mathrm{er2g}} R_{\mathrm{r2e}}$."* We further specify *"deterministic single-linkage connected-component clustering (equivalent to DBSCAN with $\mathrm{min\_samples} = 1$, retaining singleton returns without noise-point dropping) under an $O(N^2)$ pairwise adjacency graph"* and separate the `area >= 400 px^2` rule so it applies specifically to `UNMATCHED_CAMERA_DETECTION`.
- **Oracle details added:** Near-plane clipping (`min_depth = 0.1 m`), visibility (`visibility_level >= 2`, `num_lidar_pts >= 1`, area `>= 200 px^2`), range-adaptive BEV padding $\mathrm{pad}(r) = \mathrm{clip}(0.03r, 0.75, 2.0)$\,m, dual IoU thresholds (`0.35` unmatched-radar check vs.\ `0.30` camera/cross-modal pairing), and the `radar_present_in_bev_margin` override to `CONSISTENT_AGREEMENT`.

### `R1-M2` — Multi-Rater Human Audit Interpretation
- **Action:** Revised Sections 4.4, 5.6, 6.3, 7, and both Abstracts to separate rubric/UI errors from genuine 2D/3D-radar perceptual ambiguity and state the epistemic bound on unblinded R1 verification.
- **Key revised text (`sections/06_discussion.tex`):** *"The multi-rater 50-frame human spot-check separates two distinct failure modes that should not be conflated. First, R3's 28.0\% physically inadmissible error rate reflects untrained-rater rubric misunderstanding and cognitive load on an unconstrained 6-button form with no calibration warm-up or BEV panel: R3 mapped all 10/10 `RADAR_MISS_CAMERA_CATCH` frames to `CONSISTENT_AGREEMENT` and used `EXCLUDED_UNMAPPED_OBJECT` 0/50 times (alongside the `sc_45` BEV-margin edge case where both oracle and R3 output `CONSISTENT_AGREEMENT`), whereas blinded R2 scored 10/10 (100.0\%) on `RADAR_MISS_CAMERA_CATCH` using the identical interface... Second, genuine 2D/3D-radar perceptual ambiguity appears within the admissible `UNMATCHED_RADAR_IN_FRUSTUM` subset... Because blinded inter-rater reliability was low (R2--R3 6-class $\kappa = 0.1655$; Oracle--R2--R3 Fleiss' $\kappa = 0.2537$, $\alpha = 0.2587$), the blinded pass does not independently certify R1's unblinded 90.7\% oracle precision, which carries 3D-GT confirmation-bias risk."*

### `R1-M3` — 3D vs. 4D Radar & C++17 WSL2 Benchmark Scope
- **Action:** Renamed Table 5 synthetic rows from `Synthetic 4D` to `Synthetic dense`, added a caption disclaimer noting the absence of real elevation coordinates, documented the $O(N^2)$ clustering scaling (`3.79 ms` at `N = 2,000`), and explicitly contrasted Windows 11 `NumPyGeometryBackend` M6 runs against WSL2 GCC 13.3.0 in-memory microbenchmarks (excluding DuckDB I/O) and VLM-bound Stage 2 latency (`12.77 s` mean).

### `R1-m1` — Faster R-CNN v2 Balanced Subset Scope
- **Action:** Added the Wilson 95% CI (`[41.7%, 84.8%]`), noted `0/15` sampled `CAMERA_MISS` conflicts occurred in `night_rain`, clarified that this is a 75-frame balanced subset audit rather than a full 41,184-frame Stage 1 re-index, and reported the complementary GT-IoU counts (`detected_by_frcnn_gt_iou50 = 3/15` at `0.45`, `5/15` at `0.30`).

---

## Response to Reviewer 2

Thank you for catching the Figure 4 caption inversion, double-rounding discrepancy, overlapping-CI phrasing, and multiplicity/attribution gaps.

### `R2-M1` — Inverted Figure 4 Caption
- **Action:** Corrected `sections/05_results.tex` Figure 4 caption immediately (also caught during visual PDF inspection: `fig4_confusion_matrices.pdf` renders 3 panels — `B1`, `S4 (Qwen2.5-VL-7B)`, and `S4 (Gemma 3 12B)` — so the caption now matches those 3 panels accurately and cross-references Table 3 for `S5` metrics).
- **Key revised text:** *"(a) ungrounded `B1`, (b) `S4 (Qwen2.5-VL-7B)`, and (c) `S4 (Gemma 3 12B)`... `S4 (Qwen2.5-VL-7B)` suppresses false alarms but recalls 0/15 `CAMERA_MISS` cases (8 labeled ghost, 7 abstained), while `S4 (Gemma 3 12B)` recovers 4/15 TP with only 1 FP. (See Table 3 for `S5` metrics: `S5_vlm2` recovers 6/15 TP at the cost of ghost-clutter recall, 2/15 TP.)"*

### `R2-M2` — Overlapping 95% CIs, Coverage Trade-Off, and `S5` Prior Anchoring
- **Action:** Updated `main.tex`, `main_techrxiv.tex`, `highlights.txt`, and Sections 1, 5.3, 6.1, 6.2, and 7 so no location claims statistically established superiority where 95% CIs overlap or paired $p$-values exceed 0.05.
- **Key revised text (`main.tex` Abstract):** *"unprimed `gemma3:12b` achieves higher point-estimate full (0.6255 vs.\ 0.6066) and selective Macro-F1 (0.8611 at 56.7\% coverage vs.\ 0.7804 at 61.7\%) than gated rule baseline `B3+Gates` with overlapping 95\% CIs, while suggesting directional prior anchoring in rule-primed `S5`."*
- **Key revised highlight (`highlights.txt`):** *"Unprimed Gemma 3 12B reaches 0.861 selective Macro-F1 (vs 0.780 gated rule)."* (76 chars, `<= 85`).
- **Key revised text (`sections/05_results.tex`):** *"Passing the `B3` rule prior into the critic (`S5`) produced asymmetric, capability-dependent directional shifts, although aggregate full Macro-F1 deltas at $n = 60$ did not reach statistical significance."*

### `R2-M3` — Holm-Bonferroni Scope & `S4 - B2` Cross-Modal Non-Significance
- **Action:** Updated Sections 4.3 and 5.2 to label `mAP@20`, `MRR@20`, and per-regime $p$-values explicitly as unadjusted exploratory paired bootstrap values, disclose the 15-contrast Holm sensitivity check (`only S4-B2 overall Recall@10 remains below 0.05`), and explain `S4 - B2` on `cross_modal_conflict`.
- **Key revised text (`sections/05_results.tex`):** *"was statistically indistinguishable from `B2` (`Recall@10` $\Delta = +0.0600$, 95\% CI $[-0.100, +0.215]$, $p = 0.483$; `mAP@20` $\Delta = +0.0006$, $p = 0.983$) because `B2` shares the same LLM planner and SQL conflict filters; `S4`'s decisive overall gain over `B2` therefore stems primarily from `visual_semantic` queries."*

### `R2-m1` — Rounding, Faithfulness Granularity, and Table 3 Bootstrap Note
- **Action:** Updated `scripts/build_paper_assets.py` to round `CM F1` and `Ghost F1` via `ROUND_HALF_UP` (producing `0.211` from exact `0.2105` in regenerated `tab3_balanced_h2_multi_vlm.tex`, matching prose in Sections 5.3 and 6.2). Added exact record- vs.\ field-level faithfulness counts in Sections 5.3 and 6.4 (`S4_vlm2`: 542 matched, 0 mismatched, 0 fabricated, 1 missing-core record; `S4_qwen`: 3 failed records / 3 prose fields balanced, 8 failed records / 9 prose fields query-driven; `S5_vlm2`: 1 failed record / 2 prose fields query-driven). Added the joint-bootstrap note (`n_boot = 2,000, seed 42`) to Table 3's caption.

---

## Response to Reviewer 3

Thank you for the production audit covering MiKTeX warnings, template macro compliance, declarations, and prose polish.

### `R3-M1` — Zero Overfull `\hbox`, Silenced Warnings, and TechRxiv Author Line
- **Action:**
  - `main.tex`: Added `plainpages=false,pdfpagelabels,hypertexnames=false` to `hyperref` and `\pdfstringdefDisableCommands{\def\corref#1{}\def\cnotenum#1{}}` to eliminate duplicate page destinations and PDF-string warnings.
  - `main_techrxiv.tex`: Replaced `\author{[AUTHOR\_NAME],~\IEEEmembership{[AFFILIATION]}%` with `\author{[AUTHOR\_NAME]%`.
  - `sections/01_introduction.tex`, `03_methodology.tex`, `04_experimental_protocol.tex`, `05_results.tex`, and `scripts/build_paper_assets.py` (`tab3` `\tabcolsep` tightened `3.2pt -> 2.6pt`): Inserted strategic `\allowbreak` markers inside long monospace identifiers and tightened wording so both `main.pdf` and `main_techrxiv.pdf` compile with `0` overfull `\hbox` warnings and `0` `badness 10000` underfull `\hbox` warnings.

### `R3-M2` — Funding Statement & Complete Pretrained Model Licenses
- **Action:** Added `\section*{Funding}` in `sections/08_declarations.tex` using standard Elsevier unfunded text, and added explicit licenses for `qwen2.5vl:7b` (`Apache-2.0, via Ollama`) and `gemma3:12b` (`Gemma Terms of Use, via Ollama`).

### `R3-m1` — Prose Transitions & BibTeX Housekeeping
- **Action:** Replaced `results support a nuanced verdict` with `performance depends on whether abstention is enforced`, `Taken together, these findings` with `These results`, and removed `Crucially,` in Section 6.3. Retained `paper/references.bib` unchanged (`45/45` verified, `0` critical/warning in `paper/ref_verification_audit.json`, `0` broken/uncited keys). The 5 `elsarticle-num.bst` `Warning--empty pages` notices correspond strictly to arXiv-indexed conference entries without official page ranges.
