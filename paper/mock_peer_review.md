# Mock Peer Review — SOTIF-Mine (Elsevier *Robotics and Autonomous Systems* & IEEE TechRxiv)

## Review setup

- **Input scope** Full manuscript package comprising `paper/main.tex` (Elsevier *RAS* wrapper), `paper/main_techrxiv.tex` (IEEE TechRxiv wrapper), `paper/highlights.txt`, `paper/sections/01_introduction.tex` through `08_declarations.tex`, `paper/tables/tab1_tier1_retrieval.tex` through `tab7_oracle_spotcheck_audit.tex`, `paper/references.bib`, `paper/ref_verification_audit.json`, `logs/paper_compile_ras.log`, `logs/paper_compile_techrxiv.log`, and underlying verified code/JSON artifacts (`src/sotif_mine/geometry/numpy_backend.py`, `src/sotif_mine/geometry/conflicts.py`, `src/sotif_mine/eval/oracle.py`, `eval/trainval/oracle_spotcheck_multirater_audit.json`, `eval/trainval/oracle_spotcheck_blinded_r2.html`, `experiments/m6_heldout_test/summary.json`, `experiments/roi_upgrade/roi1_b3_gates_stats.json`, `experiments/roi_upgrade/heldout_test_v2/summary.json`, `experiments/roi_upgrade/roi4_second_detector_audit.json`, and `experiments/geom_benchmark/results_trainval.json`).
- **Assessment boundary** Pre-submission adversarial review focused on technical validity, radar/perception rigor, statistical calibration, prose-to-artifact parity, and journal compliance. No new experiments were executed and no numbers were modified outside existing verified artifacts.
- **Transparency note on reviewer independence** The three domain-scoped reviewer reports below were generated in a single shared session rather than three separate mutually blind subagent invocations. Mutual blindness therefore cannot be guaranteed. Each report reflects a distinct preassigned review lens (ADAS radar/perception specialist, multimodal RAG/VLM and statistics skeptic, and Elsevier *RAS* editorial/production compliance) and was followed by a separate forensic consistency audit and synthesis pass.
- **Shared manuscript claim summary** SOTIF-Mine enforces physical database isolation between runtime DuckDB/LanceDB stores and a 3D-projected evaluation oracle on 170 `nuScenes v1.0-trainval` scenes (41,184 camera keyframes, 1,261,389 projected conflicts). On a frozen 102-scene Held-Out `test` split, LLM-planned Hybrid RRF (`S4`) reports higher overall `Recall@10` (0.5167; Holm $p \le 0.0290$ vs.\ `B1`, `B2`, `B3`), `mAP@20` (0.4269), and abstention F1 (0.7200, 95.0% true-conflict recall). Conflict-type-specialized Pydantic schemas raise physical admissibility from 52.0% (`B1`) to 100.0% with zero structured numeric mismatches or fabrications across `qwen2.5vl:7b` and `gemma3:12b`. Unprimed `gemma3:12b` reports higher point-estimate canonical Macro-F1 than gated rule baseline `B3+Gates` (0.6255 vs.\ 0.6066 full; 0.8611 vs.\ 0.7804 selective), while rule-primed `S5` exhibits asymmetric behavior across model sizes. External checks include a WSL2 C++17 geometry kernel (15.81x p50 speedup), a 75-frame Faster R-CNN v2 audit (10/15 shared camera misses at 0.45), and a 50-frame multi-rater human oracle audit (R1 unblinded 90.7%, R2 blinded 54.0%, R3 blinded 43.5%).
- **Visible evidence base** All 7 programmatic `booktabs` tables, 8 main figures plus graphical abstract, 45/45 verified BibTeX records, MiKTeX compile logs, and raw experiment JSON/source files listed above.
- **Missing materials affecting confidence** Author identity metadata remains templated (`[AUTHOR_NAME]`, `[AFFILIATION]`, `[CITY]`, `[COUNTRY]`, `[EMAIL]`). No real elevation-resolved 4D radar dataset evaluation is included. Blinded human annotation lacks a same-protocol multi-rater calibration round with BEV radar context.

---

## Reviewer 1 (ADAS Radar/Perception Specialist Lens)

- **Overall assessment** SOTIF-Mine tackles an operationally important perception-validation problem with unusual engineering discipline, particularly its physical runtime/evaluation database split, preservation of all 18 native nuScenes radar fields, and exclusion mask for unmapped categories such as cones and barriers. However, three radar/perception rigor gaps require revision before publication. The methodology omits the actual ego-motion timestamp-compensation transform chain and mislabels single-linkage connected-component clustering (`min_samples = 1`) as standard DBSCAN. The discussion over-attributes R3's 28.0% physically inadmissible errors to intrinsic 2D/3D-radar ambiguity rather than separating untrained-rater rubric/UI cognitive load from perceptual ambiguity on `UNMATCHED_RADAR_IN_FRUSTUM`. Finally, synthetic dense scaling ($N \in \{500, 2{,}000\}$) and cross-OS WSL2 microbenchmarks need sharper scope caveats.
- **Who would be interested in the results, and why** Autonomous-driving safety engineers working on ISO 21448 validation, perception-stack researchers auditing radar/camera disagreement logs, and applied robotics engineers building local reproducible mining pipelines under tight GPU budgets.
- **Major strengths** Strict preservation of all 18 native nuScenes radar attributes alongside nullable `elevation_deg`. Explicit exclusion mask preventing genuine cone/barrier reflections from inflating `RADAR_GHOST_CLUTTER`. Dual NumPy/C++17 backend verified with strict IEEE-754 compilation (zero `-ffast-math`) and zero integer/boolean parity mismatches across 600 Held-Out `test` frames. Transparent reporting of where simple radar heuristics (`B3`) outperform local VLMs on canonical classification.

### Major Concerns

- **Concern ID** R1-M1
- **Severity** Major
- **Blocking** Yes
- **Axis** Technical soundness / reproducibility
- **Claim pointer** `paper/sections/03_methodology.tex` lines 24 to 37; `paper/sections/05_results.tex` line 65; `paper/tables/tab5_cpp_geometry_benchmark.tex` line 12.
- **Evidence pointer** `src/sotif_mine/geometry/numpy_backend.py` lines 105 to 139 and 243 to 284; `src/sotif_mine/geometry/conflicts.py` lines 401 to 415 and 569 to 574; `src/sotif_mine/eval/oracle.py` lines 126 to 164, 195 to 205, 569 to 574, 622 to 646, and 662 to 668.
- **Concern** The methodology compresses key projection, clustering, and oracle steps in ways that contradict or omit the actual code. First, line 24 omits the full timestamp-compensated SE(3) chain (`Radar(t_r) -> Ego(t_r) -> Global -> Ego(t_c) -> Camera(t_c) -> Image(u,v)`) and the compensated-velocity rotation $R_{\mathrm{vel}} = R_{\mathrm{ec2g}}^\top R_{\mathrm{er2g}} R_{\mathrm{r2e}}$. Second, line 24 states that camera boxes must satisfy both `score >= 0.45` and `area >= 400 px^2` prior to matching, whereas `conflicts.py` filters `score >= 0.45` for cluster matching and enforces `area >= 400 px^2` only when emitting `UNMATCHED_CAMERA_DETECTION` records. Third, calling the clustering routine "DBSCAN clustering" without qualification is imprecise because `numpy_backend.py` computes connected components of an $O(N^2)$ pairwise adjacency graph (`eps_xy = 2.0 m`, `eps_vel = 2.0 m/s`), equivalent to DBSCAN with `min_samples = 1`, which retains every isolated singleton return and performs zero noise-point rejection. Fourth, the oracle description omits `min_depth = 0.1 m` clipping, `visibility_level >= 2`, `num_lidar_pts >= 1`, range-adaptive BEV box padding $\mathrm{pad}(r) = \mathrm{clip}(0.03r, 0.75, 2.0)$\,m, the dual IoU thresholds (0.35 for unmatched-radar already-detected checks vs.\ 0.30 for camera/cross-modal GT pairing), and the `radar_present_in_bev_margin` override to `CONSISTENT_AGREEMENT` on `UNMATCHED_CAMERA_DETECTION`.
- **Why it matters** In automotive radar engineering, timestamp compensation between asynchronous sweeps and camera exposure is load-bearing for preventing velocity-proportional projection smear, and retaining singleton returns (`min_samples = 1`) substantially increases ghost-clutter volume compared with density-filtered DBSCAN (`min_samples >= 2`). Omitting these details prevents faithful replication and risks misleading radar specialists.
- **Resolution test** Rewrite Section 3.2 and Section 3.3 to state the exact SE(3) transform chain, $R_{\mathrm{vel}}$, frustum guards (`depth > 1.0 m`, 1\,px border margin, range $\le 80.0$ m), separate `area >= 400 px^2` rule, single-linkage connected-component clustering (`min_samples = 1`, retaining singletons, $O(N^2)$ adjacency), and exact oracle visibility/BEV-padding/IoU thresholds. Align wording in Section 5.5 and Table 5.

- **Concern ID** R1-M2
- **Severity** Major
- **Blocking** Yes
- **Axis** Technical soundness / external validity
- **Claim pointer** `paper/sections/06_discussion.tex` line 17; `paper/sections/05_results.tex` line 83.
- **Evidence pointer** `eval/trainval/oracle_spotcheck_multirater_audit.json` (lines 24 to 425, 453 to 579); `eval/trainval/oracle_spotcheck_blinded_r2.html`; `eval/trainval/oracle_spotcheck_50.json` (`sc_45`).
- **Concern** The Discussion treats R3's 28.0% physical inadmissibility rate and low R2--R3 agreement ($\kappa = 0.1655$) largely as proof of "intrinsic 2D/3D-radar ambiguity." The item-level audit shows two distinct failure mechanisms that must not be conflated. First, R3's 14/50 inadmissible entries consist of all 10/10 `RADAR_MISS_CAMERA_CATCH` frames (`sc_31..40`) systematically labeled `CONSISTENT_AGREEMENT`, 3 `RADAR_GHOST_CLUTTER` frames (`sc_20`, `sc_23`, `sc_28`) labeled `RADAR_MISS_CAMERA_CATCH`, and 1 oracle BEV-margin edge case (`sc_45`, `UNMATCHED_CAMERA_DETECTION` where both the oracle and R3 output `CONSISTENT_AGREEMENT`, which R1 marked incorrect). R3 also assigned `EXCLUDED_UNMAPPED_OBJECT` 0/50 times. By contrast, blinded R2 scored 10/10 (100.0%) on `RADAR_MISS_CAMERA_CATCH` using the exact same HTML sheet (`oracle_spotcheck_blinded_r2.html`). That divergence points strongly to untrained-rater rubric misunderstanding and cognitive load on an unconstrained 6-button form with no calibration warm-up or BEV panel, not intrinsic sensor ambiguity on camera-only detections. Second, genuine 2D/3D-radar perceptual ambiguity appears inside the *admissible* `UNMATCHED_RADAR_IN_FRUSTUM` subset, where *both* blinded raters struggled (`R2` 5/15 `CAMERA_MISS`, 6/15 `GHOST`; `R3` 6/14 decided `CAMERA_MISS`, 9/13 decided `GHOST`). Finally, because blinded inter-rater agreement is low ($\kappa = 0.1655$ R2--R3; Oracle--R2--R3 Fleiss' $\kappa = 0.2537$, Krippendorff's $\alpha = 0.2587$), the blinded pass cannot independently certify R1's 90.7% unblinded precision, which carries 3D-GT confirmation-bias risk.
- **Why it matters** Overclaiming R3's `RADAR_MISS` rubric collapse as perceptual ambiguity weakens the scientific credibility of the validity audit. Honestly separating rubric/UI errors from `UNMATCHED_RADAR` ambiguity makes the motivation for conflict-type-constrained UIs and calibration warm-ups airtight.
- **Resolution test** Revise Section 4.4, Section 5.6, Section 6.3, and Section 7 to (i) document the unconstrained 6-button HTML form lacking BEV plots and warm-up calibration, (ii) break down R3's 14 inadmissible labels accurately including `sc_45` and contrast against R2's 10/10 `RADAR_MISS` accuracy, (iii) localize genuine 2D/3D-radar perceptual ambiguity specifically to `UNMATCHED_RADAR_IN_FRUSTUM` and nighttime crops, and (iv) state explicitly that low blinded agreement limits independent confirmation of R1's unblinded 90.7% precision.

- **Concern ID** R1-M3
- **Severity** Major
- **Blocking** No
- **Axis** Technical soundness / systems evaluation
- **Claim pointer** `paper/sections/05_results.tex` line 65; `paper/tables/tab5_cpp_geometry_benchmark.tex` lines 18 to 21; `paper/sections/06_discussion.tex` line 32.
- **Evidence pointer** `experiments/geom_benchmark/results_trainval.json` (lines 5 to 15, 357 to 446); `paper/sections/04_experimental_protocol.tex` lines 19 and 31.
- **Concern** Labeling high-density synthetic scaling tests ($N \in \{500, 2{,}000\}$ points/frame) as "Synthetic 4D" risks implying elevation-resolved 4D radar performance validation when `elevation_deg` remains `NULL` throughout. Moreover, the connected-component clustering kernel uses $O(N^2)$ pairwise adjacency, reaching 3.79\,ms p50 at $N = 2{,}000$ points/frame (compared with 0.0022\,ms at nuScenes density). Finally, main M6 experiments ran on native Windows 11 (`NumPyGeometryBackend`, Python 3.11.18) whereas the C++17 microbenchmark ran in WSL2 Ubuntu 24.04 (GCC 13.3.0, Python 3.12.3, NumPy 2.4.6) over preloaded in-memory arrays excluding DuckDB I/O, and interactive Stage 2 query latency remains dominated by local VLM inference (12.77\,s mean vs.\ 33.41\,$\mu$s C++ geometry).
- **Why it matters** Real 4D imaging radars generate elevation-resolved returns at tens of kHz per frame, where $O(N^2)$ clustering ceases to be negligible and requires spatial hashing or KD-trees. Readers also need clear separation between Stage 1 offline geometry speedups and Stage 2 end-to-end latency.
- **Resolution test** Add explicit caveats in Section 4.4, Section 5.5, Table 5, and Section 6.5 distinguishing schema readiness and synthetic point-count load testing from real 4D elevation data, noting the $O(N^2)$ clustering scaling, documenting the cross-OS WSL2 in-memory benchmark setup, and contrasting geometry speedup against VLM-bound Stage 2 latency.

### Minor Comments

- **Concern ID** R1-m1
- **Severity** Minor
- **Axis** External validity / reporting completeness
- **Affected element** Faster R-CNN v2 cross-detector audit scope
- **Evidence pointer** `experiments/roi_upgrade/roi4_second_detector_audit.json` (lines 16 to 22, 39 to 40, 88 to 89); `paper/sections/05_results.tex` line 77; `paper/sections/06_discussion.tex` line 15.
- **Issue** The manuscript reports `10/15 (66.7%)` shared camera misses at threshold 0.45 without giving the small-sample Wilson 95% CI (`[41.7%, 84.8%]`), noting that none of the 15 sampled `CAMERA_MISS` conflicts occurred in `night_rain`, clarifying that this is a 75-frame balanced subset audit rather than a full 41,184-frame Stage 1 re-index, or reporting the stricter GT-IoU check (`detected_by_frcnn_gt_iou50 = 3/15` at 0.45 and `5/15` at 0.30).
- **Required correction** Add the Wilson 95% CI, balanced-subset caveat (`0/15` in `night_rain`), and complementary `gt_iou50` counts in Section 5.6, and clarify the 75-frame subset scope in Introduction, Discussion, and Conclusion.

- **Technical failings that need to be addressed before the case is established** `R1-M1`, `R1-M2`.
- **Assessment against journal criteria** Originality is strong for reproducible safety-mining infrastructure. Scientific importance is moderate-to-high once claims stay calibrated to 3D radar and small-sample audits. Technical soundness requires the geometry/oracle/human-audit clarifications above. Readability for nonspecialists is good.
- **Recommendation posture** Major Revision (all blocking concerns addressable from existing verified code and JSON artifacts without new experiments).

---

## Reviewer 2 (Multimodal RAG / VLM & Statistics Skeptic Lens)

- **Overall assessment** The experimental protocol shows commendable restraint in several respects, notably scene-disjoint splitting, pre-test config SHA-256 freezing, balanced diagnostics, scene-clustered bootstrap CIs, and explicit reporting of `B3`'s strong canonical F1. Nonetheless, a factual inversion appears in the Figure 4 caption, several prose statements overstate point-estimate wins across widely overlapping 95% confidence intervals (and unequal coverage), secondary exploratory $p$-values sit alongside Holm-adjusted primary $p$-values without clear separation, and the non-significant `S4 - B2` cross-modal result (`p = 0.483`) deserves explicit interpretation rather than passing mention.
- **Who would be interested in the results, and why** Multimodal RAG researchers, VLM reliability/hallucination evaluators, and applied ML scientists interested in grammar-constrained decoding and selective abstention trade-offs on local open-weight models.
- **Major strengths** Zero LLM-as-a-judge circularity. Pre-registered config hashes logged prior to Held-Out `test`. Inclusion of the unconfounded `B3+Gates` control separating physical gating from VLM reasoning. Detailed 12-case failure taxonomy disclosing real planner and critic errors.

### Major Concerns

- **Concern ID** R2-M1
- **Severity** Major
- **Blocking** Yes
- **Axis** Internal consistency / factual accuracy
- **Claim pointer** `paper/sections/05_results.tex` line 44 (Figure 4 caption).
- **Evidence pointer** `experiments/roi_upgrade/heldout_test_v2/summary.json` (`S4_qwen` `CAMERA_MISS_RADAR_CATCH`: `tp = 0`, `fn = 15`, `8` predicted ghost, `7` abstained); `paper/sections/05_results.tex` line 39.
- **Concern** The Figure 4 caption reads "`S4 (Qwen2.5-VL-7B)` suppresses false alarms but **misses 0/15** `CAMERA_MISS` cases." In reality, `S4_qwen` achieves 0/15 true positives, meaning it *recalls* 0/15 and *misses* all 15/15 `CAMERA_MISS_RADAR_CATCH` cases.
- **Why it matters** This is an exact logical inversion directly contradicting the adjacent paragraph and Table 3 (`CM F1 = 0.000`).
- **Resolution test** Replace "misses 0/15 `CAMERA_MISS` cases" with "recalls 0/15 `CAMERA_MISS` cases (8 labeled ghost, 7 abstained)".

- **Concern ID** R2-M2
- **Severity** Major
- **Blocking** Yes
- **Axis** Statistical inference / claim calibration
- **Claim pointer** `paper/main.tex` Abstract & Highlight 4; `paper/highlights.txt` line 4; `paper/sections/05_results.tex` lines 39 and 48; `paper/sections/06_discussion.tex` lines 7 and 10; `paper/sections/07_conclusion.tex` line 6.
- **Evidence pointer** `experiments/roi_upgrade/heldout_test_v2/summary.json` (`S4_vlm2` Full F1 `0.6255 [0.4954, 0.7332]`, Sel F1 `0.8611 [0.7221, 0.9641]` at `cov = 0.5667`, $n = 34$; `B3+Gates` Full F1 `0.6066 [0.4807, 0.7086]`, Sel F1 `0.7804 [0.6429, 0.8923]` at `cov = 0.6167`, $n = 37$; `S4_vlm2 - S4_qwen` $\Delta = +0.0849 [-0.0208, +0.1766]$, $p = 0.127$; `S5_qwen - S4_qwen` $\Delta = +0.0660 [-0.0358, +0.1608]$, $p = 0.190$; `S5_vlm2 - S4_vlm2` $\Delta = -0.0502 [-0.1548, +0.0716]$, $p = 0.390$; `S5_vlm2 - B3+Gates` $\Delta = -0.0313 [-0.1157, +0.0622]$, $p = 0.540$).
- **Concern** Multiple headline locations assert that `S4 (Gemma 3 12B)` "exceeds," "beats," or "surpasses" `B3+Gates` on full (0.6255 vs.\ 0.6066, $\Delta = +0.0189$) and selective Macro-F1 (0.8611 vs.\ 0.7804) without flagging that 95% CIs overlap substantially at $n = 60$ and that selective Macro-F1 is computed at 5.0\,pp lower coverage ($n = 34$ vs.\ $37$). Similarly, the claim of capability-dependent prior anchoring in `S5` rests on aggregate full Macro-F1 deltas that do not reach statistical significance at $n = 60$ (`S5_vlm2 - S4_vlm2` $p = 0.390$; `S5_qwen - S4_qwen` $p = 0.190$). While the per-class ghost-clutter shift (`7/15` to `2/15` TP; F1 `0.560` to `0.2105`) and exact `S5_qwen = B3+Gates` mirroring ($\Delta = 0.0000$, $p = 1.000$) provide strong mechanistic evidence, describing the aggregate interaction as established overclaims the statistical precision available at $n = 60$.
- **Why it matters** Selective metrics are incomparable without simultaneous coverage reporting, and overlapping bootstrap CIs at $n = 60$ cannot sustain unqualified superiority verbs.
- **Resolution test** Reframe `S4_vlm2` vs.\ `B3+Gates` across Abstract, Highlights, Results, Discussion, and Conclusion as higher *point-estimate* full and selective Macro-F1 with overlapping 95% CIs and explicit coverage (56.7% vs.\ 61.7%). Characterize `S5` prior anchoring as a *directional, hypothesis-generating* interaction supported by per-class confusion shifts and `S5_qwen = B3+Gates` mirroring while stating the non-significant aggregate $p$-values.

- **Concern ID** R2-M3
- **Severity** Major
- **Blocking** Yes
- **Axis** Multiple-testing transparency / attribution of gains
- **Claim pointer** `paper/sections/05_results.tex` lines 12 and 23; `paper/sections/04_experimental_protocol.tex` line 24.
- **Evidence pointer** `experiments/m6_heldout_test/summary.json` (`paired_deltas.h1_retrieval`); `experiments/roi_upgrade/roi1_b3_gates_stats.json` (`holm_bonferroni_h1_retrieval.primary_3_overall_recall10` and `s4_15_contrasts`).
- **Concern** Section 5.2 presents Holm-adjusted primary $p$-values (`overall_recall@10`: $p_{\mathrm{Holm}} = 0.0220, < 0.001, 0.0290$) right beside unadjusted exploratory $p$-values (`overall mAP@20` $p = 0.022, 0.005, 0.005$; `cross_modal Recall@10` $p = 0.010, 0.012$) without explicitly marking the secondary $p$-values as unadjusted. It also buries `S4 - B2` on `cross_modal_conflict` (`+0.0600`, $p = 0.483$) inside a parenthetical without stating that `S4` and `B2` are statistically indistinguishable on `cross_modal_conflict` (`Recall@10` 95% CI $[-0.100, +0.215]$, $p = 0.483$; `mAP@20` $\Delta = +0.0006$, $p = 0.983$). Because `B2` shares the identical LLM query planner and SQL conflict predicates, `S4`'s decisive overall advantage over `B2` arises from `visual_semantic` queries (`0.6500` vs.\ `0.2900`), not from cross-modal SQL conflict retrieval. Additionally, under a conservative exploratory 15-contrast Holm adjustment spanning all `S4` comparisons in `roi1_b3_gates_stats.json`, only `S4 - B2 overall_recall@10` remains below 0.05.
- **Why it matters** Distinguishing prespecified confirmatory tests from exploratory contrasts and honestly attributing where hybrid RAG actually wins prevents over-interpretation of `S4`'s cross-modal retrieval superiority.
- **Resolution test** Label secondary `mAP@20` and per-regime $p$-values as unadjusted exploratory values in Sections 4.3 and 5.2, explicitly disclose the 15-contrast Holm sensitivity readout, and explain why `S4` and `B2` are statistically indistinguishable on `cross_modal_conflict`.

### Minor Comments

- **Concern ID** R2-m1
- **Severity** Minor
- **Axis** Numeric precision / rounding / provenance
- **Affected element** `S5_vlm2` Ghost F1 rounding, faithfulness granularity, and Table 3 bootstrap note.
- **Evidence pointer** `experiments/roi_upgrade/heldout_test_v2/summary.json` (`S5_vlm2` Ghost F1 `4/19 = 0.210526...`, stored as `0.2105`; `S4_vlm2` balanced faithfulness `missing_core_count = 1`, `total_mismatched = 0`; `query_driven_80_check` `total_mismatched = 2`); `experiments/m6_heldout_test/summary.json` (`S4` query faithfulness `pass_rate = 0.9556`, `count = 180`, `total_mismatched = 9`).
- **Issue** (1) Python round-half-to-even turned `0.2105` into `0.210` in Table 3, Section 5.3 line 48, and Section 6.2 line 10, instead of `0.211` (half-up from `0.210526...`). (2) Faithfulness prose blends record-level failures and field-level mismatches without distinguishing `S4_vlm2` (1 missing-core record, 0 mismatches), `S4_qwen` balanced (3 failed records, 3 prose mismatches) vs.\ query-driven (8 failed records, 9 prose fields), and `S5_vlm2` query-driven (1 failed record, 2 prose fields). (3) Table 3 omits noting that bootstrap CIs were computed jointly in the v2 multi-VLM run ($n_{\mathrm{boot}} = 2{,}000$, seed 42), explaining minor $\le 0.008$ Monte Carlo drift relative to ROI #1 standalone runs.
- **Required correction** Format `CM F1` and `Ghost F1` using `ROUND_HALF_UP` in `scripts/build_paper_assets.py` (producing `0.211`), update prose to match, add exact record/field faithfulness counts in Sections 5.3 and 6.4, and add the joint-bootstrap note to Table 3's caption.

- **Technical failings that need to be addressed before the case is established** `R2-M1`, `R2-M2`, `R2-M3`.
- **Assessment against journal criteria** High methodological originality in zero-leakage benchmarking and grammar-constrained verification. Strong empirical transparency. Statistical rigor and caption accuracy need the targeted fixes above.
- **Recommendation posture** Major Revision (all blocking concerns fully resolvable from existing verified JSONs).

---

## Reviewer 3 (Elsevier *RAS* Editor — Compliance & Production Lens)

- **Overall assessment** The manuscript fits Elsevier *Robotics and Autonomous Systems* scope and uses `elsarticle`, a compliant Graphical Abstract (`2244 x 1039 px`, exceeding `1328 x 531 px`), a `<= 250`-word Abstract (`222` cleaned words), 5 highlights (`<= 78` chars each), clean MIT/CC BY-NC-SA 4.0 data/code availability statements, and a clear generative-AI disclosure. All 45 BibTeX keys verify cleanly with zero broken or uncited keys. Remaining production issues center on eliminating LaTeX overfull `\hbox` warnings and severe caption underfulls in both PDFs, fixing `\IEEEmembership` misuse in the IEEE TechRxiv wrapper, adding a mandatory `Funding` section and complete open-weight model licenses, and removing a few stiff prose transitions.
- **Who would be interested in the results, and why** *RAS* readers building perception validation, safety-assurance, and autonomous-vehicle diagnostic pipelines.
- **Major strengths** Complete 45/45 verified bibliography (`paper/ref_verification_audit.json`, 0 critical/warning). Clean separation between Elsevier `elsarticle` (`main.tex`) and IEEE TechRxiv `IEEEtran` (`main_techrxiv.tex`) wrappers with zero Elsevier header leakage into TechRxiv. Zero em-dashes and zero banned AI-tell phrases detected by automated gate tests. Ready for `$0` Subscription (non-APC) publication route.

### Major Concerns

- **Concern ID** R3-M1
- **Severity** Major
- **Blocking** Yes
- **Axis** LaTeX production quality / template compliance
- **Claim pointer** `logs/paper_compile_ras.log`; `logs/paper_compile_techrxiv.log`; `paper/main_techrxiv.tex` line 21.
- **Evidence pointer** `logs/paper_compile_ras.log` (overfull `\hbox` of `7.03 pt` in `01_introduction.tex`, `7.87 pt` in `04_experimental_protocol.tex`, `1.88 pt` in `tab3_balanced_h2_multi_vlm.tex`; underfull `\hbox` badness `6157` in `03_methodology.tex` and `7667` in `05_results.tex` Fig. 7 caption; `hyperref` duplicate `page.1`/`page.2` and `\corref`/`\cnotenum` PDF string warnings); `logs/paper_compile_techrxiv.log` (overfull `\hbox` of `6.39 pt` and `17.61 pt` in `03_methodology.tex`, `10.17 pt` in `04_experimental_protocol.tex`; underfull `\hbox` badness `10000` in Fig. 7 caption); `paper/main_techrxiv.tex` line 21 (`\IEEEmembership{[AFFILIATION]}`).
- **Concern** Both PDFs compile with three overfull `\hbox` warnings and severe underfull caption lines, `main.tex` emits four `hyperref` PDF-string warnings and two duplicate page-destination warnings, and `main_techrxiv.tex` misuses `\IEEEmembership` (reserved for IEEE membership grades such as Student Member or Senior Member) to display institutional affiliation.
- **Why it matters** Margin overflows and template macro misuse create avoidable desk-check friction during editorial screening at both Elsevier Editorial Manager and IEEE TechRxiv.
- **Resolution test** Reach `0` overfull `\hbox` warnings and `0` `badness 10000` underfull `\hbox` warnings in both final compile logs, silence `hyperref` PDF-string and duplicate-page warnings in `main.tex`, and remove `\IEEEmembership{[AFFILIATION]}` in `main_techrxiv.tex`.

- **Concern ID** R3-M2
- **Severity** Major
- **Blocking** No
- **Axis** Editorial compliance / licensing completeness
- **Claim pointer** `paper/sections/08_declarations.tex` lines 4 to 13.
- **Evidence pointer** `paper/sections/08_declarations.tex` (missing `\section*{Funding}`; line 10 lists licenses for RT-DETRv2, SigLIP 2, and Faster R-CNN v2 but omits licenses for `qwen2.5vl:7b` and `gemma3:12b`).
- **Concern** Elsevier *RAS* submission guidelines expect an explicit Funding statement even when research is unfunded. Additionally, the pretrained-model inventory lists licenses for three of the five models while omitting the licenses governing `qwen2.5vl:7b` (`Apache-2.0`) and `gemma3:12b` (`Gemma Terms of Use`).
- **Why it matters** Complete licensing and funding declarations speed technical screening and avoid revision holdbacks prior to review assignment.
- **Resolution test** Add `\section*{Funding}` using standard Elsevier unfunded text (noting in the submission checklist to update if grant-funded) and add explicit licenses for `qwen2.5vl:7b` and `gemma3:12b`.

### Minor Comments

- **Concern ID** R3-m1
- **Severity** Minor
- **Axis** Readability / bibliography housekeeping
- **Affected element** Prose transition phrasing and BibTeX housekeeping notes
- **Evidence pointer** `paper/sections/05_results.tex` line 39 (`results support a nuanced verdict`); `paper/sections/06_discussion.tex` lines 7 (`Taken together, these findings`) and 17 (`Crucially,`); `logs/paper_compile_ras.log` lines 220 to 224 (`Warning--empty pages` on 5 arXiv-indexed proceedings); `paper/references.bib` line 261 (`Dmitry and Lepikhin` split in `gemma2025gemma3`).
- **Issue** Three minor transitions read slightly formulaic despite passing the automated banned-phrase check. BibTeX emits 5 harmless `Warning--empty pages` notices under `elsarticle-num.bst` for arXiv-indexed conference papers (`paek2022kradar`, `sima2024drivelm`, `tian2024drivevlm`, `chen2025codalm`, `geifman2017selective`), and `gemma2025gemma3` mirrors arXiv's metadata split `Dmitry and Lepikhin` (left intact if preserving exact 216-author audit parity with `ref_verification_audit.json`).
- **Required correction** Smooth the three prose transitions in Sections 5.3, 6.1, and 6.3. Keep `references.bib` untouched at 45/45 verified entries (0 critical, 0 warning) for Gate 2/3 parity and note the 5 harmless `empty pages` BibTeX notices as acceptable arXiv-proceeding artifacts.

- **Technical failings that need to be addressed before the case is established** `R3-M1`.
- **Assessment against journal criteria** Compliance posture for Elsevier *RAS* (`$0` Subscription) and IEEE TechRxiv is strong once `R3-M1` and `R3-M2` are resolved and author placeholders are filled prior to upload.
- **Recommendation posture** Minor Revision (editorial/production fixes only).

---

## Forensic consistency audit (post-review editorial pass)

| Item | Classification | Detail |
|---|---|---|
| Fig. 4 caption vs.\ `heldout_test_v2/summary.json` | Confirmed internal error | Caption reads "misses 0/15 `CAMERA_MISS` cases"; JSON confirms `tp = 0, fn = 15` (recalls 0/15, misses 15/15). Caught by `R2-M1`. |
| `S5_vlm2` Ghost F1 rounding (`0.210` vs.\ `0.210526...`) | Confirmed internal error | Double-rounding/half-to-even formatted `0.2105` as `0.210` instead of `0.211` in `tab3`, Section 5.3, and Section 6.2. Caught by `R2-m1`. |
| `03_methodology.tex` geometry & oracle spec | Provenance gap | Omitted timestamp-compensated SE(3) chain, $R_{\mathrm{vel}}$, `area >= 400 px^2` scope, `min_samples = 1` connected-component clustering, and exact oracle BEV-padding / IoU / visibility rules. Caught by `R1-M1`. |
| `sc_45` inside R3's 14 inadmissible labels | Aggregation ambiguity | `sc_45` (`UNMATCHED_CAMERA_DETECTION`) was labeled `CONSISTENT_AGREEMENT` by both the oracle (`radar_present_in_bev_margin`) and R3, yet R1 judged the oracle incorrect. Must be reported explicitly alongside R3's 10/10 `RADAR_MISS -> CONSISTENT` rubric errors. Caught by `R1-M2`. |
| Abstract, Highlights, and `S4_vlm2` vs.\ `B3+Gates` | Overclaim / framing | `0.6255` vs.\ `0.6066` and `0.8611` (cov 56.7%) vs.\ `0.7804` (cov 61.7%) have overlapping 95% CIs at $n = 60$. Caught by `R2-M2`. |
| Confirmatory vs.\ exploratory `p`-values & `S4 - B2` cross-modal | Reporting ambiguity | Secondary `mAP@20` and per-regime `p`-values were unadjusted while primary `overall_recall@10` used Holm-Bonferroni; `S4 - B2 cross_modal` (`p = 0.483`) is indistinguishable. Caught by `R2-M3`. |
| `S4` query faithfulness mismatch count (`8` vs.\ `9`) | Reporting ambiguity | `m6_heldout_test/summary.json` shows `pass_rate = 0.9556` (`172/180`, so `8` failed records) and `total_mismatched = 9` prose fields (`0` structured). Must distinguish records vs.\ fields. Caught by `R2-m1`. |
| Bibliography 45/45 verification audit | Passed | `ref_verification_audit.json` confirms 45/45 Verified, 0 critical, 0 warning; `test_paper_gate3.py` confirms 0 broken and 0 uncited keys. |
| Tables 1, 2, 4, 5, 6, 7 numeric parity vs.\ JSONs | Passed | All point estimates, CIs, counts, and Wilson intervals match programmatic JSON sources exactly (except `tab3` Ghost F1 `0.210 -> 0.211` above). |
| Abstract word count & `highlights.txt` char limits | Passed | Cleaned Abstract = 222 words ($\le 250$); all 5 highlight bullets = 67 to 78 chars ($\le 85$). |
| Graphical abstract dimensions | Passed | `2244 x 1039 px` (exceeds Elsevier minimum `1328 x 531 px`). |

---

## Cross-review synthesis (post-review)

- **Consensus strengths** Physical zero-leakage dual-DB isolation, SHA-256 pre-test config freezing, unconfounded `B3+Gates` control, 45/45 verified bibliography, and candid reporting of local-VLM limits (`B3` canonical F1 and 12 real failure cases).
- **Consensus blocking concerns** No two reviewers flagged the exact same line-level bug, because the reports targeted orthogonal lenses (radar/perception, statistics/VLM, and editorial production). Together, the 7 blocking items (`R1-M1`, `R1-M2`, `R2-M1`, `R2-M2`, `R2-M3`, `R3-M1`) plus 2 non-blocking majors (`R1-M3`, `R3-M2`) and 3 minor items (`R1-m1`, `R2-m1`, `R3-m1`) are all fully addressable via precision edits using existing verified repository artifacts.
- **Where emphasis differs across reviewers** Reviewer 1 prioritizes exact sensor-geometry fidelity and separating rubric errors from `UNMATCHED_RADAR` ambiguity. Reviewer 2 prioritizes inferential modesty on $n = 60$ overlapping CIs, multiplicity labeling, and the inverted Figure 4 caption. Reviewer 3 prioritizes clean zero-warning LaTeX typesetting, TechRxiv macro correctness, and Elsevier metadata completeness.
- **Most important issues to resolve before submission** (1) Fix the inverted Figure 4 caption (`R2-M1`) and Ghost F1 rounding `0.210 -> 0.211` (`R2-m1`). (2) Document exact SE(3) timestamp compensation, `min_samples = 1` connected components, and oracle BEV/IoU rules (`R1-M1`). (3) Separate R3 rubric/UI errors (incl.\ `sc_45`) from `UNMATCHED_RADAR` perceptual ambiguity (`R1-M2`). (4) Calibrate `S4_vlm2` vs.\ `B3+Gates`, `S5` prior anchoring, and `S4 - B2` cross-modal non-significance (`R2-M2`, `R2-M3`). (5) Eliminate all overfull `\hbox` warnings, fix `\IEEEmembership`, add `Funding` and model licenses (`R3-M1`, `R3-M2`).

## Risk / unsupported claims

- **Real 4D imaging radar performance** Not assessable from current data (`elevation_deg = NULL` on nuScenes). Synthetic dense runs ($N \in \{500, 2{,}000\}$) test point-count throughput only, not height disambiguation.
- **Independent blinded certification of R1's 90.7% oracle precision** Not supported because R2--R3 blinded agreement is low ($\kappa = 0.1655$) and R1 operated under an asymmetric unblinded 3D-GT verification protocol.
- **Full-corpus cross-detector miss rate** Faster R-CNN v2 audit covers a 75-frame balanced subset ($n = 15$ `CAMERA_MISS`, 0 in `night_rain`), not all 41,184 keyframes.
- **Population-level superiority of `S4 (Gemma 3 12B)` over `B3+Gates` or of unprimed `S4` over rule-primed `S5`** Not established at $n = 60$ due to overlapping 95% CIs and non-significant paired bootstrap $p$-values; framed strictly as point-estimate and directional findings.
