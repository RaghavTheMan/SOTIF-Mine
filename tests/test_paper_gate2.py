"""Automated verification tests for Gate 2 publication assets (references, figures, tables)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"

EXPECTED_FIGURES = [
    "graphical_abstract",
    "fig1_architecture",
    "fig2_retrieval_h1",
    "fig3_attribution_h2",
    "fig4_confusion_matrices",
    "fig5_abstention_h3_latency",
    "fig6_cpp_geometry_scaling",
    "fig7_validity_audits",
    "fig8_inspector_qualitative",
]

EXPECTED_TABLES = [
    "tab1_tier1_retrieval.tex",
    "tab2_dev_schema_ablation.tex",
    "tab3_balanced_h2_multi_vlm.tex",
    "tab4_query_abstention_latency.tex",
    "tab5_cpp_geometry_benchmark.tex",
    "tab6_second_detector_audit.tex",
    "tab7_oracle_spotcheck_audit.tex",
]


def _load_json(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_bibliography_and_verification_audit() -> None:
    bib_path = PAPER_DIR / "references.bib"
    audit_path = PAPER_DIR / "ref_verification_audit.json"
    assert bib_path.exists()
    assert audit_path.exists()

    bib_text = bib_path.read_text(encoding="utf-8")
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text)
    assert 35 <= len(keys) <= 45, f"Expected 35-45 refs, got {len(keys)}"
    assert len(keys) == len(set(keys)), "Duplicate BibTeX citation keys found"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    summary = audit["summary"]
    assert summary["total_entries"] == len(keys)
    assert summary["verified_count"] == summary["total_entries"]
    assert summary["unverified_count"] == 0
    assert summary["needs_fix_count"] == 0
    assert summary["critical_issues"] == 0
    assert summary["warning_issues"] == 0
    assert {e["key"] for e in audit["entries"]} == set(keys)


def test_figures_exist_and_graphical_abstract_meets_elsevier_spec() -> None:
    for stem in EXPECTED_FIGURES:
        pdf = FIG_DIR / f"{stem}.pdf"
        png = FIG_DIR / f"{stem}.png"
        assert pdf.exists() and pdf.stat().st_size > 10_000, f"Missing/tiny PDF: {pdf}"
        assert png.exists() and png.stat().st_size > 20_000, f"Missing/tiny PNG: {png}"

    ga = Image.open(FIG_DIR / "graphical_abstract.png")
    assert ga.width >= 1328 and ga.height >= 531, (
        f"Graphical abstract {ga.size} below Elsevier minimum 1328x531"
    )


def test_tables_booktabs_braces_and_json_parity() -> None:
    for fname in EXPECTED_TABLES:
        path = TAB_DIR / fname
        assert path.exists(), f"Missing table: {path}"
        tex = path.read_text(encoding="utf-8")
        assert r"\toprule" in tex and r"\bottomrule" in tex
        assert r"\label{" in tex and r"\caption{" in tex
        # Balanced curly braces check
        depth = 0
        for ch in tex:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Unbalanced closing brace in {fname}"
        assert depth == 0, f"Unbalanced opening brace in {fname}"

    # Spot-check exact JSON-sourced values in LaTeX tables
    m6 = _load_json("experiments/m6_heldout_test/summary.json")
    roi1 = _load_json("experiments/roi_upgrade/roi1_b3_gates_stats.json")
    v2 = _load_json("experiments/roi_upgrade/heldout_test_v2/summary.json")
    geom = _load_json("experiments/geom_benchmark/results_trainval.json")
    roi4 = _load_json("experiments/roi_upgrade/roi4_second_detector_audit.json")
    spot = _load_json("eval/trainval/oracle_spotcheck_audit.json")

    t1 = (TAB_DIR / "tab1_tier1_retrieval.tex").read_text(encoding="utf-8")
    s4_r10 = m6["systems"]["S4"]["tier1_retrieval"]["overall"]["recall@10"]["mean"]
    hp_b1 = roi1["holm_bonferroni_h1_retrieval"]["primary_3_overall_recall10"]["holm_p"][
        "S4_minus_B1:overall_recall@10"
    ]
    assert f"{s4_r10:.4f}" in t1
    assert f"{hp_b1:.4f}" in t1

    t3 = (TAB_DIR / "tab3_balanced_h2_multi_vlm.tex").read_text(encoding="utf-8")
    vlm2_f1 = v2["balanced_diagnostic"]["S4_vlm2"]["attribution"]["full_coverage_macro_f1"]["mean"]
    assert f"{vlm2_f1:.4f}" in t3

    t5 = (TAB_DIR / "tab5_cpp_geometry_benchmark.tex").read_text(encoding="utf-8")
    sp = geom["stages"]["combined_runtime_frame_pipeline"]["single_frame"]["speedup_p50_x"]
    assert f"{sp:.2f}" in t5

    t6 = (TAB_DIR / "tab6_second_detector_audit.tex").read_text(encoding="utf-8")
    cm45 = roi4["thresholds"]["0.45"]["camera_miss_radar_catch"]
    assert f"{cm45['also_missed_by_frcnn_cluster_match']}/{cm45['total']}" in t6

    t7 = (TAB_DIR / "tab7_oracle_spotcheck_audit.tex").read_text(encoding="utf-8")
    assert f"{spot['decided_precision'] * 100:.1f}\\%" in t7
