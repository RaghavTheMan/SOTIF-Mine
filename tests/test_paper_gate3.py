"""Automated verification tests for Gate 3 Elsevier RAS & IEEE TechRxiv manuscript."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"
SECTIONS_DIR = PAPER_DIR / "sections"
LOGS_DIR = REPO_ROOT / "logs"

EXPECTED_SECTIONS = [
    "01_introduction.tex",
    "02_related_work.tex",
    "03_methodology.tex",
    "04_experimental_protocol.tex",
    "05_results.tex",
    "06_discussion.tex",
    "07_conclusion.tex",
    "08_declarations.tex",
]

EXPECTED_TABLES = [
    "tables/tab1_tier1_retrieval",
    "tables/tab2_dev_schema_ablation",
    "tables/tab3_balanced_h2_multi_vlm",
    "tables/tab4_query_abstention_latency",
    "tables/tab5_cpp_geometry_benchmark",
    "tables/tab6_second_detector_audit",
    "tables/tab7_oracle_spotcheck_audit",
]

EXPECTED_FIGURES = [
    "figures/fig1_architecture.pdf",
    "figures/fig2_retrieval_h1.pdf",
    "figures/fig3_attribution_h2.pdf",
    "figures/fig4_confusion_matrices.pdf",
    "figures/fig5_abstention_h3_latency.pdf",
    "figures/fig6_cpp_geometry_scaling.pdf",
    "figures/fig7_validity_audits.pdf",
    "figures/fig8_inspector_qualitative.pdf",
]

BANNED_AI_TELLS = [
    r"\bdelve\b",
    r"\bunderscore[sd]?\b",
    r"\bintricate\b",
    r"\btapestry\b",
    r"\btestament\b",
    r"\bpivotal\b",
    r"\bshowcase[sd]?\b",
    r"\bfoster[sed]?\b",
    r"\brealm\b",
    r"\bseamless(?:ly)?\b",
    r"\bpaves the way\b",
    r"\bof paramount importance\b",
    r"\bbridges the gap\b",
    r"\bsheds light on\b",
    r"\bin recent years\b",
    r"\bto the best of our knowledge\b",
    r"\bextensive experiments\b",
    r"\bcomprehensive experiments\b",
    r"\bit is worth noting\b",
    r"\bnotably,\b",
    r"\bimportantly,\b",
]


def _all_manuscript_text() -> str:
    parts = [
        (PAPER_DIR / "main.tex").read_text(encoding="utf-8"),
        (PAPER_DIR / "main_techrxiv.tex").read_text(encoding="utf-8"),
    ]
    for sec in EXPECTED_SECTIONS:
        parts.append((SECTIONS_DIR / sec).read_text(encoding="utf-8"))
    return "\n".join(parts)


def test_gate3_files_and_pdfs_exist() -> None:
    expected = [
        "main.tex",
        "main_techrxiv.tex",
        "highlights.txt",
        "main.pdf",
        "main_techrxiv.pdf",
    ]
    for fname in expected:
        p = PAPER_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty: {p}"
    assert (PAPER_DIR / "main.pdf").stat().st_size > 500_000
    assert (PAPER_DIR / "main_techrxiv.pdf").stat().st_size > 500_000
    for sec in EXPECTED_SECTIONS:
        assert (SECTIONS_DIR / sec).exists(), f"Missing section: {sec}"
    audit_path = REPO_ROOT / "eval" / "trainval" / "oracle_spotcheck_multirater_audit.json"
    assert audit_path.exists()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["schema_version"] == "2.0-multirater"
    assert set(audit["blinded_raters"].keys()) == {"R2", "R3"}


def test_all_bibtex_keys_cited_and_valid() -> None:
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))
    assert len(bib_keys) == 45

    cited_keys: set[str] = set()
    for match in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", _all_manuscript_text()):
        for key in match.split(","):
            cited_keys.add(key.strip())

    broken = cited_keys - bib_keys
    uncited = bib_keys - cited_keys
    assert not broken, f"Broken citation keys: {sorted(broken)}"
    assert not uncited, f"Uncited BibTeX keys: {sorted(uncited)}"


def test_all_tables_and_figures_included() -> None:
    sections_text = "\n".join(
        (SECTIONS_DIR / sec).read_text(encoding="utf-8") for sec in EXPECTED_SECTIONS
    )
    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    for tab in EXPECTED_TABLES:
        assert rf"\input{{{tab}}}" in sections_text, f"Table not included: {tab}"
    for fig in EXPECTED_FIGURES:
        assert fig in sections_text, f"Figure not included: {fig}"
    assert "figures/graphical_abstract.pdf" in main_tex


def test_abstract_word_count_and_highlights_length() -> None:
    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, flags=re.DOTALL)
    assert m is not None
    # Strip simple LaTeX formatting commands for word counting
    abs_text = re.sub(r"\\(texttt|mathrm|emph|textbf)\{([^}]*)\}", r"\2", m.group(1))
    abs_text = re.sub(r"\\[a-zA-Z]+\s*", " ", abs_text)
    abs_text = re.sub(r"[~$\\{}]", " ", abs_text)
    words = [w for w in abs_text.split() if re.search(r"[A-Za-z0-9]", w)]
    assert len(words) <= 250, f"Abstract too long: {len(words)} words > 250"

    highlights = [
        line.strip()
        for line in (PAPER_DIR / "highlights.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 4 <= len(highlights) <= 5, f"Expected 4-5 highlights, got {len(highlights)}"
    for i, bullet in enumerate(highlights, 1):
        assert len(bullet) <= 85, f"Highlight {i} exceeds 85 chars ({len(bullet)}): {bullet!r}"


def test_ras_declarations_and_techrxiv_wrapper_clean() -> None:
    decl = (SECTIONS_DIR / "08_declarations.tex").read_text(encoding="utf-8")
    for heading in [
        "CRediT authorship contribution statement",
        "Declaration of competing interest",
        "Data and code availability",
        "Declaration of generative AI and AI-assisted technologies in the writing process",
    ]:
        assert heading in decl, f"Missing mandatory declaration: {heading}"
    assert "https://github.com/RaghavTheMan/SOTIF-Mine" in decl
    assert "CC BY-NC-SA 4.0" in decl
    assert "MIT license" in decl

    tx = (PAPER_DIR / "main_techrxiv.tex").read_text(encoding="utf-8")
    banned_tx = [
        "elsarticle",
        r"\journal{",
        "Preprint submitted to Elsevier",
        "Robotics and Autonomous Systems",
    ]
    for banned in banned_tx:
        assert banned not in tx, f"Elsevier header text leaked into TechRxiv wrapper: {banned}"


def test_prose_no_em_dashes_or_banned_ai_tells() -> None:
    sections_text = "\n".join(
        (SECTIONS_DIR / sec).read_text(encoding="utf-8") for sec in EXPECTED_SECTIONS
    )
    assert "—" not in sections_text, "Unicode em-dash found in manuscript sections"
    assert "---" not in sections_text, "LaTeX em-dash (---) found in manuscript sections"
    low = sections_text.lower()
    for pat in BANNED_AI_TELLS:
        assert re.search(pat, low) is None, f"Banned AI-tell pattern matched: {pat}"


def test_compile_logs_zero_undefined_citations_or_refs() -> None:
    for log_name in ["paper_compile_ras.log", "paper_compile_techrxiv.log"]:
        log_path = LOGS_DIR / log_name
        assert log_path.exists(), f"Missing compile log: {log_path}"
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        # Check only the final pdflatex pass for unresolved citations/references
        last_pass = txt.split("This is pdfTeX")[-1]
        assert "Undefined control sequence" not in last_pass, f"Undefined CS in {log_name}"
        assert "LaTeX Warning: Citation" not in last_pass, f"Undefined citation in {log_name}"
        assert "LaTeX Warning: Reference" not in last_pass, f"Undefined ref in {log_name}"
        assert "There were undefined references" not in last_pass, f"Undefined refs in {log_name}"
        assert "There were undefined citations" not in last_pass, f"Undefined cites in {log_name}"
