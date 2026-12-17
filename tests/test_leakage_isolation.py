"""Leakage-isolation tests verifying zero GT or caption data reaches runtime."""

from __future__ import annotations

import ast

import duckdb
import pytest

from sotif_mine.config import (
    EVAL_DB_PATH,
    EVAL_DIR,
    PROJECT_ROOT,
    RUNTIME_DB_PATH,
    assert_runtime_path_allowed,
)

FORBIDDEN_RUNTIME_TABLES: frozenset[str] = frozenset(
    {
        "eval_scenes",
        "gt_boxes_3d",
        "gt_boxes_2d_proj",
        "eval_conflict_oracle",
    }
)

FORBIDDEN_RUNTIME_COLUMNS: frozenset[str] = frozenset(
    {
        "description",
        "is_night",
        "is_rain",
        "split",
        "visibility_level",
        "num_lidar_pts",
        "num_radar_pts",
        "canonical_class",
        "is_exclusion_mask",
        "annotation_token",
    }
)


def test_runtime_db_contains_zero_gt_tables_or_forbidden_columns() -> None:
    """Verify sotif_runtime.duckdb schema contains zero GT tables and zero banned columns."""
    assert RUNTIME_DB_PATH.is_file(), "sotif_runtime.duckdb must exist"
    conn = duckdb.connect(str(RUNTIME_DB_PATH), read_only=True)
    try:
        tables = {row[0] for row in conn.execute("SHOW TABLES;").fetchall()}
        assert tables.isdisjoint(FORBIDDEN_RUNTIME_TABLES), (
            f"Forbidden eval/GT tables found in runtime DB: {tables & FORBIDDEN_RUNTIME_TABLES}"
        )
        for tbl in tables:
            cols = {row[0] for row in conn.execute(f"DESCRIBE {tbl};").fetchall()}
            overlap = cols & FORBIDDEN_RUNTIME_COLUMNS
            assert not overlap, f"Forbidden columns {overlap} found in runtime table {tbl}"
    finally:
        conn.close()


def test_runtime_scenes_contain_no_eval_descriptions() -> None:
    """Verify human scene descriptions from eval DB never appear in runtime scenes."""
    assert RUNTIME_DB_PATH.is_file() and EVAL_DB_PATH.is_file()
    ev_conn = duckdb.connect(str(EVAL_DB_PATH), read_only=True)
    rt_conn = duckdb.connect(str(RUNTIME_DB_PATH), read_only=True)
    try:
        descriptions = [
            row[0] for row in ev_conn.execute("SELECT description FROM eval_scenes;").fetchall()
        ]
        assert len(descriptions) >= 10
        rt_rows = rt_conn.execute("SELECT * FROM scenes_runtime;").fetchall()
        rt_blob = " ".join(str(cell) for row in rt_rows for cell in row)
        for desc in descriptions:
            assert desc not in rt_blob, f"Eval description leaked into runtime DB: {desc!r}"
    finally:
        ev_conn.close()
        rt_conn.close()


def test_assert_runtime_path_allowed_blocks_eval_variants() -> None:
    """Verify path guard blocks direct, nested, and parent-traversal paths into eval/."""
    blocked_paths = [
        EVAL_DIR,
        EVAL_DB_PATH,
        EVAL_DIR / "nested" / "oracle.json",
        RUNTIME_DB_PATH.parent / ".." / ".." / "eval" / "sotif_eval.duckdb",
    ]
    for path in blocked_paths:
        with pytest.raises(PermissionError):
            assert_runtime_path_allowed(path)

    allowed = assert_runtime_path_allowed(RUNTIME_DB_PATH)
    assert allowed == RUNTIME_DB_PATH.resolve()


def test_runtime_source_modules_never_reference_eval_db_path() -> None:
    """Verify runtime packages do not touch eval_db_path or import eval modules."""
    pkg_root = PROJECT_ROOT / "src" / "sotif_mine"
    runtime_dirs = ("indexing", "retrieval", "agent", "api")
    for sub in runtime_dirs:
        for py_file in (pkg_root / sub).rglob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            assert "eval_db_path" not in src, f"Runtime file {py_file} references eval_db_path"
            assert "sotif_eval.duckdb" not in src, f"Runtime file {py_file} references eval DB"
            assert "eval_scenes" not in src, f"Runtime file {py_file} references eval_scenes"
            assert "gt_boxes_3d" not in src, f"Runtime file {py_file} references gt_boxes_3d"
            assert "sotif_mine.eval" not in src, f"Runtime file {py_file} imports sotif_mine.eval"

    loader_src = (pkg_root / "ingest" / "loader.py").read_text(encoding="utf-8")
    tree = ast.parse(loader_src)
    runtime_fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "ingest_runtime_store"
    )
    # Exclude function docstring (first Expr(Constant(str))).
    body_nodes = runtime_fn.body[1:] if (
        runtime_fn.body
        and isinstance(runtime_fn.body[0], ast.Expr)
        and isinstance(runtime_fn.body[0].value, ast.Constant)
        and isinstance(runtime_fn.body[0].value.value, str)
    ) else runtime_fn.body

    names_and_literals: list[str] = []
    for stmt in body_nodes:
        for child in ast.walk(stmt):
            if isinstance(child, ast.Name):
                names_and_literals.append(child.id)
            elif isinstance(child, ast.Attribute):
                names_and_literals.append(child.attr)
            elif isinstance(child, ast.Constant) and isinstance(child.value, str):
                names_and_literals.append(child.value)

    assert "assert_runtime_path_allowed" in names_and_literals
    assert "eval_db_path" not in names_and_literals
    assert "description" not in names_and_literals
    assert not any("sample_annotation" in s for s in names_and_literals)
