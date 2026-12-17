"""Environment and persistence smoke tests for Milestone 0."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import httpx
import lancedb
import pyarrow as pa
import pytest
import torch

from sotif_mine.config import (
    EVAL_DB_PATH,
    PROJECT_ROOT,
    RUNTIME_DB_PATH,
    assert_runtime_path_allowed,
    get_settings,
)


def test_python_version_311_plus() -> None:
    """Verify Python 3.11+ interpreter is active."""
    assert sys.version_info >= (3, 11)


def test_cuda_rtx_4070_available() -> None:
    """Verify CUDA is available on the NVIDIA RTX 4070 and executes a tensor op."""
    assert torch.cuda.is_available(), "CUDA must be available for Stage 1 & Stage 2 workloads"
    props = torch.cuda.get_device_properties(0)
    assert "4070" in props.name, f"Expected RTX 4070, got {props.name}"
    assert props.total_memory >= 11 * (1024**3), (
        f"Expected >= 11 GiB VRAM, got {props.total_memory}"
    )
    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    b = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    c = a @ b
    torch.cuda.synchronize()
    assert c.shape == (64, 64)


def test_duckdb_disk_roundtrip(tmp_path: Path) -> None:
    """Verify DuckDB writes and queries a real file-backed database."""
    db_path = tmp_path / "smoke.duckdb"
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE t (id INTEGER, rcs DOUBLE);")
        conn.execute("INSERT INTO t VALUES (1, -4.5), (2, 12.0);")
        rows = conn.execute("SELECT id, rcs FROM t ORDER BY id;").fetchall()
    finally:
        conn.close()
    assert rows == [(1, -4.5), (2, 12.0)]
    assert db_path.exists()


def test_lancedb_disk_roundtrip(tmp_path: Path) -> None:
    """Verify LanceDB writes and performs vector search on disk."""
    lance_path = tmp_path / "smoke.lance"
    db = lancedb.connect(str(lance_path))
    schema = pa.schema(
        [
            pa.field("frame_id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), 4)),
        ]
    )
    table = db.create_table(
        "frames",
        data=[
            {"frame_id": "f1", "vector": [1.0, 0.0, 0.0, 0.0]},
            {"frame_id": "f2", "vector": [0.0, 1.0, 0.0, 0.0]},
        ],
        schema=schema,
        mode="overwrite",
    )
    hits = table.search([0.95, 0.05, 0.0, 0.0]).limit(1).to_list()
    assert len(hits) == 1
    assert hits[0]["frame_id"] == "f1"
    assert lance_path.exists()


def test_ollama_reachable() -> None:
    """Verify local Ollama HTTP API /api/tags is reachable."""
    settings = get_settings()
    resp = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=5.0)
    assert resp.status_code == 200
    payload = resp.json()
    assert isinstance(payload.get("models"), list)


def test_runtime_eval_physical_separation() -> None:
    """Verify runtime and eval DuckDBs live in separate directories and guard blocks eval/."""
    assert RUNTIME_DB_PATH.parent != EVAL_DB_PATH.parent
    assert "runtime" in str(RUNTIME_DB_PATH)
    assert "eval" in str(EVAL_DB_PATH)
    with pytest.raises(PermissionError):
        assert_runtime_path_allowed(EVAL_DB_PATH)
    assert assert_runtime_path_allowed(RUNTIME_DB_PATH) == RUNTIME_DB_PATH.resolve()


def test_agents_md_line_limit() -> None:
    """Verify AGENTS.md exists and stays within the 120-line budget."""
    agents_path = PROJECT_ROOT / "AGENTS.md"
    assert agents_path.exists()
    lines = agents_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 120, f"AGENTS.md has {len(lines)} lines (max 120)"


def test_milestones_json_schema() -> None:
    """Verify milestones.json parses cleanly and defines M0 through M8."""
    ms_path = PROJECT_ROOT / "milestones.json"
    data = json.loads(ms_path.read_text(encoding="utf-8"))
    assert data["project"] == "SOTIF-Mine"
    assert data["classification"] == "HYBRID"
    ids = [m["id"] for m in data["milestones"]]
    assert ids == [f"M{i}" for i in range(9)]
    required = {
        "id",
        "name",
        "status",
        "prerequisites",
        "objective",
        "deliverables",
        "verification_commands",
        "acceptance_criteria",
    }
    for m in data["milestones"]:
        assert required.issubset(m.keys())
