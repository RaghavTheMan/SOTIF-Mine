"""Stage 2 retrieval package (CPU SigLIP2 visual, DuckDB SQL telemetry, and hybrid RRF)."""

from sotif_mine.retrieval.hybrid import HybridRetriever, fuse_reciprocal_rank
from sotif_mine.retrieval.sql_telemetry import SqlTelemetryRetriever
from sotif_mine.retrieval.types import (
    CanonicalClassLiteral,
    ConflictTypeLiteral,
    RetrievalHit,
    RetrievalModeLiteral,
    RRFConfig,
    SortByLiteral,
    TelemetryFilter,
)
from sotif_mine.retrieval.visual import CpuSiglipTextEncoder, TextEncoder, VisualRetriever

__all__ = [
    "CanonicalClassLiteral",
    "ConflictTypeLiteral",
    "CpuSiglipTextEncoder",
    "HybridRetriever",
    "RetrievalHit",
    "RetrievalModeLiteral",
    "RRFConfig",
    "SortByLiteral",
    "SqlTelemetryRetriever",
    "TelemetryFilter",
    "TextEncoder",
    "VisualRetriever",
    "fuse_reciprocal_rank",
]
