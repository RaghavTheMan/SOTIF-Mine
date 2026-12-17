"""Isolated evaluation oracle, faithfulness scorer, splits, metrics, and plots."""

from sotif_mine.eval.faithfulness import (
    PIXEL_TOL_PX,
    RANGE_TOL_M,
    RCS_TOL_DBSM,
    VELOCITY_TOL_MPS,
    FaithfulnessReport,
    StructuredFieldCheck,
    TextNumericCheck,
    score_faithfulness,
    summarize_faithfulness_batch,
)
from sotif_mine.eval.oracle import OracleSummary, build_eval_oracle

__all__ = [
    "FaithfulnessReport",
    "OracleSummary",
    "PIXEL_TOL_PX",
    "RANGE_TOL_M",
    "RCS_TOL_DBSM",
    "StructuredFieldCheck",
    "TextNumericCheck",
    "VELOCITY_TOL_MPS",
    "build_eval_oracle",
    "score_faithfulness",
    "summarize_faithfulness_batch",
]
