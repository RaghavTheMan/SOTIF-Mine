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
from sotif_mine.eval.meta_analysis import inspect_trainval_meta
from sotif_mine.eval.oracle import OracleSummary, build_eval_oracle
from sotif_mine.eval.query_suite import build_benchmark_query_suite
from sotif_mine.eval.splits import build_stratified_splits
from sotif_mine.eval.spotcheck import build_oracle_spotcheck_review, validate_oracle_spotcheck

__all__ = [
    "FaithfulnessReport",
    "OracleSummary",
    "PIXEL_TOL_PX",
    "RANGE_TOL_M",
    "RCS_TOL_DBSM",
    "StructuredFieldCheck",
    "TextNumericCheck",
    "VELOCITY_TOL_MPS",
    "build_benchmark_query_suite",
    "build_eval_oracle",
    "build_oracle_spotcheck_review",
    "build_stratified_splits",
    "inspect_trainval_meta",
    "score_faithfulness",
    "summarize_faithfulness_batch",
    "validate_oracle_spotcheck",
]
