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
from sotif_mine.eval.metrics import (
    ADMISSIBLE_BY_CONFLICT_TYPE,
    CANONICAL_ORACLE_LABELS,
    aggregate_retrieval_metrics,
    bootstrap_ci,
    compute_abstention_metrics,
    compute_attribution_metrics,
    compute_faithfulness_metrics,
    compute_latency_metrics,
    compute_query_retrieval_metrics,
    is_label_physically_admissible,
    paired_bootstrap_delta,
)
from sotif_mine.eval.oracle import OracleSummary, build_eval_oracle
from sotif_mine.eval.plots import generate_eval_plots
from sotif_mine.eval.query_suite import build_benchmark_query_suite
from sotif_mine.eval.runner import (
    ALL_SYSTEMS,
    DeterministicConflictRuleConfig,
    EvalConfig,
    EvalRunParams,
    FaithfulnessTolConfig,
    VlmEvalConfig,
    compute_file_sha256,
    deterministic_conflict_rule,
    load_eval_config,
    run_eval,
    sample_balanced_conflicts,
)
from sotif_mine.eval.splits import build_stratified_splits
from sotif_mine.eval.spotcheck import build_oracle_spotcheck_review, validate_oracle_spotcheck

__all__ = [
    "ADMISSIBLE_BY_CONFLICT_TYPE",
    "ALL_SYSTEMS",
    "CANONICAL_ORACLE_LABELS",
    "DeterministicConflictRuleConfig",
    "EvalConfig",
    "EvalRunParams",
    "FaithfulnessReport",
    "FaithfulnessTolConfig",
    "OracleSummary",
    "PIXEL_TOL_PX",
    "RANGE_TOL_M",
    "RCS_TOL_DBSM",
    "StructuredFieldCheck",
    "TextNumericCheck",
    "VELOCITY_TOL_MPS",
    "VlmEvalConfig",
    "aggregate_retrieval_metrics",
    "bootstrap_ci",
    "build_benchmark_query_suite",
    "build_eval_oracle",
    "build_oracle_spotcheck_review",
    "build_stratified_splits",
    "compute_abstention_metrics",
    "compute_attribution_metrics",
    "compute_faithfulness_metrics",
    "compute_file_sha256",
    "compute_latency_metrics",
    "compute_query_retrieval_metrics",
    "deterministic_conflict_rule",
    "generate_eval_plots",
    "inspect_trainval_meta",
    "is_label_physically_admissible",
    "load_eval_config",
    "paired_bootstrap_delta",
    "run_eval",
    "sample_balanced_conflicts",
    "score_faithfulness",
    "summarize_faithfulness_batch",
    "validate_oracle_spotcheck",
]
