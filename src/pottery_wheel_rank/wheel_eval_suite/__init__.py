"""Offline wheel ranking evaluation metrics with safe empty-set semantics."""

from pottery_wheel_rank.wheel_eval_suite.contracts import (
    EvalQueryCase,
    EvalSuiteReport,
    QueryEvalResult,
)
from pottery_wheel_rank.wheel_eval_suite.service import (
    compute_ndcg_at_k,
    compute_reciprocal_rank,
    evaluate_ranking_suite,
    evaluate_single_query,
)

__all__ = [
    "EvalQueryCase",
    "EvalSuiteReport",
    "QueryEvalResult",
    "compute_ndcg_at_k",
    "compute_reciprocal_rank",
    "evaluate_ranking_suite",
    "evaluate_single_query",
]
