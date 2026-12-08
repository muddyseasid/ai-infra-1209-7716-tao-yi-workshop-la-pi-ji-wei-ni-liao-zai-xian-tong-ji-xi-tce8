"""Contracts for offline wheel ranking and calibration evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalQueryCase:
    """Single ranking evaluation query with ranked wheel IDs and ground-truth relevance."""

    query_id: str
    ranked_wheel_ids: tuple[str, ...]
    ranked_clay_bodies: tuple[str, ...]
    relevance_grades: dict[str, float]
    predicted_probs: tuple[float, ...] = ()
    binary_labels: tuple[int, ...] = ()


@dataclass(frozen=True)
class QueryEvalResult:
    """Evaluation output for a single ranking query with explicit empty-set status codes."""

    query_id: str
    k: int
    ndcg_at_k: float
    mrr: float
    hit_rate_at_k: float
    clay_entropy: float
    ece: float
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "k": self.k,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "mrr": round(self.mrr, 6),
            "hit_rate_at_k": round(self.hit_rate_at_k, 6),
            "clay_entropy": round(self.clay_entropy, 6),
            "ece": round(self.ece, 6),
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregated evaluation summary across all queries."""

    k: int
    total_queries: int
    evaluated_queries: int
    empty_relevance_queries: int
    empty_candidate_queries: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_hit_rate_at_k: float
    mean_clay_entropy: float
    mean_ece: float
    per_query: tuple[QueryEvalResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "total_queries": self.total_queries,
            "evaluated_queries": self.evaluated_queries,
            "empty_relevance_queries": self.empty_relevance_queries,
            "empty_candidate_queries": self.empty_candidate_queries,
            "mean_ndcg_at_k": round(self.mean_ndcg_at_k, 6),
            "mean_mrr": round(self.mean_mrr, 6),
            "mean_hit_rate_at_k": round(self.mean_hit_rate_at_k, 6),
            "mean_clay_entropy": round(self.mean_clay_entropy, 6),
            "mean_ece": round(self.mean_ece, 6),
            "per_query": [item.to_dict() for item in self.per_query],
        }
