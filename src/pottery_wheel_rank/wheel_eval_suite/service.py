"""Ranking metrics (NDCG@K, MRR, HitRate, Shannon entropy, ECE) with empty-set safety."""

from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence

from pottery_wheel_rank.wheel_eval_suite.contracts import (
    EvalQueryCase,
    EvalSuiteReport,
    QueryEvalResult,
)


def _dcg(grades: Sequence[float]) -> float:
    score = 0.0
    for idx, rel in enumerate(grades):
        if rel > 0.0:
            score += ((2.0 ** rel) - 1.0) / math.log2(idx + 2.0)
    return score


def compute_ndcg_at_k(
    ranked_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int = 5,
) -> tuple[float, str]:
    """Compute NDCG@K safely, returning explicit status on empty candidates or zero ideal DCG."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not ranked_ids:
        return 0.0, "EMPTY_CANDIDATES"
    positive_grades = sorted((float(g) for g in relevance_grades.values() if float(g) > 0.0), reverse=True)
    if not positive_grades:
        return 0.0, "EMPTY_RELEVANCE_SET"

    top_k = ranked_ids[:k]
    gains = [max(0.0, float(relevance_grades.get(wid, 0.0))) for wid in top_k]
    dcg_val = _dcg(gains)
    ideal_dcg = _dcg(positive_grades[:k])
    if ideal_dcg <= 0.0:
        return 0.0, "EMPTY_RELEVANCE_SET"
    return dcg_val / ideal_dcg, "OK"


def compute_reciprocal_rank(
    ranked_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
) -> float:
    """Compute reciprocal rank of first relevant wheel station."""
    if not ranked_ids or not relevance_grades:
        return 0.0
    for idx, wid in enumerate(ranked_ids, start=1):
        if float(relevance_grades.get(wid, 0.0)) > 0.0:
            return 1.0 / idx
    return 0.0


def _sequence_entropy(items: Sequence[str]) -> float:
    if not items:
        return 0.0
    counts = Counter(items)
    total = len(items)
    return -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)


def _binary_ece(probs: Sequence[float], labels: Sequence[int], bins: int = 10) -> float:
    if not probs or len(probs) != len(labels):
        return 0.0
    total = len(probs)
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (lo <= p <= hi if b == bins - 1 else lo <= p < hi)]
        if not idx:
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(float(labels[i]) for i in idx) / len(idx)
        ece += (len(idx) / total) * abs(acc - conf)
    return ece


def evaluate_single_query(case: EvalQueryCase, k: int = 5) -> QueryEvalResult:
    """Evaluate a single query case cleanly across ranking, diversity, and calibration."""
    ndcg, status = compute_ndcg_at_k(case.ranked_wheel_ids, case.relevance_grades, k=k)
    mrr = compute_reciprocal_rank(case.ranked_wheel_ids, case.relevance_grades)
    top_k = case.ranked_wheel_ids[:k]
    hit = 1.0 if any(float(case.relevance_grades.get(wid, 0.0)) > 0.0 for wid in top_k) else 0.0
    entropy = _sequence_entropy(case.ranked_clay_bodies[:k])
    ece = _binary_ece(case.predicted_probs, case.binary_labels)
    return QueryEvalResult(
        query_id=case.query_id,
        k=k,
        ndcg_at_k=ndcg,
        mrr=mrr,
        hit_rate_at_k=hit,
        clay_entropy=entropy,
        ece=ece,
        status_code=status,
    )


def evaluate_ranking_suite(cases: Sequence[EvalQueryCase], k: int = 5) -> EvalSuiteReport:
    """Aggregate offline evaluation metrics over a suite of queries without zero-division."""
    if not cases:
        return EvalSuiteReport(
            k=k,
            total_queries=0,
            evaluated_queries=0,
            empty_relevance_queries=0,
            empty_candidate_queries=0,
            mean_ndcg_at_k=0.0,
            mean_mrr=0.0,
            mean_hit_rate_at_k=0.0,
            mean_clay_entropy=0.0,
            mean_ece=0.0,
            per_query=(),
        )

    results = [evaluate_single_query(case, k=k) for case in cases]
    valid = [r for r in results if r.status_code == "OK"]
    empty_rel = sum(1 for r in results if r.status_code == "EMPTY_RELEVANCE_SET")
    empty_cand = sum(1 for r in results if r.status_code == "EMPTY_CANDIDATES")

    denom = len(valid)
    if denom == 0:
        mean_ndcg = 0.0
        mean_mrr = 0.0
        mean_hit = 0.0
    else:
        mean_ndcg = sum(r.ndcg_at_k for r in valid) / denom
        mean_mrr = sum(r.mrr for r in valid) / denom
        mean_hit = sum(r.hit_rate_at_k for r in valid) / denom

    mean_entropy = sum(r.clay_entropy for r in results) / len(results)
    mean_ece = sum(r.ece for r in results) / len(results)
    return EvalSuiteReport(
        k=k,
        total_queries=len(results),
        evaluated_queries=denom,
        empty_relevance_queries=empty_rel,
        empty_candidate_queries=empty_cand,
        mean_ndcg_at_k=mean_ndcg,
        mean_mrr=mean_mrr,
        mean_hit_rate_at_k=mean_hit,
        mean_clay_entropy=mean_entropy,
        mean_ece=mean_ece,
        per_query=tuple(results),
    )
