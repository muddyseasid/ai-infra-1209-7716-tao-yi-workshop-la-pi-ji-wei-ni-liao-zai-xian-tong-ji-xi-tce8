"""Unit tests for wheel_eval_suite metrics and empty-set protections."""

import unittest

from pottery_wheel_rank.wheel_eval_suite import (
    EvalQueryCase,
    compute_ndcg_at_k,
    compute_reciprocal_rank,
    evaluate_ranking_suite,
    evaluate_single_query,
)


class TestWheelEvalSuite(unittest.TestCase):
    def test_ndcg_perfect_ordering_equals_one(self):
        ranked = ["W-1", "W-2", "W-3"]
        rel = {"W-1": 3.0, "W-2": 2.0, "W-3": 1.0}
        ndcg, status = compute_ndcg_at_k(ranked, rel, k=3)
        self.assertEqual(status, "OK")
        self.assertAlmostEqual(ndcg, 1.0, places=12)

    def test_empty_relevance_set_avoids_zero_division(self):
        ndcg, status = compute_ndcg_at_k(["W-1", "W-2"], {}, k=5)
        self.assertEqual(status, "EMPTY_RELEVANCE_SET")
        self.assertEqual(ndcg, 0.0)

        zero_rel_ndcg, status2 = compute_ndcg_at_k(["W-1", "W-2"], {"W-1": 0.0}, k=5)
        self.assertEqual(status2, "EMPTY_RELEVANCE_SET")
        self.assertEqual(zero_rel_ndcg, 0.0)

    def test_empty_candidates_returns_explicit_status(self):
        ndcg, status = compute_ndcg_at_k([], {"W-1": 2.0}, k=5)
        self.assertEqual(status, "EMPTY_CANDIDATES")
        self.assertEqual(ndcg, 0.0)
        self.assertEqual(compute_reciprocal_rank([], {"W-1": 2.0}), 0.0)

    def test_reciprocal_rank_position_three(self):
        mrr = compute_reciprocal_rank(["W-9", "W-8", "W-1"], {"W-1": 1.0})
        self.assertAlmostEqual(mrr, 1.0 / 3.0, places=12)

    def test_suite_aggregation_separates_empty_queries(self):
        cases = [
            EvalQueryCase(
                query_id="q1",
                ranked_wheel_ids=("W-1", "W-2", "W-3"),
                ranked_clay_bodies=("kaolin_porcelain", "zisha_clay", "stoneware"),
                relevance_grades={"W-1": 3.0, "W-2": 1.0},
                predicted_probs=(0.9, 0.2, 0.1),
                binary_labels=(1, 0, 0),
            ),
            EvalQueryCase(
                query_id="q2-empty-rel",
                ranked_wheel_ids=("W-4", "W-5"),
                ranked_clay_bodies=("terracotta", "black_clay"),
                relevance_grades={},
            ),
            EvalQueryCase(
                query_id="q3-empty-cand",
                ranked_wheel_ids=(),
                ranked_clay_bodies=(),
                relevance_grades={"W-1": 2.0},
            ),
        ]
        report = evaluate_ranking_suite(cases, k=3)
        self.assertEqual(report.total_queries, 3)
        self.assertEqual(report.evaluated_queries, 1)
        self.assertEqual(report.empty_relevance_queries, 1)
        self.assertEqual(report.empty_candidate_queries, 1)
        self.assertAlmostEqual(report.mean_ndcg_at_k, 1.0, places=12)
        self.assertGreater(report.mean_clay_entropy, 0.5)

    def test_empty_suite_safe_defaults(self):
        report = evaluate_ranking_suite([], k=5)
        self.assertEqual(report.total_queries, 0)
        self.assertEqual(report.mean_ndcg_at_k, 0.0)
        single = evaluate_single_query(
            EvalQueryCase("q-none", (), (), {}),
            k=5,
        )
        self.assertEqual(single.status_code, "EMPTY_CANDIDATES")
