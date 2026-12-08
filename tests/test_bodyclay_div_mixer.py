"""Unit tests for bodyclay_div_mixer quota conservation and clay diversification."""

import unittest

from pottery_wheel_rank.bodyclay_div_mixer import (
    apportion_clay_quotas,
    compute_shannon_clay_entropy,
    diversify_wheel_slots,
)
from pottery_wheel_rank.wheel_fit_ranker.contracts import ScoredWheelCandidate


def _cand(wid: str, clay: str, prob: float, is_ood: bool = False) -> ScoredWheelCandidate:
    return ScoredWheelCandidate(
        wheel_id=wid,
        bay="bay",
        kiln_zone="north_bay",
        clay_body=clay,
        raw_logit=prob * 2.0,
        calibrated_prob=prob,
        batch_softmax_weight=0.2,
        free_energy=-2.0,
        mahalanobis_sq=1.0,
        is_ood=is_ood,
    )


class TestBodyclayDivMixer(unittest.TestCase):
    def test_largest_remainder_quota_conservation(self):
        # Naive rounding of [0.333, 0.333, 0.334] * 10 gives [3, 3, 3] = 9 != 10.
        weights = {"kaolin_porcelain": 1.0, "zisha_clay": 1.0, "stoneware": 1.0}
        alloc = apportion_clay_quotas(10, weights)
        self.assertTrue(alloc.conserved)
        self.assertEqual(sum(alloc.quotas.values()), 10)
        self.assertEqual(sorted(alloc.quotas.values()), [3, 3, 4])

    def test_largest_remainder_uneven_weights_conservation(self):
        weights = {
            "kaolin_porcelain": 0.31,
            "zisha_clay": 0.27,
            "stoneware": 0.19,
            "terracotta": 0.13,
            "black_clay": 0.10,
        }
        for n in (1, 3, 7, 11, 17):
            alloc = apportion_clay_quotas(n, weights)
            self.assertTrue(alloc.conserved)
            self.assertEqual(sum(alloc.quotas.values()), n)

    def test_diversification_breaks_consecutive_same_clay_runs(self):
        candidates = [
            _cand("W-1", "kaolin_porcelain", 0.95),
            _cand("W-2", "kaolin_porcelain", 0.94),
            _cand("W-3", "kaolin_porcelain", 0.93),
            _cand("W-4", "zisha_clay", 0.88),
            _cand("W-5", "stoneware", 0.85),
            _cand("W-6", "terracotta", 0.80),
        ]
        weights = {
            "kaolin_porcelain": 0.34,
            "zisha_clay": 0.22,
            "stoneware": 0.22,
            "terracotta": 0.22,
        }
        res = diversify_wheel_slots("req-div", candidates, weights, target_slots=4, sliding_window_size=2)
        self.assertEqual(res.status_code, "OK")
        self.assertEqual(len(res.slots), 4)
        self.assertEqual(res.consecutive_same_clay_pairs, 0)
        self.assertGreater(res.clay_entropy, 1.0)

    def test_excludes_ood_candidates_before_mixing(self):
        candidates = [
            _cand("W-OOD", "kaolin_porcelain", 0.10, is_ood=True),
            _cand("W-OK1", "zisha_clay", 0.85, is_ood=False),
            _cand("W-OK2", "stoneware", 0.80, is_ood=False),
        ]
        res = diversify_wheel_slots("req-ood", candidates, {"zisha_clay": 0.5, "stoneware": 0.5}, target_slots=3)
        self.assertEqual(res.excluded_ood_ids, ("W-OOD",))
        self.assertEqual([s.wheel_id for s in res.slots], ["W-OK1", "W-OK2"])

    def test_all_ood_returns_explicit_status(self):
        candidates = [_cand("W-OOD", "kaolin_porcelain", 0.1, is_ood=True)]
        res = diversify_wheel_slots("req-all-ood", candidates, {"kaolin_porcelain": 1.0}, target_slots=2)
        self.assertEqual(res.status_code, "ALL_OOD_REJECTED")
        self.assertEqual(len(res.slots), 0)

    def test_shannon_entropy_single_vs_uniform(self):
        self.assertAlmostEqual(compute_shannon_clay_entropy(["stoneware", "stoneware"]), 0.0)
        uniform = compute_shannon_clay_entropy(["kaolin_porcelain", "zisha_clay", "stoneware", "terracotta"])
        self.assertGreater(uniform, 1.38)
