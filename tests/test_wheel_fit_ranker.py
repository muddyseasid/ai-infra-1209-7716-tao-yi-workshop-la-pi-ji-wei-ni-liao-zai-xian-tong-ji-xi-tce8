"""Unit tests for wheel_fit_ranker numerical stability, calibration, and OOD gating."""

import math
import unittest

from pottery_wheel_rank.clay_welford_norm.contracts import NormalizedStationRow
from pottery_wheel_rank.studio_policy_vault import KilnWindowSpec, StudioPolicySnapshot
from pottery_wheel_rank.studio_store import StaleConfigHashError, StudioSQLiteStore
from pottery_wheel_rank.studio_policy_vault import publish_studio_policy
from pottery_wheel_rank.wheel_fit_ranker import (
    calibrate_temperature,
    compute_expected_calibration_error,
    rank_normalized_stations,
    score_single_station,
    shifted_logsumexp,
    shifted_softmax,
)


def _make_policy(config_hash: str = "hash-v1", temp: float = 1.25, ood_thresh: float = -1.1) -> StudioPolicySnapshot:
    return StudioPolicySnapshot(
        policy_id="studio-default",
        version=1,
        config_hash=config_hash,
        temperature=temp,
        ood_energy_threshold=ood_thresh,
        sliding_window_size=2,
        diversity_penalty=0.4,
        clay_quota_weights={"kaolin_porcelain": 0.5, "stoneware": 0.5},
        scorer_weights={
            "rpm_headroom": 0.4,
            "clay_moisture_pct": 0.3,
            "clay_shrinkage_pct": -0.2,
            "wheel_torque_nm": 0.5,
            "distance_to_sink_m": -0.15,
            "historical_finish_rate": 0.55,
        },
        bias=0.2,
        kiln_windows=(KilnWindowSpec("k1", "west_bay", 100, 200),),
    )


def _norm_row(wid: str, z: tuple[float, ...], load_ratio: float = 0.3, clay_match: bool = True) -> NormalizedStationRow:
    return NormalizedStationRow(
        wheel_id=wid,
        bay="north_bay",
        kiln_zone="north_bay",
        clay_body="kaolin_porcelain",
        raw_features=z,
        z_features=z,
        clay_match=clay_match,
        throw_load_ratio=load_ratio,
    )


class TestWheelFitRanker(unittest.TestCase):
    def test_shifted_softmax_extreme_logits(self):
        # Naive exp(500) overflows to inf and produces NaN; shifted softmax stays exact.
        extreme = [500.0, 499.0, -500.0]
        probs = shifted_softmax(extreme, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        expected_p0 = math.e / (math.e + 1.0)
        self.assertLess(abs(probs[0] - expected_p0), 1e-12)

        lse = shifted_logsumexp([500.0, 500.0], temperature=1.0)
        self.assertAlmostEqual(lse, 500.0 + math.log(2.0), places=12)

    def test_shifted_softmax_negative_extreme_logits_no_underflow_nan(self):
        probs = shifted_softmax([-800.0, -801.0, -802.0], temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertGreater(probs[0], probs[1])
        self.assertGreater(probs[1], probs[2])

    def test_temperature_calibration_and_ood_rejection(self):
        # Overconfident synthetic logits whose empirical accuracy is softer than sigmoid(z).
        logits = [-3.5, -2.8, -1.9, -1.2, -0.5, 0.6, 1.3, 2.1, 2.9, 3.8] * 3
        labels = [0, 0, 1, 0, 1, 0, 1, 1, 0, 1] * 3
        cal = calibrate_temperature(logits, labels)
        self.assertLess(cal.calibrated_ece, cal.uncalibrated_ece)
        self.assertLess(cal.calibrated_nll, cal.uncalibrated_nll)

        policy = _make_policy(temp=1.3, ood_thresh=-1.0)
        in_dist = _norm_row("W-IN", (0.5, 0.3, -0.2, 0.8, -0.4, 0.7), load_ratio=0.32)
        ood_row = _norm_row("W-OOD", (-4.2, -2.5, 3.1, -3.8, 5.2, -4.5), load_ratio=1.95, clay_match=False)

        scored_in = score_single_station(in_dist, policy)
        scored_ood = score_single_station(ood_row, policy)
        self.assertFalse(scored_in.is_ood)
        self.assertTrue(scored_ood.is_ood)
        self.assertIn("OOD_REJECTED", scored_ood.diagnostic_flags)

    def test_batch_invariance_single_vs_batch_scoring(self):
        policy = _make_policy()
        target = _norm_row("W-TARGET", (0.4, 0.2, -0.1, 0.6, -0.3, 0.5))
        other_a = _norm_row("W-A", (-1.5, 0.9, 1.2, -0.8, 1.1, -1.0))
        other_b = _norm_row("W-B", (2.1, -0.5, -1.0, 1.8, -0.9, 1.4))

        single = score_single_station(target, policy)
        batch = rank_normalized_stations("req-bi", [other_a, target, other_b], policy)
        matched = next(c for c in batch.candidates if c.wheel_id == "W-TARGET")
        self.assertAlmostEqual(single.raw_logit, matched.raw_logit, places=12)
        self.assertAlmostEqual(single.calibrated_prob, matched.calibrated_prob, places=12)
        self.assertAlmostEqual(single.free_energy, matched.free_energy, places=12)

    def test_policy_hash_invalidation_clears_stale_cache(self):
        store = StudioSQLiteStore(":memory:")
        try:
            pol1 = {
                "policy_id": "studio-default",
                "temperature": 1.2,
                "ood_energy_threshold": -1.1,
                "sliding_window_size": 2,
                "diversity_penalty": 0.4,
                "clay_quota_weights": {"kaolin_porcelain": 0.5, "stoneware": 0.5},
                "scorer_weights": {"rpm_headroom": 0.4, "wheel_torque_nm": 0.5},
                "bias": 0.1,
                "kiln_windows": [],
            }
            rec1 = publish_studio_policy(store, pol1, expected_version=0)
            row = _norm_row("W-1", (0.5, 0.2, 0.1, 0.6, -0.2, 0.7))

            first = rank_normalized_stations("req-cache", [row], rec1.snapshot, store=store)
            second = rank_normalized_stations("req-cache", [row], rec1.snapshot, store=store)
            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)

            pol2 = dict(pol1, temperature=1.8)
            rec2 = publish_studio_policy(store, pol2, expected_version=rec1.snapshot.version)
            self.assertGreaterEqual(rec2.invalidated_cache_entries, 1)

            with self.assertRaises(StaleConfigHashError):
                rank_normalized_stations("req-cache", [row], rec1.snapshot, store=store)

            third = rank_normalized_stations("req-cache", [row], rec2.snapshot, store=store)
            self.assertFalse(third.cache_hit)
            self.assertEqual(third.config_hash, rec2.snapshot.config_hash)
        finally:
            store.close()

    def test_ece_perfect_and_empty_inputs(self):
        self.assertEqual(compute_expected_calibration_error([], []), 0.0)
        perfect_ece = compute_expected_calibration_error([1.0, 0.0, 1.0, 0.0], [1, 0, 1, 0])
        self.assertAlmostEqual(perfect_ece, 0.0, places=12)
