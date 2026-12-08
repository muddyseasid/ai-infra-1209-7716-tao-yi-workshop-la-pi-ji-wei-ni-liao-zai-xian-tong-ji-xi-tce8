"""Unit tests for clay_welford_norm stability and batch invariance."""

import math
import unittest

from pottery_wheel_rank.clay_welford_norm import (
    ClayNormConfig,
    fit_welford_stats,
    normalize_batch,
    normalize_single_row,
    stats_from_seed,
)
from pottery_wheel_rank.potter_ctx_prep import FEATURE_ORDER, StationFeatureRow


def _row(wid: str, vals: tuple[float, ...]) -> StationFeatureRow:
    return StationFeatureRow(
        wheel_id=wid,
        bay="bay-a",
        kiln_zone="north_bay",
        clay_body="stoneware",
        features=vals,
        clay_match=True,
        throw_load_ratio=0.35,
    )


class TestClayWelfordNorm(unittest.TestCase):
    def test_high_offset_and_zero_variance_stability(self):
        # Naive E[x^2] - E[x]^2 with 1e8 offset loses precision or goes negative; Welford stays exact.
        offset = 1e8
        deltas = [0.1, 0.2, 0.3, 0.4, 0.5]
        rows = [_row(f"W-{i}", (offset + d, 20.0, 10.0, 15.0, 4.0, 0.85)) for i, d in enumerate(deltas)]

        stats = fit_welford_stats(rows, FEATURE_ORDER, ClayNormConfig(eps=1e-8))
        expected_var = sum((d - 0.3) ** 2 for d in deltas) / len(deltas)
        self.assertAlmostEqual(stats.means[0], offset + 0.3, places=6)
        self.assertAlmostEqual(stats.variances[0], expected_var, places=9)
        self.assertEqual(stats.variances[1], 0.0)
        self.assertIn("clay_moisture_pct", stats.zero_variance_features)

        batch = normalize_batch("req-offset", rows, config=ClayNormConfig(eps=1e-8, freeze_reference_stats=False))
        for r in batch.rows:
            self.assertTrue(all(math.isfinite(z) for z in r.z_features))
            self.assertEqual(r.z_features[1], 0.0)
            self.assertIn("ZERO_VARIANCE_FEATURE", r.diagnostic_flags)

    def test_zero_variance_eps_inside_sqrt_prevents_div_zero(self):
        rows = [_row("W-1", (10.0, 22.0, 9.0, 18.0, 3.0, 0.8)) for _ in range(3)]
        batch = normalize_batch("req-const", rows, config=ClayNormConfig(eps=1e-8, freeze_reference_stats=False))
        for r in batch.rows:
            self.assertEqual(r.z_features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_batch_invariance_single_vs_batch(self):
        seed = {
            "rpm_headroom": {"mean": 115.0, "std": 30.0},
            "clay_moisture_pct": {"mean": 23.0, "std": 2.5},
            "clay_shrinkage_pct": {"mean": 10.0, "std": 1.5},
            "wheel_torque_nm": {"mean": 20.0, "std": 4.0},
            "distance_to_sink_m": {"mean": 4.5, "std": 2.0},
            "historical_finish_rate": {"mean": 0.85, "std": 0.08},
        }
        ref = stats_from_seed(seed)
        cfg = ClayNormConfig(eps=1e-8, freeze_reference_stats=True)

        target = _row("W-TARGET", (130.0, 24.5, 11.0, 22.0, 3.2, 0.91))
        distractor_a = _row("W-A", (50.0, 18.0, 6.0, 12.0, 10.0, 0.55))
        distractor_b = _row("W-B", (220.0, 30.0, 15.0, 31.0, 1.0, 0.99))

        single_out = normalize_single_row(target, ref, cfg)
        batch_out = normalize_batch("req-bi", [distractor_a, target, distractor_b], reference_stats=ref, config=cfg)

        for z_s, z_b in zip(single_out.z_features, batch_out.rows[1].z_features):
            self.assertAlmostEqual(z_s, z_b, places=12)

    def test_matches_high_precision_decimal_reference(self):
        rows = [
            _row("W-1", (100.0, 21.0, 8.5, 18.0, 4.0, 0.82)),
            _row("W-2", (140.0, 25.0, 11.5, 22.0, 6.0, 0.90)),
            _row("W-3", (120.0, 23.0, 9.5, 20.0, 5.0, 0.86)),
        ]
        stats = fit_welford_stats(rows)
        col0 = [r.features[0] for r in rows]
        mean0 = sum(col0) / len(col0)
        var0 = sum((v - mean0) ** 2 for v in col0) / len(col0)
        self.assertLess(abs(stats.means[0] - mean0), 1e-12)
        self.assertLess(abs(stats.variances[0] - var0), 1e-12)

    def test_empty_batch_returns_explicit_empty_status(self):
        res = normalize_batch("req-empty", [])
        self.assertEqual(res.status_code, "EMPTY_CANDIDATES")
        self.assertEqual(len(res.rows), 0)

    def test_dimension_mismatch_raises_value_error(self):
        bad_row = _row("W-BAD", (1.0, 2.0))
        with self.assertRaises(ValueError):
            fit_welford_stats([bad_row])
