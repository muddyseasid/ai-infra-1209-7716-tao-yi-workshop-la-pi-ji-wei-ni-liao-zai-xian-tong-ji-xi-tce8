"""Unit tests for potter_ctx_prep validation and feature extraction."""

import math
import unittest

from pottery_wheel_rank.potter_ctx_prep import FEATURE_ORDER, prepare_station_context


def _sample_station(wheel_id: str = "W-01", clay_body: str = "kaolin_porcelain", **overrides):
    base = {
        "wheel_id": wheel_id,
        "bay": "north_bay",
        "kiln_zone": "north_bay",
        "clay_body": clay_body,
        "max_rpm": 260.0,
        "clay_moisture_pct": 23.5,
        "clay_shrinkage_pct": 10.0,
        "wheel_torque_nm": 22.0,
        "distance_to_sink_m": 3.0,
        "historical_finish_rate": 0.90,
    }
    base.update(overrides)
    return base


class TestPotterCtxPrep(unittest.TestCase):
    def test_valid_station_feature_extraction(self):
        payload = {
            "request_id": "req-01",
            "booking_epoch": 1000,
            "booking_end_epoch": 2000,
            "target_slots": 3,
            "potter": {
                "potter_id": "p-1",
                "skill_tier": "intermediate",
                "preferred_clay": "kaolin_porcelain",
                "throw_weight_g": 1500.0,
                "required_rpm": 140.0,
            },
            "stations": [_sample_station()],
        }
        res = prepare_station_context(payload)
        self.assertEqual(res.status_code, "OK")
        self.assertEqual(len(res.valid_rows), 1)
        row = res.valid_rows[0]
        self.assertEqual(len(row.features), len(FEATURE_ORDER))
        self.assertAlmostEqual(row.features[0], 120.0)
        self.assertTrue(row.clay_match)

    def test_rejects_unknown_clay_body_and_duplicate_ids(self):
        payload = {
            "request_id": "req-02",
            "booking_epoch": 1000,
            "booking_end_epoch": 2000,
            "target_slots": 2,
            "potter": {"potter_id": "p-2", "throw_weight_g": 1000.0, "required_rpm": 120.0},
            "stations": [
                _sample_station("W-01", "kaolin_porcelain"),
                _sample_station("W-01", "stoneware"),
                _sample_station("W-02", "mystery_mud"),
            ],
        }
        res = prepare_station_context(payload)
        self.assertEqual(len(res.valid_rows), 1)
        codes = [r.reason_code for r in res.rejected]
        self.assertEqual(codes, ["DUPLICATE_WHEEL_ID", "UNKNOWN_CLAY_BODY"])

    def test_quarantines_nan_and_negative_telemetry(self):
        payload = {
            "request_id": "req-03",
            "booking_epoch": 1000,
            "booking_end_epoch": 2000,
            "target_slots": 2,
            "potter": {"potter_id": "p-3", "throw_weight_g": 1200.0, "required_rpm": 120.0},
            "stations": [
                _sample_station("W-NAN", clay_moisture_pct=float("nan")),
                _sample_station("W-NEG", wheel_torque_nm=-5.0),
                _sample_station("W-RATE", historical_finish_rate=1.25),
            ],
        }
        res = prepare_station_context(payload)
        self.assertEqual(res.status_code, "EMPTY_CANDIDATES")
        self.assertEqual(len(res.valid_rows), 0)
        self.assertEqual(len(res.rejected), 3)
        self.assertTrue(all(r.reason_code == "NEGATIVE_OR_NAN_TELEMETRY" for r in res.rejected))

    def test_rejects_invalid_potter_throw_weight(self):
        payload = {
            "request_id": "req-04",
            "booking_epoch": 1000,
            "booking_end_epoch": 2000,
            "target_slots": 2,
            "potter": {"potter_id": "p-4", "throw_weight_g": -200.0, "required_rpm": 120.0},
            "stations": [_sample_station()],
        }
        res = prepare_station_context(payload)
        self.assertEqual(res.status_code, "INVALID_THROW_WEIGHT")
        self.assertEqual(len(res.valid_rows), 0)

    def test_rejects_inverted_booking_window(self):
        payload = {
            "request_id": "req-05",
            "booking_epoch": 5000,
            "booking_end_epoch": 4000,
            "target_slots": 2,
            "potter": {"potter_id": "p-5", "throw_weight_g": 1200.0, "required_rpm": 120.0},
            "stations": [_sample_station()],
        }
        res = prepare_station_context(payload)
        self.assertEqual(res.status_code, "INVALID_BOOKING_WINDOW")

    def test_flags_heavy_throw_load_and_low_rpm_headroom(self):
        payload = {
            "request_id": "req-06",
            "booking_epoch": 1000,
            "booking_end_epoch": 2000,
            "target_slots": 2,
            "potter": {
                "potter_id": "p-6",
                "skill_tier": "beginner",
                "throw_weight_g": 9500.0,
                "required_rpm": 260.0,
            },
            "stations": [_sample_station("W-LIGHT", max_rpm=220.0, wheel_torque_nm=10.0)],
        }
        res = prepare_station_context(payload)
        flags = res.valid_rows[0].diagnostic_flags
        self.assertIn("LOW_RPM_HEADROOM", flags)
        self.assertIn("HEAVY_THROW_LOAD", flags)
        self.assertTrue(math.isfinite(res.valid_rows[0].throw_load_ratio))
