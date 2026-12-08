"""Unit tests for kiln_service_rerank half-open intervals and policy propagation."""

import unittest

from pottery_wheel_rank.bodyclay_div_mixer.contracts import DiversifiedWheelSlot
from pottery_wheel_rank.kiln_service_rerank import (
    interval_hits_outage,
    is_epoch_in_half_open_window,
    rerank_excluding_kiln_outages,
)
from pottery_wheel_rank.studio_policy_vault import (
    KilnWindowSpec,
    StudioPolicySnapshot,
    publish_studio_policy,
)
from pottery_wheel_rank.studio_store import StaleConfigHashError, StudioSQLiteStore


def _slot(wid: str, zone: str, score: float) -> DiversifiedWheelSlot:
    return DiversifiedWheelSlot(
        wheel_id=wid,
        bay="bay",
        kiln_zone=zone,
        clay_body="stoneware",
        base_prob=score,
        diversity_adjusted_score=score,
        window_repeat_count=0,
        quota_satisfied=True,
        is_ood=False,
    )


def _policy(windows: tuple[KilnWindowSpec, ...], config_hash: str = "h1") -> StudioPolicySnapshot:
    return StudioPolicySnapshot(
        policy_id="studio-default",
        version=1,
        config_hash=config_hash,
        temperature=1.0,
        ood_energy_threshold=-1.0,
        sliding_window_size=2,
        diversity_penalty=0.4,
        clay_quota_weights={"stoneware": 1.0},
        scorer_weights={},
        bias=0.0,
        kiln_windows=windows,
    )


class TestKilnServiceRerank(unittest.TestCase):
    def test_half_open_kiln_window_boundaries(self):
        # Window [1000, 2000): 1000 is blocked, 2000 is free; adjacent [2000, 3000) does not double-count 2000.
        self.assertTrue(is_epoch_in_half_open_window(1000, 1000, 2000))
        self.assertFalse(is_epoch_in_half_open_window(2000, 1000, 2000))
        self.assertTrue(is_epoch_in_half_open_window(2000, 2000, 3000))

        win = KilnWindowSpec("w1", "west_bay", 1000, 2000)
        self.assertFalse(interval_hits_outage(500, 1000, win))
        self.assertTrue(interval_hits_outage(1000, 1500, win))
        self.assertFalse(interval_hits_outage(2000, 2500, win))

    def test_excludes_only_affected_kiln_zone(self):
        policy = _policy((KilnWindowSpec("w-west", "west_bay", 1000, 2000),))
        slots = [
            _slot("W-WEST", "west_bay", 0.95),
            _slot("W-EAST", "east_bay", 0.85),
        ]
        res = rerank_excluding_kiln_outages("req-zone", slots, 1200, 1500, policy)
        self.assertEqual([s.wheel_id for s in res.ranked_slots], ["W-EAST"])
        self.assertEqual([e.wheel_id for e in res.excluded_slots], ["W-WEST"])
        self.assertEqual(res.excluded_slots[0].reason_code, "KILN_OUTAGE_EXCLUDED")

    def test_booking_ending_at_window_start_is_allowed(self):
        policy = _policy((KilnWindowSpec("w-west", "west_bay", 2000, 3000),))
        slots = [_slot("W-WEST", "west_bay", 0.90)]
        res = rerank_excluding_kiln_outages("req-edge", slots, 1000, 2000, policy)
        self.assertEqual(len(res.ranked_slots), 1)
        self.assertEqual(len(res.excluded_slots), 0)

    def test_all_excluded_returns_explicit_status(self):
        policy = _policy((KilnWindowSpec("w-all", "*", 1000, 2000),))
        slots = [_slot("W-1", "west_bay", 0.9), _slot("W-2", "east_bay", 0.8)]
        res = rerank_excluding_kiln_outages("req-all", slots, 1100, 1200, policy)
        self.assertEqual(res.status_code, "ALL_EXCLUDED_BY_KILN_WINDOW")
        self.assertEqual(len(res.ranked_slots), 0)

    def test_config_hash_invalidation_rejects_stale_rerank(self):
        store = StudioSQLiteStore(":memory:")
        try:
            base = {
                "policy_id": "studio-default",
                "temperature": 1.0,
                "ood_energy_threshold": -1.0,
                "sliding_window_size": 2,
                "diversity_penalty": 0.4,
                "clay_quota_weights": {"stoneware": 1.0},
                "scorer_weights": {},
                "bias": 0.0,
                "kiln_windows": [],
            }
            rec1 = publish_studio_policy(store, base, expected_version=0)
            slots = [_slot("W-1", "north_bay", 0.9)]
            r1 = rerank_excluding_kiln_outages("req-k", slots, 1000, 1200, rec1.snapshot, store=store)
            r2 = rerank_excluding_kiln_outages("req-k", slots, 1000, 1200, rec1.snapshot, store=store)
            self.assertFalse(r1.cache_hit)
            self.assertTrue(r2.cache_hit)

            updated = dict(
                base,
                kiln_windows=[
                    {
                        "window_id": "north-outage",
                        "kiln_zone": "north_bay",
                        "start_epoch": 1000,
                        "end_epoch": 1500,
                        "reason": "urgent_repair",
                    }
                ],
            )
            rec2 = publish_studio_policy(store, updated, expected_version=rec1.snapshot.version)
            with self.assertRaises(StaleConfigHashError):
                rerank_excluding_kiln_outages("req-k", slots, 1000, 1200, rec1.snapshot, store=store)

            r3 = rerank_excluding_kiln_outages("req-k", slots, 1000, 1200, rec2.snapshot, store=store)
            self.assertFalse(r3.cache_hit)
            self.assertEqual(r3.status_code, "ALL_EXCLUDED_BY_KILN_WINDOW")
        finally:
            store.close()

    def test_rank_positions_are_contiguous_one_indexed(self):
        policy = _policy(())
        slots = [_slot("W-A", "north", 0.6), _slot("W-B", "north", 0.9), _slot("W-C", "north", 0.75)]
        res = rerank_excluding_kiln_outages("req-pos", slots, 100, 200, policy)
        self.assertEqual([s.rank_pos for s in res.ranked_slots], [1, 2, 3])
        self.assertEqual([s.wheel_id for s in res.ranked_slots], ["W-B", "W-C", "W-A"])
