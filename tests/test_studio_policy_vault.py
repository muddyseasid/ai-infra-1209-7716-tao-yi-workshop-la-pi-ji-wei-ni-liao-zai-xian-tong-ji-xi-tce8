"""Unit tests for studio_policy_vault versioning, optimistic locking, and hash propagation."""

import unittest

from pottery_wheel_rank.studio_policy_vault import (
    DEFAULT_INVALIDATION_TARGETS,
    compute_policy_hash,
    ensure_seed_policy,
    get_active_policy,
    publish_studio_policy,
    verify_policy_hash_active,
)
from pottery_wheel_rank.studio_store import (
    OptimisticLockConflictError,
    StaleConfigHashError,
    StudioSQLiteStore,
)


def _base_policy(**overrides):
    data = {
        "policy_id": "studio-default",
        "temperature": 1.25,
        "ood_energy_threshold": -1.2,
        "sliding_window_size": 2,
        "diversity_penalty": 0.4,
        "clay_quota_weights": {"kaolin_porcelain": 0.5, "zisha_clay": 0.5},
        "scorer_weights": {"rpm_headroom": 0.4, "wheel_torque_nm": 0.5},
        "bias": 0.1,
        "kiln_windows": [
            {
                "window_id": "w1",
                "kiln_zone": "west_bay",
                "start_epoch": 1000,
                "end_epoch": 2000,
                "reason": "heater_swap",
            }
        ],
    }
    data.update(overrides)
    return data


class TestStudioPolicyVault(unittest.TestCase):
    def test_optimistic_lock_and_hash_invalidation(self):
        store = StudioSQLiteStore(":memory:")
        try:
            snap1 = ensure_seed_policy(store, _base_policy())
            self.assertEqual(snap1.version, 1)

            v2_payload = _base_policy(clay_quota_weights={"kaolin_porcelain": 0.3, "zisha_clay": 0.7})
            receipt2 = publish_studio_policy(store, v2_payload, expected_version=1)
            self.assertEqual(receipt2.snapshot.version, 2)
            self.assertNotEqual(receipt2.snapshot.config_hash, snap1.config_hash)
            self.assertEqual(receipt2.invalidated_targets, DEFAULT_INVALIDATION_TARGETS)

            # Stale expected_version=1 must fail instead of silently overwriting version 2.
            with self.assertRaises(OptimisticLockConflictError):
                publish_studio_policy(store, _base_policy(temperature=2.0), expected_version=1)

            current = get_active_policy(store, "studio-default")
            self.assertEqual(current.version, 2)
            self.assertEqual(current.config_hash, receipt2.snapshot.config_hash)
        finally:
            store.close()

    def test_canonical_hash_is_order_independent(self):
        p_a = _base_policy(
            clay_quota_weights={"kaolin_porcelain": 0.4, "zisha_clay": 0.6},
            scorer_weights={"rpm_headroom": 0.4, "wheel_torque_nm": 0.5},
        )
        p_b = _base_policy(
            clay_quota_weights={"zisha_clay": 0.6, "kaolin_porcelain": 0.4},
            scorer_weights={"wheel_torque_nm": 0.5, "rpm_headroom": 0.4},
        )
        self.assertEqual(compute_policy_hash(p_a), compute_policy_hash(p_b))

    def test_verify_policy_hash_active_rejects_old_hash(self):
        store = StudioSQLiteStore(":memory:")
        try:
            snap1 = ensure_seed_policy(store, _base_policy())
            publish_studio_policy(store, _base_policy(bias=0.75), expected_version=1)
            with self.assertRaises(StaleConfigHashError):
                verify_policy_hash_active(store, snap1.config_hash, "studio-default")
        finally:
            store.close()

    def test_rejects_inverted_kiln_window(self):
        store = StudioSQLiteStore(":memory:")
        try:
            bad = _base_policy(
                kiln_windows=[
                    {"window_id": "bad", "kiln_zone": "west", "start_epoch": 2000, "end_epoch": 1000}
                ]
            )
            with self.assertRaises(ValueError):
                publish_studio_policy(store, bad, expected_version=0)
        finally:
            store.close()

    def test_rejects_non_positive_temperature_and_empty_quotas(self):
        store = StudioSQLiteStore(":memory:")
        try:
            with self.assertRaises(ValueError):
                publish_studio_policy(store, _base_policy(temperature=0.0), expected_version=0)
            with self.assertRaises(ValueError):
                publish_studio_policy(store, _base_policy(clay_quota_weights={}), expected_version=0)
        finally:
            store.close()

    def test_audit_events_record_every_publication(self):
        store = StudioSQLiteStore(":memory:")
        try:
            ensure_seed_policy(store, _base_policy())
            publish_studio_policy(store, _base_policy(temperature=1.6), expected_version=1)
            events = store.list_audit_events("studio-default")
            self.assertEqual(len(events), 2)
            self.assertEqual([e["version"] for e in events], [1, 2])
            self.assertIn("wheel_fit_ranker", events[1]["invalidated_targets"])
        finally:
            store.close()
