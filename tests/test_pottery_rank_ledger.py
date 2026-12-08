"""Unit tests for pottery_rank_ledger persistence, hash checks, and readonly fallback."""

import json
import tempfile
import unittest
from pathlib import Path

from pottery_wheel_rank.bodyclay_div_mixer import apportion_clay_quotas
from pottery_wheel_rank.kiln_service_rerank.contracts import (
    ExcludedWheelRecord,
    KilnRerankResult,
    RerankedWheelSlot,
)
from pottery_wheel_rank.pottery_rank_ledger import (
    export_ledger_snapshot,
    persist_ranking_receipt,
    summarize_ledger_history,
)
from pottery_wheel_rank.studio_policy_vault import ensure_seed_policy, publish_studio_policy
from pottery_wheel_rank.studio_store import StaleConfigHashError, StudioSQLiteStore


def _base_policy():
    return {
        "policy_id": "studio-default",
        "temperature": 1.2,
        "ood_energy_threshold": -1.1,
        "sliding_window_size": 2,
        "diversity_penalty": 0.4,
        "clay_quota_weights": {"kaolin_porcelain": 0.5, "zisha_clay": 0.5},
        "scorer_weights": {"rpm_headroom": 0.4},
        "bias": 0.1,
        "kiln_windows": [],
    }


def _rerank_result(config_hash: str, version: int, req_id: str = "req-1") -> KilnRerankResult:
    return KilnRerankResult(
        request_id=req_id,
        booking_epoch=1000,
        booking_end_epoch=2000,
        config_hash=config_hash,
        policy_version=version,
        ranked_slots=(
            RerankedWheelSlot(1, "W-01", "north", "north_bay", "kaolin_porcelain", 0.91, 0.88),
        ),
        excluded_slots=(
            ExcludedWheelRecord("W-02", "west_bay", "kw-1", "KILN_OUTAGE_EXCLUDED", 1000, 2000),
        ),
        status_code="OK",
    )


class TestPotteryRankLedger(unittest.TestCase):
    def test_persist_and_idempotent_replay(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = StudioSQLiteStore(Path(tmpdir) / "studio.sqlite")
            try:
                snap = ensure_seed_policy(store, _base_policy())
                rerank = _rerank_result(snap.config_hash, snap.version)
                quota = apportion_clay_quotas(2, snap.clay_quota_weights)

                r1 = persist_ranking_receipt(store, rerank, quota)
                r2 = persist_ranking_receipt(store, rerank, quota)
                self.assertFalse(r1.idempotent_replay)
                self.assertTrue(r2.idempotent_replay)
                self.assertEqual(r1.run_id, r2.run_id)
                self.assertFalse(r1.degraded_mode)
            finally:
                store.close()

    def test_rejects_persisting_superseded_config_hash(self):
        store = StudioSQLiteStore(":memory:")
        try:
            snap1 = ensure_seed_policy(store, _base_policy())
            stale_rerank = _rerank_result(snap1.config_hash, snap1.version)
            publish_studio_policy(store, dict(_base_policy(), temperature=1.9), expected_version=1)

            with self.assertRaises(StaleConfigHashError):
                persist_ranking_receipt(store, stale_rerank)
        finally:
            store.close()

    def test_atomic_json_export_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = StudioSQLiteStore(Path(tmpdir) / "studio.sqlite")
            try:
                snap = ensure_seed_policy(store, _base_policy())
                persist_ranking_receipt(store, _rerank_result(snap.config_hash, snap.version))
                export_path = Path(tmpdir) / "exports" / "ledger.json"
                receipt = export_ledger_snapshot(store, export_path)
                self.assertTrue(receipt.ok)
                self.assertEqual(receipt.exported_entries, 1)
                data = json.loads(export_path.read_text(encoding="utf-8"))
                self.assertEqual(data["summary"]["total_runs"], 1)
                self.assertEqual(data["entries"][0]["ranked"][0]["wheel_id"], "W-01")
            finally:
                store.close()

    def test_non_writable_path_degraded_fallback(self):
        # Use a regular file as the parent path so mkdir/open fails reliably even under root in Docker.
        with tempfile.TemporaryDirectory() as tmpdir:
            blocker_file = Path(tmpdir) / "blocker"
            blocker_file.write_text("regular-file", encoding="utf-8")

            store = StudioSQLiteStore(blocker_file / "nested.sqlite")
            try:
                self.assertTrue(store.degraded_mode)
                self.assertIsNotNone(store.fallback_reason)
                self.assertIn("STORE_READONLY_FALLBACK", store.fallback_reason)

                snap = ensure_seed_policy(store, _base_policy())
                receipt = persist_ranking_receipt(store, _rerank_result(snap.config_hash, snap.version))
                self.assertTrue(receipt.degraded_mode)

                export_receipt = export_ledger_snapshot(store, blocker_file / "export.json")
                self.assertFalse(export_receipt.ok)
                self.assertEqual(export_receipt.reason_code, "EXPORT_PATH_NOT_WRITABLE")
            finally:
                store.close()

    def test_summarize_ledger_history_counts(self):
        store = StudioSQLiteStore(":memory:")
        try:
            snap = ensure_seed_policy(store, _base_policy())
            persist_ranking_receipt(store, _rerank_result(snap.config_hash, snap.version, req_id="req-a"))
            persist_ranking_receipt(store, _rerank_result(snap.config_hash, snap.version, req_id="req-b"))
            summary = summarize_ledger_history(store)
            self.assertEqual(summary.total_runs, 2)
            self.assertEqual(summary.total_ranked_slots, 2)
            self.assertEqual(summary.total_kiln_excluded, 2)
            self.assertEqual(summary.distinct_config_hashes, (snap.config_hash,))
        finally:
            store.close()

    def test_rejects_non_conserved_quota_allocation(self):
        from pottery_wheel_rank.bodyclay_div_mixer.contracts import ClayQuotaAllocation

        store = StudioSQLiteStore(":memory:")
        try:
            snap = ensure_seed_policy(store, _base_policy())
            bad_quota = ClayQuotaAllocation(total_slots=5, quotas={"kaolin_porcelain": 2}, remainders={}, conserved=False)
            with self.assertRaises(ValueError):
                persist_ranking_receipt(store, _rerank_result(snap.config_hash, snap.version), quota_allocation=bad_quota)
        finally:
            store.close()
