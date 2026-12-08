"""Tests for the cross-batch telemetry adjudication / fault-replay entry.

Covers the brief's invariants:
* whole-row common drift is separated from individual probes and corrected;
* the single slurry-splash probe is exactly isolated with rule evidence;
* a station rising across consecutive batches (kiln baking water loss) is
  adjudicated as a sustained trend and stays usable even under tight thresholds;
* quarantining the bad probe never rewrites the other stations' score order;
* deterministic evidence fingerprints and time/memory red lines hold at scale;
* CLI / HTTP entry points expose the same reviewable report.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from pottery_wheel_rank.cli import main as cli_main
from pottery_wheel_rank.potter_ctx_prep.contracts import PotterProfile, PrepContextRequest
from pottery_wheel_rank.server import create_pipeline, dispatch
from pottery_wheel_rank.telemetry_adjudicator import (
    SPLASH_WHEEL_ID,
    TREND_WHEEL_ID,
    AdjudicationThresholds,
    adjudicate_payload,
    generate_full_class_scenario,
    load_default_runtime,
    run_bench,
    run_fault_replay_file,
    run_fuzz,
)
from pottery_wheel_rank.telemetry_adjudicator.service import _remove_wheels_from_payload

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SCENARIO = PROJECT_ROOT / "sample_data" / "studio_full_class_faults.json"


def _run_cli_json(argv: list[str]) -> tuple[int, dict]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(argv)
    return rc, json.loads(buf.getvalue())


class TestFullClassNarrativeFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = json.loads(SAMPLE_SCENARIO.read_text(encoding="utf-8"))
        cls.runtime = load_default_runtime()
        cls.report = adjudicate_payload(cls.payload, runtime=cls.runtime)
        cls.report_dict = cls.report.to_dict()

    def test_committed_sample_cli_fault_replay_is_reviewable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "report.json"
            rc, report = _run_cli_json(
                ["fault-replay", "--input", str(SAMPLE_SCENARIO), "--output", str(out_path)]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(report["status_code"], "OK")
            self.assertTrue(out_path.exists())
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(written["audit"]["adjudication_hash"], report["audit"]["adjudication_hash"])

        self.assertEqual(self.report_dict["quarantined_count"], 1)
        isolated = self.report_dict["quarantined"][0]
        self.assertEqual(isolated["wheel_id"], SPLASH_WHEEL_ID)
        self.assertEqual(isolated["reason_code"], "PROBE_SPLASH_JUMP")
        self.assertIn("TELEMETRY_PHYSICAL_RANGE", isolated["rule_codes"])
        self.assertTrue(isolated["evidence_hash"])
        self.assertNotIn(SPLASH_WHEEL_ID, self.report.ranking_ids)

        # The kiln-drying trend wheel stays in the ranking with trend evidence.
        self.assertIn(TREND_WHEEL_ID, self.report.ranking_ids)
        trend_verdict = next(v for v in self.report.verdicts if v.wheel_id == TREND_WHEEL_ID)
        self.assertEqual(trend_verdict.verdict, "USABLE")
        self.assertIn("GRADUAL_TREND", trend_verdict.advisories)
        trend_channels = {(t["channel"], t["direction"]) for t in self.report.trends if t["wheel_id"] == TREND_WHEEL_ID}
        self.assertIn(("wheel_torque_nm", "rising"), trend_channels)
        self.assertIn(("clay_moisture_pct", "falling"), trend_channels)

        # Whole-row drift on moisture is detected and recorded with credentials.
        moisture_drift = next(d for d in self.report.row_drift if d["channel"] == "clay_moisture_pct")
        self.assertTrue(moisture_drift["detected"])
        self.assertGreater(moisture_drift["common_shift"], 1.5)
        self.assertGreater(moisture_drift["drift_z"], self.report.thresholds.row_drift_z)

        # Ranks are contiguous and scores strictly follow rank order.
        usable_dicts = self.report_dict["usable"]
        ranks = [u["rank"] for u in usable_dicts]
        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))
        scores = [u["score"] for u in usable_dicts]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # The bad probe did not rewrite sibling order (leave-out audit).
        audit = self.report.invariance_audit
        self.assertTrue(audit["checked"])
        self.assertTrue(audit["order_preserved"])

        # Aligned relevance grades give perfect offline metrics.
        self.assertEqual(self.report.evaluation["per_query"][0]["status_code"], "OK")
        self.assertAlmostEqual(self.report.evaluation["mean_ndcg_at_k"], 1.0, places=9)
        self.assertAlmostEqual(self.report.evaluation["mean_mrr"], 1.0, places=9)

        # Resource red lines for the small fixture.
        self.assertTrue(self.report.performance["redline_passed"])
        self.assertLess(self.report.performance["elapsed_seconds"], 10.0)

    def test_cli_alias_adjudicate_and_facade_file_entry(self) -> None:
        rc, report = _run_cli_json(["adjudicate", "--input", str(SAMPLE_SCENARIO)])
        self.assertEqual(rc, 0)
        self.assertEqual(report["quarantined_count"], 1)
        self.assertEqual(report["quarantined"][0]["wheel_id"], SPLASH_WHEEL_ID)

        via_file = run_fault_replay_file(SAMPLE_SCENARIO)
        self.assertEqual(via_file.audit["adjudication_hash"], self.report.audit["adjudication_hash"])

    def test_http_fault_replay_routes(self) -> None:
        store, pipeline = create_pipeline(":memory:")
        try:
            code, resp = dispatch("POST", "/api/studio/fault-replay", self.payload, pipeline)
            self.assertEqual(code, 200)
            self.assertEqual(resp["status_code"], "OK")
            self.assertEqual(resp["quarantined"][0]["wheel_id"], SPLASH_WHEEL_ID)
            self.assertTrue(resp["invariance_audit"]["order_preserved"])

            code_alias, resp_alias = dispatch("POST", "/api/studio/adjudicate", self.payload, pipeline)
            self.assertEqual(code_alias, 200)
            self.assertEqual(resp_alias["ranking"], resp["ranking"])
        finally:
            store.close()

    def test_evidence_and_adjudication_hashes_are_deterministic(self) -> None:
        second = adjudicate_payload(self.payload, runtime=self.runtime)
        self.assertEqual(second.audit["adjudication_hash"], self.report.audit["adjudication_hash"])
        first_hashes = {v.wheel_id: v.evidence_hash for v in self.report.verdicts}
        second_hashes = {v.wheel_id: v.evidence_hash for v in second.verdicts}
        self.assertEqual(first_hashes, second_hashes)
        self.assertRegex(self.report.audit["adjudication_hash"], r"^[0-9a-f]{16}$")


class TestOrderInvarianceAndBoundary(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = generate_full_class_scenario(seed=2611, station_count=12, batch_count=6)
        self.runtime = load_default_runtime()
        self.report = adjudicate_payload(self.payload, runtime=self.runtime)

    def test_exact_quarantine_set_and_usable_partition(self) -> None:
        self.assertEqual(self.report.quarantined_ids, [SPLASH_WHEEL_ID])
        self.assertEqual(len(self.report.ranking_ids), 11)
        self.assertEqual(set(self.report.ranking_ids) | set(self.report.quarantined_ids),
                         {f"W-{i:03d}" for i in range(1, 11)} | {SPLASH_WHEEL_ID, TREND_WHEEL_ID})
        for verdict in self.report.verdicts:
            self.assertIn(verdict.verdict, ("USABLE", "QUARANTINED"))

    def test_removing_bad_probe_preserves_sibling_order(self) -> None:
        reduced = _remove_wheels_from_payload(self.payload, [SPLASH_WHEEL_ID])
        reduced_report = adjudicate_payload(reduced, runtime=self.runtime, check_invariance=False)
        self.assertEqual(self.report.ranking_ids, reduced_report.ranking_ids)
        outer_scores = {u.wheel_id: u.score for u in self.report.usable}
        inner_scores = {u.wheel_id: u.score for u in reduced_report.usable}
        for wid in self.report.ranking_ids:
            # Median-center convention can shift the common correction by a tiny
            # constant; the ORDER (the brief's invariant) is exact and scores stay
            # within a tight numerical envelope.
            self.assertLess(abs(outer_scores[wid] - inner_scores[wid]), 0.05)

    def test_replacing_splash_with_clean_readings_keeps_other_order(self) -> None:
        clean = json.loads(json.dumps(self.payload))
        clean_base = {
            "max_rpm": 245.0,
            "clay_moisture_pct": 22.6,
            "clay_shrinkage_pct": 10.5,
            "wheel_torque_nm": 19.8,
            "distance_to_sink_m": 4.9,
            "historical_finish_rate": 0.85,
        }
        for batch in clean["batches"]:
            for row in batch["readings"]:
                if row.get("wheel_id") == SPLASH_WHEEL_ID:
                    row.update(clean_base)
        for row in clean["stations"]:
            if row.get("wheel_id") == SPLASH_WHEEL_ID:
                row.update(clean_base)
        clean_report = adjudicate_payload(clean, runtime=self.runtime, check_invariance=False)
        self.assertNotIn(SPLASH_WHEEL_ID, clean_report.quarantined_ids)
        faulty_sibling_order = [w for w in self.report.ranking_ids]
        clean_sibling_order = [w for w in clean_report.ranking_ids if w != SPLASH_WHEEL_ID]
        self.assertEqual(faulty_sibling_order, clean_sibling_order)

    def test_drift_correction_is_common_mode_and_cannot_reorder(self) -> None:
        """Scoring the raw (uncorrected) frozen features yields the same order."""
        from pottery_wheel_rank.clay_welford_norm import ClayNormConfig, normalize_batch
        from pottery_wheel_rank.potter_ctx_prep import prepare_station_context
        from pottery_wheel_rank.potter_ctx_prep.contracts import PrepContextRequest
        from pottery_wheel_rank.wheel_fit_ranker import score_single_station

        case = self.payload
        req = PrepContextRequest(
            request_id=case["request_id"],
            booking_epoch=case["booking_epoch"],
            booking_end_epoch=case["booking_end_epoch"],
            target_slots=case["target_slots"],
            potter=PotterProfile.from_dict(case["potter"]),
            stations=tuple(case["stations"]),
        )
        prep = prepare_station_context(req)
        usable_rows = [r for r in prep.valid_rows if r.wheel_id in self.report.ranking_ids]
        norm = normalize_batch(
            case["request_id"], usable_rows,
            reference_stats=self.runtime.reference_stats,
            config=ClayNormConfig(eps=self.runtime.norm_eps, freeze_reference_stats=True),
        )
        raw_order = sorted(
            (score_single_station(nrow, self.runtime.policy,
                                  ood_centroid=self.runtime.ood_centroid,
                                  max_mahalanobis_sq=self.runtime.max_mahalanobis_sq)
             for nrow in norm.rows),
            key=lambda c: (-c.raw_logit, c.wheel_id),
        )
        self.assertEqual([c.wheel_id for c in raw_order], self.report.ranking_ids)

    def test_tight_filter_still_keeps_the_gradual_trend_wheel(self) -> None:
        tight = AdjudicationThresholds(
            splash_z=3.0, jump_z=3.0, row_drift_z=2.0,
            trend_z=2.0, trend_monotonic_ratio=0.6, trend_target_z=6.0,
        )
        report = adjudicate_payload(self.payload, runtime=self.runtime, thresholds=tight)
        self.assertEqual(report.quarantined_ids, [SPLASH_WHEEL_ID])
        trend = next(v for v in report.verdicts if v.wheel_id == TREND_WHEEL_ID)
        self.assertEqual(trend.verdict, "USABLE")
        self.assertIn("GRADUAL_TREND", trend.advisories)

    def test_loose_statistical_filter_still_isolates_impossible_probe(self) -> None:
        loose = AdjudicationThresholds(
            splash_z=10_000.0, jump_z=10_000.0, row_drift_z=10_000.0, trend_z=10_000.0
        )
        report = adjudicate_payload(self.payload, runtime=self.runtime, thresholds=loose)
        self.assertEqual(report.quarantined_ids, [SPLASH_WHEEL_ID])
        q = report.quarantined_verdicts[0]
        self.assertIn("TELEMETRY_PHYSICAL_RANGE", q.rule_codes)
        self.assertNotIn(SPLASH_WHEEL_ID, report.ranking_ids)

    def test_no_drift_scenario_does_not_flag_row_drift(self) -> None:
        payload = generate_full_class_scenario(seed=99, station_count=12, batch_count=6, inject_drift=False)
        report = adjudicate_payload(payload, runtime=self.runtime)
        self.assertFalse(any(d["detected"] for d in report.row_drift))
        self.assertEqual(report.quarantined_ids, [SPLASH_WHEEL_ID])
        self.assertIn(TREND_WHEEL_ID, report.ranking_ids)


class TestSingleBatchAndMalformedInputs(unittest.TestCase):
    def _flat_torque_splash_payload(self) -> dict:
        stations = []
        bodies = ["kaolin_porcelain", "zisha_clay", "stoneware", "terracotta", "black_clay"]
        for i in range(9):
            stations.append({
                "wheel_id": f"W-N{i+1:02d}",
                "bay": f"bay-{i}",
                "kiln_zone": "north_bay",
                "clay_body": bodies[i % 5],
                "max_rpm": 250.0 + i * 3.0,
                "clay_moisture_pct": 22.0 + (i % 4) * 0.8,
                "clay_shrinkage_pct": 9.5 + (i % 3) * 0.5,
                "wheel_torque_nm": 19.0 + (i % 5) * 1.1,
                "distance_to_sink_m": 3.0 + (i % 4) * 0.7,
                "historical_finish_rate": 0.86 + (i % 5) * 0.01,
            })
        stations.append({
            "wheel_id": "W-TORQUE-SPLASH",
            "bay": "slurry_corner",
            "kiln_zone": "south_bay",
            "clay_body": "black_clay",
            "max_rpm": 245.0,
            "clay_moisture_pct": 22.6,
            "clay_shrinkage_pct": 10.5,
            "wheel_torque_nm": 88.4,  # slurry-splash torque jump, no history available
            "distance_to_sink_m": 4.9,
            "historical_finish_rate": 0.85,
        })
        return {
            "request_id": "flat-single-batch",
            "booking_epoch": 1765110000,
            "booking_end_epoch": 1765113600,
            "target_slots": 10,
            "potter": {
                "potter_id": "p1", "skill_tier": "intermediate", "preferred_clay": "kaolin_porcelain",
                "throw_weight_g": 1650.0, "required_rpm": 140.0, "vessel_form": "teaware",
            },
            "stations": stations,
        }

    def test_single_batch_cross_sectional_splash_is_isolated(self) -> None:
        report = adjudicate_payload(self._flat_torque_splash_payload())
        self.assertEqual(report.quarantined_ids, ["W-TORQUE-SPLASH"])
        q = report.quarantined_verdicts[0]
        self.assertEqual(q.reason_code, "PROBE_SPLASH_JUMP")
        channel = next(c for c in q.evidence["channels"] if c["channel"] == "wheel_torque_nm")
        self.assertTrue(channel["spike_flag"])
        self.assertEqual(channel["spike_basis"], "cross_sectional_robust")
        self.assertEqual(len(report.ranking_ids), 9)

    def test_hard_invalid_rows_are_quarantined_and_duplicates_recorded(self) -> None:
        payload = {
            "request_id": "malformed-batch",
            "booking_epoch": 1,
            "booking_end_epoch": 2,
            "target_slots": 3,
            "potter": {"potter_id": "p", "skill_tier": "beginner", "preferred_clay": "stoneware",
                       "throw_weight_g": 1200.0, "required_rpm": 120.0, "vessel_form": "cylinder"},
            "stations": [
                {"wheel_id": "W-OK", "clay_body": "stoneware", "max_rpm": 260.0,
                 "clay_moisture_pct": 23.0, "clay_shrinkage_pct": 10.0, "wheel_torque_nm": 21.0,
                 "distance_to_sink_m": 4.0, "historical_finish_rate": 0.9},
                {"wheel_id": "W-NAN", "clay_body": "terracotta", "max_rpm": 210.0,
                 "clay_moisture_pct": "NaN", "clay_shrinkage_pct": -4.0, "wheel_torque_nm": 15.0,
                 "distance_to_sink_m": 4.0, "historical_finish_rate": 0.75},
                {"wheel_id": "W-CLAY", "clay_body": "mystery_clay", "max_rpm": 250.0,
                 "clay_moisture_pct": 23.0, "clay_shrinkage_pct": 10.0, "wheel_torque_nm": 20.0,
                 "distance_to_sink_m": 4.0, "historical_finish_rate": 0.9},
                {"wheel_id": "W-DUP", "clay_body": "zisha_clay", "max_rpm": 250.0,
                 "clay_moisture_pct": 22.0, "clay_shrinkage_pct": 9.0, "wheel_torque_nm": 20.0,
                 "distance_to_sink_m": 4.0, "historical_finish_rate": 0.88},
                {"wheel_id": "W-DUP", "clay_body": "zisha_clay", "max_rpm": 250.0,
                 "clay_moisture_pct": 22.0, "clay_shrinkage_pct": 9.0, "wheel_torque_nm": 20.0,
                 "distance_to_sink_m": 4.0, "historical_finish_rate": 0.88},
            ],
        }
        report = adjudicate_payload(payload)
        codes = {v.wheel_id: v.reason_code for v in report.verdicts if v.verdict == "QUARANTINED"}
        self.assertEqual(codes.get("W-NAN"), "NEGATIVE_OR_NAN_TELEMETRY")
        self.assertEqual(codes.get("W-CLAY"), "UNKNOWN_CLAY_BODY")
        self.assertIn("W-OK", report.ranking_ids)
        rejection_codes = {r["reason_code"] for r in report.prep_rejections}
        self.assertIn("DUPLICATE_WHEEL_ID", rejection_codes)
        self.assertIn("NEGATIVE_OR_NAN_TELEMETRY", rejection_codes)
        self.assertIn("UNKNOWN_CLAY_BODY", rejection_codes)

    def test_empty_candidates_returns_explicit_status(self) -> None:
        report = adjudicate_payload({"request_id": "empty", "stations": []})
        self.assertEqual(report.status_code, "EMPTY_CANDIDATES")
        self.assertEqual(report.ranking_ids, [])
        self.assertEqual(report.quarantined_ids, [])
        self.assertIn("elapsed_seconds", report.performance)

    def test_invalid_potter_profile_propagates_code(self) -> None:
        payload = {
            "request_id": "bad-potter",
            "potter": {"potter_id": "p", "throw_weight_g": -5.0, "required_rpm": 120.0},
            "stations": [{"wheel_id": "W-1", "clay_body": "stoneware", "max_rpm": 260.0,
                         "clay_moisture_pct": 23.0, "clay_shrinkage_pct": 10.0,
                         "wheel_torque_nm": 21.0, "distance_to_sink_m": 4.0,
                         "historical_finish_rate": 0.9}],
        }
        report = adjudicate_payload(payload)
        self.assertEqual(report.status_code, "INVALID_THROW_WEIGHT")
        self.assertTrue(report.quarantined_verdicts)


class TestRedLinesAndFuzz(unittest.TestCase):
    def test_run_bench_gates_time_and_memory(self) -> None:
        summary = run_bench(
            stations=1200, batches=6, seed=11,
            max_elapsed_seconds=20.0, max_peak_memory_mb=512.0,
        )
        self.assertTrue(summary["ok"], msg=json.dumps(summary, ensure_ascii=False))
        self.assertTrue(summary["redline_passed"])
        self.assertLess(summary["elapsed_seconds"], 20.0)
        self.assertTrue(summary["functional_checks"]["splash_probe_quarantined"])
        self.assertTrue(summary["functional_checks"]["trend_wheel_kept_usable"])
        self.assertTrue(summary["functional_checks"]["invariance_order_preserved"])

    def test_cli_bench_command_exit_zero(self) -> None:
        rc, summary = _run_cli_json(
            ["bench", "--stations", "600", "--batches", "4",
             "--max-seconds", "30", "--max-memory-mb", "512"]
        )
        self.assertEqual(rc, 0, msg=json.dumps(summary, ensure_ascii=False))
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["mode"], "bench")

    def test_fuzz_randomized_invariants(self) -> None:
        summary = run_fuzz(cases=8, seed_base=42, stations=16, batches=6)
        self.assertTrue(summary["ok"], msg=json.dumps(summary["failures"], ensure_ascii=False))
        self.assertEqual(summary["failed"], 0)
        self.assertEqual(summary["passed"], 8)


if __name__ == "__main__":
    unittest.main()
