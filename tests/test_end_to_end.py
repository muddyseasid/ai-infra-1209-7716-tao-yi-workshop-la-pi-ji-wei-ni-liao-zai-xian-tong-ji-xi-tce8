"""End-to-end integration tests across CLI, HTTP dispatch, sample data, and SQLite propagation."""

import json
import tempfile
import unittest
from pathlib import Path

from pottery_wheel_rank.cli import main as cli_main
from pottery_wheel_rank.pipeline import StudioRankingPipeline, load_json_file
from pottery_wheel_rank.server import create_pipeline, dispatch
from pottery_wheel_rank.studio_store import StudioSQLiteStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestEndToEndPotteryWheelRank(unittest.TestCase):
    def test_normal_sample_pipeline_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = StudioSQLiteStore(Path(tmpdir) / "e2e.sqlite")
            try:
                pipeline = StudioRankingPipeline(
                    store=store,
                    policy_config=load_json_file(PROJECT_ROOT / "configs" / "studio_policy.json"),
                    seed_config=load_json_file(PROJECT_ROOT / "configs" / "studio_seed.json"),
                )
                sample = load_json_file(PROJECT_ROOT / "sample_data" / "studio_normal_batch.json")
                result = pipeline.run_ranking_cycle(sample, persist=True)

                self.assertEqual(result["prep"]["status_code"], "OK")
                self.assertEqual(result["ranker"]["status_code"], "OK")
                self.assertTrue(result["diversity"]["quota_allocation"]["conserved"])
                self.assertEqual(result["rerank"]["status_code"], "OK")
                self.assertGreater(len(result["rerank"]["ranked_slots"]), 0)
                self.assertIsNotNone(result["ledger_receipt"])
                self.assertEqual(result["eval"]["evaluated_queries"], 1)
            finally:
                store.close()

    def test_policy_shift_propagates_and_invalidates_downstream(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = StudioSQLiteStore(Path(tmpdir) / "shift.sqlite")
            try:
                pipeline = StudioRankingPipeline(
                    store=store,
                    policy_config=load_json_file(PROJECT_ROOT / "configs" / "studio_policy.json"),
                    seed_config=load_json_file(PROJECT_ROOT / "configs" / "studio_seed.json"),
                )
                normal = load_json_file(PROJECT_ROOT / "sample_data" / "studio_normal_batch.json")
                shift = load_json_file(PROJECT_ROOT / "sample_data" / "studio_policy_shift.json")

                before = pipeline.run_ranking_cycle(normal, persist=True)
                pub = pipeline.publish_policy(shift)
                after = pipeline.run_ranking_cycle(normal, persist=True)

                self.assertNotEqual(before["policy"]["config_hash"], after["policy"]["config_hash"])
                self.assertEqual(pub["snapshot"]["version"], 2)
                self.assertGreaterEqual(pub["invalidated_cache_entries"], 2)
                # North bay outage in studio_policy_shift excludes W-01, W-03, W-06.
                excluded_ids = {item["wheel_id"] for item in after["rerank"]["excluded_slots"]}
                self.assertTrue({"W-01", "W-03", "W-06"}.issubset(excluded_ids))
            finally:
                store.close()

    def test_degraded_sample_handles_nan_ood_kiln_and_empty_relevance(self):
        store = StudioSQLiteStore(":memory:")
        try:
            pipeline = StudioRankingPipeline(
                store=store,
                policy_config=load_json_file(PROJECT_ROOT / "configs" / "studio_policy.json"),
                seed_config=load_json_file(PROJECT_ROOT / "configs" / "studio_seed.json"),
            )
            degraded = load_json_file(PROJECT_ROOT / "sample_data" / "studio_degraded_batch.json")
            out = pipeline.run_ranking_cycle(degraded, persist=True, freeze_norm_stats=False)

            self.assertEqual(out["prep"]["rejected"][0]["wheel_id"], "W-BAD-NAN")
            self.assertIn("clay_shrinkage_pct", out["norm"]["stats"]["zero_variance_features"])
            self.assertIn("W-OOD-MINI", out["ranker"]["ood_rejected_ids"])
            excluded_ids = [e["wheel_id"] for e in out["rerank"]["excluded_slots"]]
            self.assertIn("W-WEST-BLOCKED", excluded_ids)
            self.assertEqual(out["eval"]["per_query"][0]["status_code"], "EMPTY_RELEVANCE_SET")
        finally:
            store.close()

    def test_http_dispatch_routes_and_optimistic_lock_conflict(self):
        store, pipeline = create_pipeline(":memory:")
        try:
            code, health = dispatch("GET", "/healthz", None, pipeline)
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = dispatch("GET", "/routes", None, pipeline)
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 8)

            normal = load_json_file(PROJECT_ROOT / "sample_data" / "studio_normal_batch.json")
            code, rerank_resp = dispatch("POST", "/api/studio/rerank-kiln", normal, pipeline)
            self.assertEqual(code, 200)
            self.assertEqual(rerank_resp["status_code"], "OK")

            shift = load_json_file(PROJECT_ROOT / "sample_data" / "studio_policy_shift.json")
            code, _ = dispatch("POST", "/api/studio/policy/publish", shift, pipeline)
            self.assertEqual(code, 200)
            # Re-sending expected_version=1 must return HTTP 409 CONFLICT.
            code, conflict = dispatch("POST", "/api/studio/policy/publish", shift, pipeline)
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error"], "OPTIMISTIC_LOCK_CONFLICT")
        finally:
            store.close()

    def test_cli_demo_and_degraded_commands(self):
        self.assertEqual(cli_main(["demo"]), 0)
        self.assertEqual(cli_main(["degraded"]), 0)

    def test_cli_export_ledger_creates_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "cli.sqlite"
            export_file = Path(tmpdir) / "out.json"
            sample_file = PROJECT_ROOT / "sample_data" / "studio_normal_batch.json"
            self.assertEqual(cli_main(["--db", str(db_file), "rank", "--input", str(sample_file)]), 0)
            self.assertEqual(cli_main(["--db", str(db_file), "export-ledger", "--output", str(export_file)]), 0)
            data = json.loads(export_file.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["total_runs"], 1)
