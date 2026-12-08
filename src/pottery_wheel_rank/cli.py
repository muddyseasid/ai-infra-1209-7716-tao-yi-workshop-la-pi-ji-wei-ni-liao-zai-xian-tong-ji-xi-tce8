"""Command-line interface for pottery_wheel_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from pottery_wheel_rank.pipeline import StudioRankingPipeline, load_json_file
from pottery_wheel_rank.studio_store import StudioSQLiteStore
from pottery_wheel_rank.telemetry_adjudicator import (
    AdjudicationThresholds,
    run_bench,
    run_fault_replay_file,
    run_fuzz,
)


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _build_pipeline(
    db_path: str,
    policy_path: str | None = None,
    seed_path: str | None = None,
) -> tuple[StudioSQLiteStore, StudioRankingPipeline]:
    root = _default_root()
    pol_file = Path(policy_path) if policy_path else root / "configs" / "studio_policy.json"
    seed_file = Path(seed_path) if seed_path else root / "configs" / "studio_seed.json"
    store = StudioSQLiteStore(db_path)
    pipeline = StudioRankingPipeline(
        store=store,
        policy_config=load_json_file(pol_file),
        seed_config=load_json_file(seed_file),
    )
    return store, pipeline


def run_demo_command(pipeline: StudioRankingPipeline) -> dict[str, Any]:
    root = _default_root()
    normal_payload = load_json_file(root / "sample_data" / "studio_normal_batch.json")
    shift_payload = load_json_file(root / "sample_data" / "studio_policy_shift.json")

    before = pipeline.run_ranking_cycle(normal_payload, persist=True)
    shift_payload["expected_version"] = int(before["policy"]["version"])
    publish_receipt = pipeline.publish_policy(shift_payload)
    after = pipeline.run_ranking_cycle(normal_payload, persist=True)
    return {
        "mode": "demo",
        "before_policy_hash": before["policy"]["config_hash"],
        "before_ranked_wheels": [s["wheel_id"] for s in before["rerank"]["ranked_slots"]],
        "publish_receipt": publish_receipt,
        "after_policy_hash": after["policy"]["config_hash"],
        "after_ranked_wheels": [s["wheel_id"] for s in after["rerank"]["ranked_slots"]],
        "after_kiln_excluded": after["rerank"]["excluded_slots"],
        "ledger_summary": pipeline.ledger_summary(),
    }


def run_degraded_command(policy_path: str | None = None, seed_path: str | None = None) -> dict[str, Any]:
    root = _default_root()
    degraded_payload = load_json_file(root / "sample_data" / "studio_degraded_batch.json")

    with tempfile.TemporaryDirectory() as tmpdir:
        blocker_file = Path(tmpdir) / "readonly_blocker"
        blocker_file.write_text("file-blocking-dir", encoding="utf-8")
        unwritable_db = blocker_file / "nested.sqlite"
        store, pipeline = _build_pipeline(str(unwritable_db), policy_path=policy_path, seed_path=seed_path)
        try:
            result = pipeline.run_ranking_cycle(
                degraded_payload,
                persist=True,
                freeze_norm_stats=False,
            )
            export_res = pipeline.export_ledger(blocker_file / "ledger_export.json")
        finally:
            store.close()

    return {
        "mode": "degraded",
        "store_degraded_mode": store.degraded_mode,
        "store_fallback_reason": store.fallback_reason,
        "rejected_stations": result["prep"]["rejected"],
        "zero_variance_features": result["norm"]["stats"]["zero_variance_features"],
        "ood_rejected_ids": result["ranker"]["ood_rejected_ids"],
        "kiln_excluded": result["rerank"]["excluded_slots"],
        "eval_status": result["eval"]["per_query"][0]["status_code"],
        "export_fallback": export_res,
    }


def run_fault_replay_command(args: argparse.Namespace) -> dict[str, Any]:
    """Adjudicate a full-class batch file: usable vs isolated, scores and ranks."""
    thresholds = AdjudicationThresholds()
    if args.max_seconds is not None:
        thresholds = replace_threshold(thresholds, max_elapsed_seconds=float(args.max_seconds))
    if args.max_memory_mb is not None:
        thresholds = replace_threshold(thresholds, max_peak_memory_mb=float(args.max_memory_mb))

    report = run_fault_replay_file(
        args.input,
        policy_path=args.policy,
        seed_path=args.seed,
        thresholds=thresholds,
        check_invariance=not args.no_invariance_check,
    )
    output = report.to_dict()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def replace_threshold(thresholds: AdjudicationThresholds, **overrides: Any) -> AdjudicationThresholds:
    """Return a copy of thresholds with selected redline fields overridden."""
    from dataclasses import replace

    return replace(thresholds, **overrides)


def run_bench_command(args: argparse.Namespace) -> dict[str, Any]:
    return run_bench(
        stations=int(args.stations),
        batches=int(args.batches),
        seed=int(args.seed),
        max_elapsed_seconds=float(args.max_seconds),
        max_peak_memory_mb=float(args.max_memory_mb),
        inject_faults=not args.no_faults,
    )


def run_fuzz_command(args: argparse.Namespace) -> dict[str, Any]:
    return run_fuzz(
        cases=int(args.cases),
        seed_base=int(args.seed),
        stations=int(args.stations),
        batches=int(args.batches),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pottery studio wheel-station ranking CLI")
    parser.add_argument("--db", default=os.environ.get("POTTERY_STUDIO_DB_PATH", ":memory:"))
    parser.add_argument("--policy", default=os.environ.get("POTTERY_POLICY_PATH"))
    parser.add_argument("--seed", default=os.environ.get("POTTERY_SEED_PATH"))

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run normal studio ranking and policy version propagation demo")
    sub.add_parser("degraded", help="Run degraded telemetry, OOD, zero-variance, and readonly fallback demo")

    rank_p = sub.add_parser("rank", help="Rank a request JSON file")
    rank_p.add_argument("--input", required=True)

    run_p = sub.add_parser("run", help="Alias of rank: run the full ranking cycle on a request JSON file")
    run_p.add_argument("--input", required=True)

    replay_p = sub.add_parser(
        "fault-replay",
        aliases=["adjudicate", "batch-replay"],
        help="Adjudicate same-batch telemetry: usable/isolated verdicts, scores, ranks, evidence and redlines",
    )
    replay_p.add_argument("--input", required=True, help="Scenario JSON (batches/history or a single stations batch)")
    replay_p.add_argument("--output", default=None, help="Optionally write the full reviewable report JSON to this path")
    replay_p.add_argument("--no-invariance-check", action="store_true", help="Skip the leave-quarantined-out order audit")
    replay_p.add_argument("--max-seconds", type=float, default=None, help="Override elapsed-time red line (seconds)")
    replay_p.add_argument("--max-memory-mb", type=float, default=None, help="Override peak-memory red line (MB)")

    bench_p = sub.add_parser("bench", help="Generate a large full-class batch and gate elapsed/memory red lines")
    bench_p.add_argument("--stations", type=int, default=3000)
    bench_p.add_argument("--batches", type=int, default=10)
    bench_p.add_argument("--seed", type=int, default=2611)
    bench_p.add_argument("--max-seconds", type=float, default=10.0)
    bench_p.add_argument("--max-memory-mb", type=float, default=256.0)
    bench_p.add_argument("--no-faults", action="store_true", help="Generate a clean cohort without injected faults")

    fuzz_p = sub.add_parser("fuzz", help="Randomized adversarial fault-replay invariant validation")
    fuzz_p.add_argument("--cases", type=int, default=24)
    fuzz_p.add_argument("--seed", type=int, default=2611)
    fuzz_p.add_argument("--stations", type=int, default=24)
    fuzz_p.add_argument("--batches", type=int, default=6)

    pub_p = sub.add_parser("publish-policy", help="Publish a policy update JSON file")
    pub_p.add_argument("--input", required=True)

    eval_p = sub.add_parser("eval", help="Evaluate ranking on a request JSON file")
    eval_p.add_argument("--input", required=True)

    exp_p = sub.add_parser("export-ledger", help="Export ledger snapshot atomically")
    exp_p.add_argument("--output", required=True)

    args = parser.parse_args(argv)
    if args.command == "degraded":
        out = run_degraded_command(policy_path=args.policy, seed_path=args.seed)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command in ("fault-replay", "adjudicate", "batch-replay"):
        out = run_fault_replay_command(args)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        out = run_bench_command(args)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("ok") else 1

    if args.command == "fuzz":
        out = run_fuzz_command(args)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("ok") else 1

    store, pipeline = _build_pipeline(args.db, policy_path=args.policy, seed_path=args.seed)
    try:
        if args.command == "demo":
            out = run_demo_command(pipeline)
        elif args.command in ("rank", "run"):
            out = pipeline.run_ranking_cycle(load_json_file(args.input), persist=True)
        elif args.command == "publish-policy":
            out = pipeline.publish_policy(load_json_file(args.input))
        elif args.command == "eval":
            out = pipeline.run_ranking_cycle(load_json_file(args.input), persist=False)["eval"]
        elif args.command == "export-ledger":
            out = pipeline.export_ledger(args.output)
        else:
            parser.error(f"unknown command {args.command}")
            return 2
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
