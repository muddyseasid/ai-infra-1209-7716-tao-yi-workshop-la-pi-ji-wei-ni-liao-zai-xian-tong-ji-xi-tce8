"""Standard-library ThreadingHTTPServer and pure-function router for pottery_wheel_rank."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pottery_wheel_rank.bodyclay_div_mixer import diversify_wheel_slots
from pottery_wheel_rank.clay_welford_norm import ClayNormConfig, normalize_batch
from pottery_wheel_rank.clay_welford_norm.service import build_seed_norm_stats
from pottery_wheel_rank.kiln_service_rerank import rerank_excluding_kiln_outages
from pottery_wheel_rank.pipeline import StudioRankingPipeline, load_json_file
from pottery_wheel_rank.potter_ctx_prep import prepare_station_context
from pottery_wheel_rank.pottery_rank_ledger import summarize_ledger_history
from pottery_wheel_rank.studio_policy_vault import get_active_policy
from pottery_wheel_rank.studio_store import (
    OptimisticLockConflictError,
    StaleConfigHashError,
    StudioSQLiteStore,
)
from pottery_wheel_rank.telemetry_adjudicator import AdjudicationRuntime, AdjudicationThresholds, adjudicate_payload
from pottery_wheel_rank.wheel_fit_ranker import rank_normalized_stations

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and store status check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "GET", "path": "/api/studio/policy", "summary": "Inspect active studio policy"},
    {"method": "POST", "path": "/api/studio/policy/publish", "summary": "Publish policy with optimistic lock"},
    {"method": "POST", "path": "/api/studio/prepare", "summary": "Validate potter request and extract features"},
    {"method": "POST", "path": "/api/studio/normalize", "summary": "Normalize features via Welford stats"},
    {"method": "POST", "path": "/api/studio/rank", "summary": "Score and calibrate wheel stations"},
    {"method": "POST", "path": "/api/studio/diversify", "summary": "Diversify clay bodies with quota conservation"},
    {"method": "POST", "path": "/api/studio/rerank-kiln", "summary": "Filter half-open kiln outage windows"},
    {"method": "GET", "path": "/api/studio/ledger", "summary": "Inspect ranking ledger summary and runs"},
    {"method": "POST", "path": "/api/studio/eval", "summary": "Run ranking cycle and return offline metrics"},
    {"method": "POST", "path": "/api/studio/fault-replay", "summary": "Adjudicate batch telemetry: usable/isolated, scores, ranks, evidence and redlines"},
    {"method": "POST", "path": "/api/studio/adjudicate", "summary": "Alias of /api/studio/fault-replay"},
)


def create_pipeline(
    db_path: str | Path = ":memory:",
    policy_path: str | Path | None = None,
    seed_path: str | Path | None = None,
) -> tuple[StudioSQLiteStore, StudioRankingPipeline]:
    root = Path(__file__).resolve().parents[2]
    pol = load_json_file(policy_path or root / "configs" / "studio_policy.json")
    seed = load_json_file(seed_path or root / "configs" / "studio_seed.json")
    store = StudioSQLiteStore(db_path)
    return store, StudioRankingPipeline(store=store, policy_config=pol, seed_config=seed)


def dispatch(
    method: str,
    path: str,
    payload: dict[str, Any] | None,
    pipeline: StudioRankingPipeline,
) -> tuple[int, dict[str, Any]]:
    """Pure HTTP dispatch router returning (status_code, json_dict)."""
    parsed = urlparse(path)
    clean_path = parsed.path.rstrip("/") or "/"
    verb = method.upper()
    body = payload or {}

    try:
        if verb == "GET" and clean_path == "/healthz":
            return HTTPStatus.OK, {
                "status": "ok",
                "degraded_mode": pipeline.store.degraded_mode,
                "fallback_reason": pipeline.store.fallback_reason,
                "active_policy": pipeline.active_policy(),
            }
        if verb == "GET" and clean_path == "/routes":
            return HTTPStatus.OK, {"routes": list(ROUTE_TABLE)}
        if verb == "GET" and clean_path == "/api/studio/policy":
            return HTTPStatus.OK, pipeline.active_policy()
        if verb == "POST" and clean_path == "/api/studio/policy/publish":
            return HTTPStatus.OK, pipeline.publish_policy(body)
        if verb == "POST" and clean_path == "/api/studio/prepare":
            return HTTPStatus.OK, prepare_station_context(body).to_dict()
        if verb == "POST" and clean_path == "/api/studio/normalize":
            prep = prepare_station_context(body)
            freeze = bool(body.get("freeze_reference_stats", True))
            stats = build_seed_norm_stats(pipeline.seed_config) if freeze else None
            cfg = ClayNormConfig(eps=pipeline.norm_cfg.eps, freeze_reference_stats=freeze)
            return HTTPStatus.OK, normalize_batch(prep.request_id, prep.valid_rows, stats, cfg).to_dict()
        if verb == "POST" and clean_path == "/api/studio/rank":
            prep = prepare_station_context(body)
            norm = normalize_batch(prep.request_id, prep.valid_rows, pipeline.norm_stats, pipeline.norm_cfg)
            policy = get_active_policy(pipeline.store, str(pipeline.policy_config.get("policy_id", "studio-default")))
            ranked = rank_normalized_stations(
                prep.request_id,
                norm.rows,
                policy,
                store=pipeline.store,
                ood_centroid=pipeline.ood_centroid,
                max_mahalanobis_sq=pipeline.max_mahalanobis_sq,
            )
            return HTTPStatus.OK, ranked.to_dict()
        if verb == "POST" and clean_path == "/api/studio/diversify":
            prep = prepare_station_context(body)
            norm = normalize_batch(prep.request_id, prep.valid_rows, pipeline.norm_stats, pipeline.norm_cfg)
            policy = get_active_policy(pipeline.store, str(pipeline.policy_config.get("policy_id", "studio-default")))
            ranked = rank_normalized_stations(prep.request_id, norm.rows, policy, store=pipeline.store)
            mixed = diversify_wheel_slots(
                prep.request_id,
                ranked.candidates,
                policy.clay_quota_weights,
                prep.target_slots,
                policy.sliding_window_size,
                policy.diversity_penalty,
                policy.config_hash,
            )
            return HTTPStatus.OK, mixed.to_dict()
        if verb == "POST" and clean_path == "/api/studio/rerank-kiln":
            out = pipeline.run_ranking_cycle(body, persist=bool(body.get("persist", True)))
            return HTTPStatus.OK, out["rerank"]
        if verb == "GET" and clean_path == "/api/studio/ledger":
            return HTTPStatus.OK, {
                "summary": summarize_ledger_history(pipeline.store).to_dict(),
                "entries": pipeline.store.list_ledger_entries(limit=20),
            }
        if verb == "POST" and clean_path == "/api/studio/eval":
            out = pipeline.run_ranking_cycle(body, persist=False)
            return HTTPStatus.OK, out["eval"]
        if verb == "POST" and clean_path in ("/api/studio/fault-replay", "/api/studio/adjudicate"):
            policy_id = str(pipeline.policy_config.get("policy_id", "studio-default"))
            active_policy = get_active_policy(pipeline.store, policy_id)
            runtime = AdjudicationRuntime(
                policy=active_policy,
                reference_stats=pipeline.norm_stats,
                norm_eps=pipeline.norm_cfg.eps,
                ood_centroid=pipeline.ood_centroid,
                max_mahalanobis_sq=pipeline.max_mahalanobis_sq,
                eval_k=int(pipeline.seed_config.get("eval_k", 5)),
            )
            threshold_raw = body.get("thresholds")
            if not isinstance(threshold_raw, dict):
                nested = body.get("adjudication")
                threshold_raw = nested.get("thresholds") if isinstance(nested, dict) else None
            thresholds = AdjudicationThresholds.from_dict(threshold_raw)
            report = adjudicate_payload(
                body,
                runtime=runtime,
                thresholds=thresholds,
                check_invariance=bool(body.get("invariance_check", True)),
            )
            return HTTPStatus.OK, report.to_dict()
        return HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": clean_path}
    except OptimisticLockConflictError as exc:
        return HTTPStatus.CONFLICT, {"error": "OPTIMISTIC_LOCK_CONFLICT", "detail": str(exc)}
    except StaleConfigHashError as exc:
        return HTTPStatus.CONFLICT, {"error": "STALE_CONFIG_HASH", "detail": str(exc)}
    except (ValueError, KeyError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": "INVALID_REQUEST", "detail": str(exc)}


def make_handler(pipeline: StudioRankingPipeline) -> type[BaseHTTPRequestHandler]:
    class StudioRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            code, resp = dispatch("GET", self.path, None, pipeline)
            self._send_json(code, resp)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "MALFORMED_JSON", "detail": str(exc)})
                return
            code, resp = dispatch("POST", self.path, payload, pipeline)
            self._send_json(code, resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return StudioRequestHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pottery wheel rank HTTP server")
    parser.add_argument("--host", default=os.environ.get("POTTERY_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("POTTERY_HTTP_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("POTTERY_STUDIO_DB_PATH", "/tmp/pottery_wheel_rank.sqlite"))
    parser.add_argument("--policy", default=os.environ.get("POTTERY_POLICY_PATH"))
    parser.add_argument("--seed", default=os.environ.get("POTTERY_SEED_PATH"))
    args = parser.parse_args(argv)

    store, pipeline = create_pipeline(db_path=args.db, policy_path=args.policy, seed_path=args.seed)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(pipeline))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
