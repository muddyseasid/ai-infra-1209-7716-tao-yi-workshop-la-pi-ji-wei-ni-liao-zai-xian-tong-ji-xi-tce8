"""SQLite WAL storage, optimistic locking, cache invalidation, and atomic JSON export."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class OptimisticLockConflictError(RuntimeError):
    """Raised when a policy update supplies an outdated version number."""

    def __init__(self, policy_id: str, expected_version: int, actual_version: int) -> None:
        self.policy_id = policy_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"STALE_POLICY_VERSION: policy={policy_id} expected={expected_version} actual={actual_version}"
        )


class StaleConfigHashError(ValueError):
    """Raised when downstream ranking or ledger persistence uses a superseded config_hash."""

    def __init__(self, expected_hash: str, provided_hash: str) -> None:
        self.expected_hash = expected_hash
        self.provided_hash = provided_hash
        super().__init__(
            f"STALE_CONFIG_HASH: expected={expected_hash} provided={provided_hash}"
        )


class AtomicExportError(OSError):
    """Raised when atomic JSON export cannot write to the target location."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StudioSQLiteStore:
    """Thread-safe SQLite WAL store with read-only memory fallback and version propagation."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.requested_path = str(db_path)
        self.degraded_mode = False
        self.fallback_reason: str | None = None
        self._lock = threading.RLock()
        self._conn = self._open_connection(self.requested_path)
        self._init_schema()

    def _open_connection(self, target: str) -> sqlite3.Connection:
        if target == ":memory:":
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn
        path = Path(target)
        try:
            if path.parent and str(path.parent) not in {".", ""}:
                path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            return conn
        except (OSError, sqlite3.Error) as exc:
            self.degraded_mode = True
            self.fallback_reason = f"STORE_READONLY_FALLBACK: {type(exc).__name__}: {exc}"
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS studio_policies (
                    policy_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS policy_audit_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    policy_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    config_hash TEXT NOT NULL,
                    invalidated_targets_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rank_cache (
                    cache_key TEXT PRIMARY KEY,
                    config_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS wheel_rank_ledger (
                    run_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    ranked_json TEXT NOT NULL,
                    excluded_json TEXT NOT NULL,
                    quota_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kiln_outage_windows (
                    window_id TEXT PRIMARY KEY,
                    kiln_zone TEXT NOT NULL,
                    start_epoch INTEGER NOT NULL,
                    end_epoch INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    policy_version INTEGER NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_policy_record(self, policy_id: str = "studio-default") -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT policy_id, version, config_hash, payload_json, updated_at "
                "FROM studio_policies WHERE policy_id = ?",
                (policy_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "policy_id": row["policy_id"],
                "version": int(row["version"]),
                "config_hash": row["config_hash"],
                "payload": json.loads(row["payload_json"]),
                "updated_at": row["updated_at"],
            }

    def publish_policy_record(
        self,
        policy_id: str,
        expected_version: int,
        config_hash: str,
        payload: dict[str, Any],
        kiln_windows: list[dict[str, Any]],
        invalidated_targets: list[str],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT version, config_hash FROM studio_policies WHERE policy_id = ?",
                    (policy_id,),
                ).fetchone()
                if existing is not None:
                    actual_version = int(existing["version"])
                    if actual_version != expected_version:
                        self._conn.execute("ROLLBACK")
                        raise OptimisticLockConflictError(policy_id, expected_version, actual_version)
                    new_version = actual_version + 1
                else:
                    if expected_version not in (0, 1):
                        self._conn.execute("ROLLBACK")
                        raise OptimisticLockConflictError(policy_id, expected_version, 0)
                    new_version = max(1, expected_version)

                stored_payload = dict(payload)
                stored_payload["policy_id"] = policy_id
                stored_payload["version"] = new_version
                stored_payload["config_hash"] = config_hash

                self._conn.execute(
                    """
                    INSERT INTO studio_policies (policy_id, version, config_hash, payload_json, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(policy_id) DO UPDATE SET
                        version = excluded.version,
                        config_hash = excluded.config_hash,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (policy_id, new_version, config_hash, json.dumps(stored_payload, ensure_ascii=False), now),
                )
                self._conn.execute("DELETE FROM kiln_outage_windows")
                for win in kiln_windows:
                    self._conn.execute(
                        """
                        INSERT INTO kiln_outage_windows
                        (window_id, kiln_zone, start_epoch, end_epoch, reason, policy_version)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(win["window_id"]),
                            str(win["kiln_zone"]),
                            int(win["start_epoch"]),
                            int(win["end_epoch"]),
                            str(win.get("reason", "maintenance")),
                            new_version,
                        ),
                    )
                deleted_cache = self._conn.execute(
                    "DELETE FROM rank_cache WHERE config_hash != ?",
                    (config_hash,),
                ).rowcount
                self._conn.execute(
                    """
                    INSERT INTO policy_audit_events
                    (policy_id, version, config_hash, invalidated_targets_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (policy_id, new_version, config_hash, json.dumps(invalidated_targets), now),
                )
                self._conn.commit()
            except OptimisticLockConflictError:
                raise
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return {
            "policy_id": policy_id,
            "version": new_version,
            "config_hash": config_hash,
            "invalidated_cache_entries": int(deleted_cache),
            "invalidated_targets": list(invalidated_targets),
            "updated_at": now,
        }

    def put_rank_cache(self, cache_key: str, config_hash: str, payload: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO rank_cache (cache_key, config_hash, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    config_hash = excluded.config_hash,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (cache_key, config_hash, json.dumps(payload, ensure_ascii=False), now),
            )
            self._conn.commit()

    def get_rank_cache(self, cache_key: str, expected_config_hash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT config_hash, payload_json FROM rank_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None or row["config_hash"] != expected_config_hash:
                return None
            return json.loads(row["payload_json"])

    def record_ledger_entry(
        self,
        run_id: str,
        request_id: str,
        config_hash: str,
        policy_version: int,
        status: str,
        ranked_items: list[dict[str, Any]],
        excluded_items: list[dict[str, Any]],
        quota_alloc: dict[str, int],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            existing = self._conn.execute(
                "SELECT run_id, config_hash, policy_version, status, created_at "
                "FROM wheel_rank_ledger WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                return {
                    "run_id": existing["run_id"],
                    "config_hash": existing["config_hash"],
                    "policy_version": int(existing["policy_version"]),
                    "status": existing["status"],
                    "idempotent_replay": True,
                    "created_at": existing["created_at"],
                }
            self._conn.execute(
                """
                INSERT INTO wheel_rank_ledger
                (run_id, request_id, config_hash, policy_version, status, ranked_json, excluded_json, quota_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    request_id,
                    config_hash,
                    policy_version,
                    status,
                    json.dumps(ranked_items, ensure_ascii=False),
                    json.dumps(excluded_items, ensure_ascii=False),
                    json.dumps(quota_alloc, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.commit()
        return {
            "run_id": run_id,
            "config_hash": config_hash,
            "policy_version": policy_version,
            "status": status,
            "idempotent_replay": False,
            "created_at": now,
        }

    def list_ledger_entries(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, request_id, config_hash, policy_version, status,
                       ranked_json, excluded_json, quota_json, created_at
                FROM wheel_rank_ledger
                ORDER BY created_at DESC, run_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "run_id": row["run_id"],
                    "request_id": row["request_id"],
                    "config_hash": row["config_hash"],
                    "policy_version": int(row["policy_version"]),
                    "status": row["status"],
                    "ranked": json.loads(row["ranked_json"]),
                    "excluded": json.loads(row["excluded_json"]),
                    "quota_alloc": json.loads(row["quota_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def list_audit_events(self, policy_id: str = "studio-default") -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, policy_id, version, config_hash, invalidated_targets_json, created_at
                FROM policy_audit_events
                WHERE policy_id = ?
                ORDER BY event_id ASC
                """,
                (policy_id,),
            ).fetchall()
            return [
                {
                    "event_id": int(row["event_id"]),
                    "policy_id": row["policy_id"],
                    "version": int(row["version"]),
                    "config_hash": row["config_hash"],
                    "invalidated_targets": json.loads(row["invalidated_targets_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def write_atomic_json(self, output_path: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
        target = Path(output_path)
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{target.name}.",
                suffix=".tmp",
                dir=str(target.parent),
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(serialized)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, target)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            return {"ok": True, "path": str(target), "bytes": len(serialized.encode("utf-8"))}
        except OSError as exc:
            return {
                "ok": False,
                "path": str(target),
                "reason_code": "EXPORT_PATH_NOT_WRITABLE",
                "error": f"{type(exc).__name__}: {exc}",
            }
