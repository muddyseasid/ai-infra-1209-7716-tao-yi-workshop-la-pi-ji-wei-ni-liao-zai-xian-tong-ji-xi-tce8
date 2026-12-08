"""Contracts for ranking audit ledger persistence and atomic export."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LedgerPersistReceipt:
    """Receipt issued after persisting a verified wheel ranking run."""

    run_id: str
    request_id: str
    config_hash: str
    policy_version: int
    status: str
    idempotent_replay: bool
    degraded_mode: bool
    fallback_reason: str | None = None
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "status": self.status,
            "idempotent_replay": self.idempotent_replay,
            "degraded_mode": self.degraded_mode,
            "fallback_reason": self.fallback_reason,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class AtomicExportReceipt:
    """Outcome of exporting the ranking ledger atomically to disk."""

    ok: bool
    path: str
    exported_entries: int
    bytes_written: int = 0
    reason_code: str = "OK"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "path": self.path,
            "exported_entries": self.exported_entries,
            "bytes_written": self.bytes_written,
            "reason_code": self.reason_code,
            "error": self.error,
        }


@dataclass(frozen=True)
class LedgerHistorySummary:
    """Aggregated statistics over stored wheel ranking ledger runs."""

    total_runs: int
    degraded_mode: bool
    fallback_reason: str | None
    distinct_config_hashes: tuple[str, ...] = field(default_factory=tuple)
    total_ranked_slots: int = 0
    total_kiln_excluded: int = 0
    status_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "degraded_mode": self.degraded_mode,
            "fallback_reason": self.fallback_reason,
            "distinct_config_hashes": list(self.distinct_config_hashes),
            "total_ranked_slots": self.total_ranked_slots,
            "total_kiln_excluded": self.total_kiln_excluded,
            "status_counts": dict(self.status_counts),
        }
