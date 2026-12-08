"""Ledger recording, config_hash freshness guard, and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from pottery_wheel_rank.bodyclay_div_mixer.contracts import ClayQuotaAllocation
from pottery_wheel_rank.kiln_service_rerank.contracts import KilnRerankResult
from pottery_wheel_rank.pottery_rank_ledger.contracts import (
    AtomicExportReceipt,
    LedgerHistorySummary,
    LedgerPersistReceipt,
)
from pottery_wheel_rank.studio_policy_vault.service import verify_policy_hash_active
from pottery_wheel_rank.studio_store import StudioSQLiteStore


def _derive_run_id(rerank_result: KilnRerankResult) -> str:
    payload = {
        "request_id": rerank_result.request_id,
        "booking_epoch": rerank_result.booking_epoch,
        "booking_end_epoch": rerank_result.booking_end_epoch,
        "config_hash": rerank_result.config_hash,
        "ranked": [s.wheel_id for s in rerank_result.ranked_slots],
        "excluded": [e.wheel_id for e in rerank_result.excluded_slots],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"run-{rerank_result.request_id}-{digest}"


def persist_ranking_receipt(
    store: StudioSQLiteStore,
    rerank_result: KilnRerankResult,
    quota_allocation: ClayQuotaAllocation | None = None,
    policy_id: str = "studio-default",
    run_id: str | None = None,
) -> LedgerPersistReceipt:
    """Persist final ranking output after verifying active config_hash matches policy vault."""
    verify_policy_hash_active(store, rerank_result.config_hash, policy_id=policy_id)

    effective_run_id = run_id or _derive_run_id(rerank_result)
    if quota_allocation is not None and not quota_allocation.conserved:
        raise ValueError("refusing to persist non-conserved clay quota allocation")

    quotas = dict(quota_allocation.quotas) if quota_allocation is not None else {}
    ranked_payload = [slot.to_dict() for slot in rerank_result.ranked_slots]
    excluded_payload = [exc.to_dict() for exc in rerank_result.excluded_slots]

    row = store.record_ledger_entry(
        run_id=effective_run_id,
        request_id=rerank_result.request_id,
        config_hash=rerank_result.config_hash,
        policy_version=rerank_result.policy_version,
        status=rerank_result.status_code,
        ranked_items=ranked_payload,
        excluded_items=excluded_payload,
        quota_alloc=quotas,
    )
    return LedgerPersistReceipt(
        run_id=row["run_id"],
        request_id=rerank_result.request_id,
        config_hash=row["config_hash"],
        policy_version=int(row["policy_version"]),
        status=row["status"],
        idempotent_replay=bool(row["idempotent_replay"]),
        degraded_mode=store.degraded_mode,
        fallback_reason=store.fallback_reason,
        created_at=row["created_at"],
    )


def summarize_ledger_history(store: StudioSQLiteStore, limit: int = 100) -> LedgerHistorySummary:
    """Summarize stored wheel ranking runs and kiln exclusions."""
    entries = store.list_ledger_entries(limit=limit)
    hashes: list[str] = []
    seen_hashes: set[str] = set()
    status_counts: Counter[str] = Counter()
    total_ranked = 0
    total_excluded = 0

    for entry in entries:
        chash = str(entry["config_hash"])
        if chash not in seen_hashes:
            seen_hashes.add(chash)
            hashes.append(chash)
        status_counts[str(entry["status"])] += 1
        total_ranked += len(entry["ranked"])
        total_excluded += len(entry["excluded"])

    return LedgerHistorySummary(
        total_runs=len(entries),
        degraded_mode=store.degraded_mode,
        fallback_reason=store.fallback_reason,
        distinct_config_hashes=tuple(hashes),
        total_ranked_slots=total_ranked,
        total_kiln_excluded=total_excluded,
        status_counts=dict(status_counts),
    )


def export_ledger_snapshot(
    store: StudioSQLiteStore,
    output_path: str | Path,
    limit: int = 100,
) -> AtomicExportReceipt:
    """Export ledger history and policy audit trail atomically to JSON."""
    entries = store.list_ledger_entries(limit=limit)
    summary = summarize_ledger_history(store, limit=limit)
    audit_events = store.list_audit_events()
    bundle: dict[str, Any] = {
        "summary": summary.to_dict(),
        "audit_events": audit_events,
        "entries": entries,
    }
    res = store.write_atomic_json(output_path, bundle)
    if not res.get("ok"):
        return AtomicExportReceipt(
            ok=False,
            path=str(output_path),
            exported_entries=0,
            bytes_written=0,
            reason_code=str(res.get("reason_code", "EXPORT_FAILED")),
            error=res.get("error"),
        )
    return AtomicExportReceipt(
        ok=True,
        path=str(res["path"]),
        exported_entries=len(entries),
        bytes_written=int(res["bytes"]),
        reason_code="OK",
        error=None,
    )
