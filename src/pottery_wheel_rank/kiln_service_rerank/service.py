"""Half-open [start, end) kiln outage filtering and cache-validated reranking."""

from __future__ import annotations

from typing import Sequence

from pottery_wheel_rank.bodyclay_div_mixer.contracts import DiversifiedWheelSlot
from pottery_wheel_rank.kiln_service_rerank.contracts import (
    ExcludedWheelRecord,
    KilnRerankResult,
    RerankedWheelSlot,
)
from pottery_wheel_rank.studio_policy_vault.contracts import KilnWindowSpec, StudioPolicySnapshot
from pottery_wheel_rank.studio_policy_vault.service import verify_policy_hash_active
from pottery_wheel_rank.studio_store import StudioSQLiteStore


def is_epoch_in_half_open_window(epoch: int, start_epoch: int, end_epoch: int) -> bool:
    """Return True iff epoch lies inside the half-open interval [start_epoch, end_epoch)."""
    if end_epoch <= start_epoch:
        return False
    return start_epoch <= epoch < end_epoch


def interval_hits_outage(
    booking_start: int,
    booking_end: int,
    window: KilnWindowSpec,
) -> bool:
    """Check half-open interval intersection between [booking_start, booking_end) and [w.start, w.end).

    When booking_end <= booking_start, performs a point membership test at booking_start.
    """
    if window.end_epoch <= window.start_epoch:
        return False
    if booking_end <= booking_start:
        return is_epoch_in_half_open_window(booking_start, window.start_epoch, window.end_epoch)
    return max(booking_start, window.start_epoch) < min(booking_end, window.end_epoch)


def _find_blocking_window(
    kiln_zone: str,
    booking_start: int,
    booking_end: int,
    windows: Sequence[KilnWindowSpec],
) -> KilnWindowSpec | None:
    for win in windows:
        if win.kiln_zone != kiln_zone and win.kiln_zone != "*":
            continue
        if interval_hits_outage(booking_start, booking_end, win):
            return win
    return None


def rerank_excluding_kiln_outages(
    request_id: str,
    slots: Sequence[DiversifiedWheelSlot],
    booking_epoch: int,
    booking_end_epoch: int,
    policy: StudioPolicySnapshot,
    store: StudioSQLiteStore | None = None,
    use_cache: bool = True,
) -> KilnRerankResult:
    """Filter out stations affected by half-open kiln maintenance windows and assign final ranks."""
    if store is not None:
        verify_policy_hash_active(store, policy.config_hash, policy.policy_id)

    cache_key = f"rerank:{request_id}:{booking_epoch}:{booking_end_epoch}:{','.join(s.wheel_id for s in slots)}"
    if store is not None and use_cache:
        cached = store.get_rank_cache(cache_key, expected_config_hash=policy.config_hash)
        if cached is not None:
            ranked_rehydrated = tuple(
                RerankedWheelSlot(
                    rank_pos=int(item["rank_pos"]),
                    wheel_id=item["wheel_id"],
                    bay=item["bay"],
                    kiln_zone=item["kiln_zone"],
                    clay_body=item["clay_body"],
                    final_score=float(item["final_score"]),
                    base_prob=float(item["base_prob"]),
                    diagnostic_flags=tuple(item["diagnostic_flags"]),
                )
                for item in cached["ranked_slots"]
            )
            excl_rehydrated = tuple(
                ExcludedWheelRecord(
                    wheel_id=item["wheel_id"],
                    kiln_zone=item["kiln_zone"],
                    window_id=item["window_id"],
                    reason_code=item["reason_code"],
                    window_start=int(item["window_start"]),
                    window_end=int(item["window_end"]),
                )
                for item in cached["excluded_slots"]
            )
            return KilnRerankResult(
                request_id=request_id,
                booking_epoch=booking_epoch,
                booking_end_epoch=booking_end_epoch,
                config_hash=policy.config_hash,
                policy_version=policy.version,
                ranked_slots=ranked_rehydrated,
                excluded_slots=excl_rehydrated,
                cache_hit=True,
                status_code=cached["status_code"],
            )

    kept: list[DiversifiedWheelSlot] = []
    excluded: list[ExcludedWheelRecord] = []
    for slot in slots:
        blocking = _find_blocking_window(slot.kiln_zone, booking_epoch, booking_end_epoch, policy.kiln_windows)
        if blocking is not None:
            excluded.append(
                ExcludedWheelRecord(
                    wheel_id=slot.wheel_id,
                    kiln_zone=slot.kiln_zone,
                    window_id=blocking.window_id,
                    reason_code="KILN_OUTAGE_EXCLUDED",
                    window_start=blocking.start_epoch,
                    window_end=blocking.end_epoch,
                )
            )
        else:
            kept.append(slot)

    kept.sort(key=lambda s: (-s.diversity_adjusted_score, -s.base_prob, s.wheel_id))
    ranked = tuple(
        RerankedWheelSlot(
            rank_pos=idx,
            wheel_id=slot.wheel_id,
            bay=slot.bay,
            kiln_zone=slot.kiln_zone,
            clay_body=slot.clay_body,
            final_score=slot.diversity_adjusted_score,
            base_prob=slot.base_prob,
            diagnostic_flags=slot.diagnostic_flags,
        )
        for idx, slot in enumerate(kept, start=1)
    )
    status_code = "OK" if ranked else ("ALL_EXCLUDED_BY_KILN_WINDOW" if excluded else "EMPTY_CANDIDATES")
    result = KilnRerankResult(
        request_id=request_id,
        booking_epoch=booking_epoch,
        booking_end_epoch=booking_end_epoch,
        config_hash=policy.config_hash,
        policy_version=policy.version,
        ranked_slots=ranked,
        excluded_slots=tuple(excluded),
        cache_hit=False,
        status_code=status_code,
    )
    if store is not None:
        store.put_rank_cache(cache_key, policy.config_hash, result.to_dict())
    return result
