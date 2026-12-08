"""Contracts for kiln maintenance window exclusion and final slot reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RerankedWheelSlot:
    """Final ranked station slot surviving kiln outage checks."""

    rank_pos: int
    wheel_id: str
    bay: str
    kiln_zone: str
    clay_body: str
    final_score: float
    base_prob: float
    diagnostic_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_pos": self.rank_pos,
            "wheel_id": self.wheel_id,
            "bay": self.bay,
            "kiln_zone": self.kiln_zone,
            "clay_body": self.clay_body,
            "final_score": round(self.final_score, 6),
            "base_prob": round(self.base_prob, 6),
            "diagnostic_flags": list(self.diagnostic_flags),
        }


@dataclass(frozen=True)
class ExcludedWheelRecord:
    """Station removed due to kiln maintenance outage or OOD rejection."""

    wheel_id: str
    kiln_zone: str
    window_id: str
    reason_code: str
    window_start: int
    window_end: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "wheel_id": self.wheel_id,
            "kiln_zone": self.kiln_zone,
            "window_id": self.window_id,
            "reason_code": self.reason_code,
            "window_start": self.window_start,
            "window_end": self.window_end,
        }


@dataclass(frozen=True)
class KilnRerankResult:
    """Final reranking slate tied to an active policy version and config_hash."""

    request_id: str
    booking_epoch: int
    booking_end_epoch: int
    config_hash: str
    policy_version: int
    ranked_slots: tuple[RerankedWheelSlot, ...]
    excluded_slots: tuple[ExcludedWheelRecord, ...] = field(default_factory=tuple)
    cache_hit: bool = False
    status_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "booking_epoch": self.booking_epoch,
            "booking_end_epoch": self.booking_end_epoch,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "cache_hit": self.cache_hit,
            "status_code": self.status_code,
            "ranked_slots": [slot.to_dict() for slot in self.ranked_slots],
            "excluded_slots": [rec.to_dict() for rec in self.excluded_slots],
        }
