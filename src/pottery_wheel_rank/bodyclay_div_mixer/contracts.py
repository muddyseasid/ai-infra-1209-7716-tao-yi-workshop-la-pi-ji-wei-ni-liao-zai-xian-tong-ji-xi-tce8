"""Contracts for largest-remainder clay quota allocation and diversity reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ClayQuotaAllocation:
    """Conserved integer slot budget per clay body produced by Hamilton apportionment."""

    total_slots: int
    quotas: dict[str, int]
    remainders: dict[str, float]
    conserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots,
            "quotas": dict(self.quotas),
            "remainders": {k: round(v, 8) for k, v in self.remainders.items()},
            "conserved": self.conserved,
        }


@dataclass(frozen=True)
class DiversifiedWheelSlot:
    """Single station slot after clay diversity adjustment."""

    wheel_id: str
    bay: str
    kiln_zone: str
    clay_body: str
    base_prob: float
    diversity_adjusted_score: float
    window_repeat_count: int
    quota_satisfied: bool
    is_ood: bool
    diagnostic_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "wheel_id": self.wheel_id,
            "bay": self.bay,
            "kiln_zone": self.kiln_zone,
            "clay_body": self.clay_body,
            "base_prob": round(self.base_prob, 6),
            "diversity_adjusted_score": round(self.diversity_adjusted_score, 6),
            "window_repeat_count": self.window_repeat_count,
            "quota_satisfied": self.quota_satisfied,
            "is_ood": self.is_ood,
            "diagnostic_flags": list(self.diagnostic_flags),
        }


@dataclass(frozen=True)
class DiversityMixResult:
    """Full clay-body diversified slate with quota accounting and entropy."""

    request_id: str
    config_hash: str
    slots: tuple[DiversifiedWheelSlot, ...]
    quota_allocation: ClayQuotaAllocation
    clay_entropy: float
    consecutive_same_clay_pairs: int
    excluded_ood_ids: tuple[str, ...] = field(default_factory=tuple)
    status_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "status_code": self.status_code,
            "clay_entropy": round(self.clay_entropy, 6),
            "consecutive_same_clay_pairs": self.consecutive_same_clay_pairs,
            "excluded_ood_ids": list(self.excluded_ood_ids),
            "quota_allocation": self.quota_allocation.to_dict(),
            "slots": [slot.to_dict() for slot in self.slots],
        }
