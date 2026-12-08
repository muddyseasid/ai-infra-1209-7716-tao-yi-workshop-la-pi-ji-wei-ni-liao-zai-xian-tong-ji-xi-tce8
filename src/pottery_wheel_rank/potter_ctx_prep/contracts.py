"""Data contracts for potter context validation and wheel telemetry extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FEATURE_ORDER: tuple[str, ...] = (
    "rpm_headroom",
    "clay_moisture_pct",
    "clay_shrinkage_pct",
    "wheel_torque_nm",
    "distance_to_sink_m",
    "historical_finish_rate",
)

KNOWN_CLAY_BODIES: frozenset[str] = frozenset(
    {
        "kaolin_porcelain",
        "zisha_clay",
        "stoneware",
        "terracotta",
        "black_clay",
    }
)


@dataclass(frozen=True)
class PotterProfile:
    """Validated potter session profile."""

    potter_id: str
    skill_tier: str
    preferred_clay: str
    throw_weight_g: float
    required_rpm: float
    vessel_form: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PotterProfile":
        return cls(
            potter_id=str(raw.get("potter_id", "unknown-potter")).strip(),
            skill_tier=str(raw.get("skill_tier", "intermediate")).strip().lower(),
            preferred_clay=str(raw.get("preferred_clay", "stoneware")).strip().lower(),
            throw_weight_g=float(raw.get("throw_weight_g", 1000.0)),
            required_rpm=float(raw.get("required_rpm", 120.0)),
            vessel_form=str(raw.get("vessel_form", "cylinder")).strip().lower(),
        )


@dataclass(frozen=True)
class WheelStation:
    """Raw potter's wheel station candidate telemetry."""

    wheel_id: str
    bay: str
    kiln_zone: str
    clay_body: str
    max_rpm: float
    clay_moisture_pct: float
    clay_shrinkage_pct: float
    wheel_torque_nm: float
    distance_to_sink_m: float
    historical_finish_rate: float


@dataclass(frozen=True)
class StationFeatureRow:
    """Normalized feature row produced for downstream normalization and ranking."""

    wheel_id: str
    bay: str
    kiln_zone: str
    clay_body: str
    features: tuple[float, ...]
    clay_match: bool
    throw_load_ratio: float
    diagnostic_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "wheel_id": self.wheel_id,
            "bay": self.bay,
            "kiln_zone": self.kiln_zone,
            "clay_body": self.clay_body,
            "features": list(self.features),
            "clay_match": self.clay_match,
            "throw_load_ratio": round(self.throw_load_ratio, 6),
            "diagnostic_flags": list(self.diagnostic_flags),
        }


@dataclass(frozen=True)
class RejectedStationIssue:
    """Station candidate quarantined during context validation."""

    wheel_id: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "wheel_id": self.wheel_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PrepContextRequest:
    """Input envelope for context preparation."""

    request_id: str
    booking_epoch: int
    booking_end_epoch: int
    target_slots: int
    potter: PotterProfile
    stations: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class PrepContextResult:
    """Output envelope containing valid feature rows and quarantined stations."""

    request_id: str
    booking_epoch: int
    booking_end_epoch: int
    target_slots: int
    potter: PotterProfile
    valid_rows: tuple[StationFeatureRow, ...]
    rejected: tuple[RejectedStationIssue, ...] = field(default_factory=tuple)
    status_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "booking_epoch": self.booking_epoch,
            "booking_end_epoch": self.booking_end_epoch,
            "target_slots": self.target_slots,
            "status_code": self.status_code,
            "valid_count": len(self.valid_rows),
            "rejected_count": len(self.rejected),
            "valid_rows": [row.to_dict() for row in self.valid_rows],
            "rejected": [issue.to_dict() for issue in self.rejected],
        }
