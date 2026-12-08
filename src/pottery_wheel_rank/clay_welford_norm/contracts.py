"""Contracts for Welford streaming normalization and frozen inference stats."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ClayNormConfig:
    """Configuration parameters for feature standardization."""

    eps: float = 1e-8
    freeze_reference_stats: bool = True
    zero_variance_tol: float = 1e-12


@dataclass(frozen=True)
class ClayNormStats:
    """Per-feature mean, variance, and diagnostic flags."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    variances: tuple[float, ...]
    sample_count: int
    zero_variance_features: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "means": [round(v, 10) for v in self.means],
            "variances": [round(v, 10) for v in self.variances],
            "sample_count": self.sample_count,
            "zero_variance_features": list(self.zero_variance_features),
        }


@dataclass(frozen=True)
class NormalizedStationRow:
    """Standardized feature representation for one wheel station."""

    wheel_id: str
    bay: str
    kiln_zone: str
    clay_body: str
    raw_features: tuple[float, ...]
    z_features: tuple[float, ...]
    clay_match: bool
    throw_load_ratio: float
    diagnostic_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "wheel_id": self.wheel_id,
            "bay": self.bay,
            "kiln_zone": self.kiln_zone,
            "clay_body": self.clay_body,
            "raw_features": list(self.raw_features),
            "z_features": [round(v, 8) for v in self.z_features],
            "clay_match": self.clay_match,
            "throw_load_ratio": round(self.throw_load_ratio, 6),
            "diagnostic_flags": list(self.diagnostic_flags),
        }


@dataclass(frozen=True)
class NormalizedWheelBatch:
    """Batch normalization output carrying stats provenance and status code."""

    request_id: str
    rows: tuple[NormalizedStationRow, ...]
    stats: ClayNormStats
    mode: str
    status_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "mode": self.mode,
            "status_code": self.status_code,
            "stats": self.stats.to_dict(),
            "rows": [row.to_dict() for row in self.rows],
        }
