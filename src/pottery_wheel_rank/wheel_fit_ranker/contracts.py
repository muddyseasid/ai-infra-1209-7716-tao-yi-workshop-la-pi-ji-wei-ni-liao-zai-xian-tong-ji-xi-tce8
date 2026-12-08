"""Contracts for fine wheel ranking, probability calibration, and OOD diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ScoredWheelCandidate:
    """Ranked wheel candidate with calibrated probabilities and free-energy OOD flag."""

    wheel_id: str
    bay: str
    kiln_zone: str
    clay_body: str
    raw_logit: float
    calibrated_prob: float
    batch_softmax_weight: float
    free_energy: float
    mahalanobis_sq: float
    is_ood: bool
    diagnostic_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "wheel_id": self.wheel_id,
            "bay": self.bay,
            "kiln_zone": self.kiln_zone,
            "clay_body": self.clay_body,
            "raw_logit": round(self.raw_logit, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "batch_softmax_weight": round(self.batch_softmax_weight, 6),
            "free_energy": round(self.free_energy, 6),
            "mahalanobis_sq": round(self.mahalanobis_sq, 6),
            "is_ood": self.is_ood,
            "diagnostic_flags": list(self.diagnostic_flags),
        }


@dataclass(frozen=True)
class RankerOutput:
    """Output of fine ranking bound to a specific studio policy config_hash."""

    request_id: str
    config_hash: str
    policy_version: int
    temperature: float
    candidates: tuple[ScoredWheelCandidate, ...]
    ood_rejected_ids: tuple[str, ...] = field(default_factory=tuple)
    cache_hit: bool = False
    status_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "temperature": self.temperature,
            "cache_hit": self.cache_hit,
            "status_code": self.status_code,
            "ood_rejected_ids": list(self.ood_rejected_ids),
            "candidates": [item.to_dict() for item in self.candidates],
        }


@dataclass(frozen=True)
class CalibrationAuditResult:
    """Temperature scaling verification summary comparing before/after ECE and NLL."""

    uncalibrated_ece: float
    calibrated_ece: float
    optimal_temperature: float
    uncalibrated_nll: float
    calibrated_nll: float
