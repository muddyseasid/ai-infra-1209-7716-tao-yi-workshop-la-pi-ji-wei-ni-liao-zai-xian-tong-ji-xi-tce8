"""Wheel-station fine ranker with shifted Softmax, temperature calibration, and OOD gating."""

from pottery_wheel_rank.wheel_fit_ranker.contracts import (
    CalibrationAuditResult,
    RankerOutput,
    ScoredWheelCandidate,
)
from pottery_wheel_rank.wheel_fit_ranker.service import (
    calibrate_temperature,
    compute_expected_calibration_error,
    rank_normalized_stations,
    score_single_station,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "CalibrationAuditResult",
    "RankerOutput",
    "ScoredWheelCandidate",
    "calibrate_temperature",
    "compute_expected_calibration_error",
    "rank_normalized_stations",
    "score_single_station",
    "shifted_logsumexp",
    "shifted_softmax",
]
