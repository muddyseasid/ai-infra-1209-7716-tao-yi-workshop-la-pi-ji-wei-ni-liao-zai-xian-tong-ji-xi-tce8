"""Single-pass Welford clay telemetry normalization with batch-invariant inference mode."""

from pottery_wheel_rank.clay_welford_norm.contracts import (
    ClayNormConfig,
    ClayNormStats,
    NormalizedStationRow,
    NormalizedWheelBatch,
)
from pottery_wheel_rank.clay_welford_norm.service import (
    fit_welford_stats,
    normalize_batch,
    normalize_single_row,
    stats_from_seed,
)

__all__ = [
    "ClayNormConfig",
    "ClayNormStats",
    "NormalizedStationRow",
    "NormalizedWheelBatch",
    "fit_welford_stats",
    "normalize_batch",
    "normalize_single_row",
    "stats_from_seed",
]
