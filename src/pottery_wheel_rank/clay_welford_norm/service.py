"""Welford single-pass online variance and batch-invariant standardization."""

from __future__ import annotations

import math
from typing import Any, Sequence

from pottery_wheel_rank.clay_welford_norm.contracts import (
    ClayNormConfig,
    ClayNormStats,
    NormalizedStationRow,
    NormalizedWheelBatch,
)
from pottery_wheel_rank.potter_ctx_prep.contracts import FEATURE_ORDER, StationFeatureRow


def fit_welford_stats(
    rows: Sequence[StationFeatureRow],
    feature_names: tuple[str, ...] = FEATURE_ORDER,
    config: ClayNormConfig | None = None,
) -> ClayNormStats:
    """Compute per-feature mean and population variance in a single numerically stable pass.

    Avoids catastrophic cancellation under large constant offsets (e.g. 1e5 + delta)
    and flags zero-variance constant dimensions cleanly.
    """
    cfg = config or ClayNormConfig()
    dim = len(feature_names)
    if not rows:
        return ClayNormStats(
            feature_names=feature_names,
            means=tuple(0.0 for _ in range(dim)),
            variances=tuple(1.0 for _ in range(dim)),
            sample_count=0,
            zero_variance_features=(),
        )

    means = [0.0] * dim
    m2 = [0.0] * dim
    count = 0
    for row in rows:
        if len(row.features) != dim:
            raise ValueError(f"expected {dim} features for {row.wheel_id}, got {len(row.features)}")
        count += 1
        for idx, value in enumerate(row.features):
            delta = value - means[idx]
            means[idx] += delta / count
            delta2 = value - means[idx]
            m2[idx] += delta * delta2

    variances: list[float] = []
    zero_var: list[str] = []
    for idx in range(dim):
        var = max(0.0, m2[idx] / count)
        if var <= cfg.zero_variance_tol:
            zero_var.append(feature_names[idx])
        variances.append(var)

    return ClayNormStats(
        feature_names=feature_names,
        means=tuple(means),
        variances=tuple(variances),
        sample_count=count,
        zero_variance_features=tuple(zero_var),
    )


def stats_from_seed(
    seed_stats: dict[str, dict[str, float]],
    feature_names: tuple[str, ...] = FEATURE_ORDER,
    config: ClayNormConfig | None = None,
) -> ClayNormStats:
    """Construct frozen inference statistics from seed calibration config."""
    cfg = config or ClayNormConfig()
    means: list[float] = []
    variances: list[float] = []
    zero_var: list[str] = []
    for name in feature_names:
        entry = seed_stats.get(name, {})
        mean_val = float(entry.get("mean", 0.0))
        std_val = float(entry.get("std", 1.0))
        var_val = max(0.0, std_val * std_val)
        if var_val <= cfg.zero_variance_tol:
            zero_var.append(name)
        means.append(mean_val)
        variances.append(var_val)

    return ClayNormStats(
        feature_names=feature_names,
        means=tuple(means),
        variances=tuple(variances),
        sample_count=1,
        zero_variance_features=tuple(zero_var),
    )


def normalize_single_row(
    row: StationFeatureRow,
    stats: ClayNormStats,
    config: ClayNormConfig | None = None,
) -> NormalizedStationRow:
    """Standardize a single station row independently using given stats (eps inside sqrt)."""
    cfg = config or ClayNormConfig()
    if len(row.features) != len(stats.means):
        raise ValueError(f"feature dimension mismatch for {row.wheel_id}")

    z_vals: list[float] = []
    flags = list(row.diagnostic_flags)
    for idx, value in enumerate(row.features):
        denom = math.sqrt(max(0.0, stats.variances[idx]) + cfg.eps)
        z_vals.append((value - stats.means[idx]) / denom)

    if stats.zero_variance_features and "ZERO_VARIANCE_FEATURE" not in flags:
        flags.append("ZERO_VARIANCE_FEATURE")

    return NormalizedStationRow(
        wheel_id=row.wheel_id,
        bay=row.bay,
        kiln_zone=row.kiln_zone,
        clay_body=row.clay_body,
        raw_features=row.features,
        z_features=tuple(z_vals),
        clay_match=row.clay_match,
        throw_load_ratio=row.throw_load_ratio,
        diagnostic_flags=tuple(flags),
    )


def normalize_batch(
    request_id: str,
    rows: Sequence[StationFeatureRow],
    reference_stats: ClayNormStats | None = None,
    config: ClayNormConfig | None = None,
) -> NormalizedWheelBatch:
    """Normalize a batch of station rows.

    When reference_stats is supplied and freeze_reference_stats=True (default inference mode),
    every row is transformed identically regardless of batch size or sibling rows.
    """
    cfg = config or ClayNormConfig()
    if not rows:
        empty_stats = reference_stats or fit_welford_stats((), config=cfg)
        return NormalizedWheelBatch(
            request_id=request_id,
            rows=(),
            stats=empty_stats,
            mode="frozen_reference" if reference_stats is not None else "batch_welford",
            status_code="EMPTY_CANDIDATES",
        )

    if reference_stats is not None and cfg.freeze_reference_stats:
        active_stats = reference_stats
        mode = "frozen_reference"
    else:
        active_stats = fit_welford_stats(rows, config=cfg)
        mode = "batch_welford"

    norm_rows = tuple(normalize_single_row(row, active_stats, config=cfg) for row in rows)
    return NormalizedWheelBatch(
        request_id=request_id,
        rows=norm_rows,
        stats=active_stats,
        mode=mode,
        status_code="OK",
    )


def build_seed_norm_stats(seed_payload: dict[str, Any], config: ClayNormConfig | None = None) -> ClayNormStats:
    """Convenience helper to build ClayNormStats from parsed studio_seed.json."""
    ref = dict(seed_payload.get("reference_stats") or {})
    eps = float(seed_payload.get("norm_eps", 1e-8))
    cfg = config or ClayNormConfig(eps=eps, freeze_reference_stats=True)
    return stats_from_seed(ref, FEATURE_ORDER, cfg)
