"""Small deterministic robust-statistics toolkit (pure stdlib, O(n) / O(n log n)).

The adjudicator deliberately avoids third-party numeric stacks so the evaluation
entry stays zero-dependency, starts instantly, and has bounded memory on large
full-class batches.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence


def finite_float(value: Any) -> float | None:
    """Parse a telemetry value, returning None for bool/non-numeric/non-finite."""
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def median(values: Sequence[float]) -> float:
    """Median of a non-empty numeric sequence (average of two middle for even n)."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        raise ValueError("median requires at least one value")
    mid = n // 2
    if n % 2 == 1:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def mad_sigma(values: Sequence[float], floor: float = 0.0) -> float:
    """Consistency-corrected MAD scale ``1.4826 * median(|x - median(x)|)``.

    The returned scale is at least ``floor`` so constant/near-constant channels
    never produce infinite robust z-scores.
    """
    if not values:
        return max(0.0, float(floor))
    center = median(values)
    deviations = [abs(float(v) - center) for v in values]
    return max(1.4826 * median(deviations), float(floor))


def robust_z(value: float, center: float, scale: float) -> float:
    """Robust z-score with a caller-provided (already floored) scale."""
    if scale <= 0.0:
        return 0.0
    return abs(value - center) / scale


def linear_trend(xs: Sequence[float], ys: Sequence[float], noise_floor: float = 1e-9) -> dict[str, float]:
    """Ordinary least-squares trend plus robust residual noise and sign persistence.

    Returns slope/intercept, a MAD-based residual sigma (floored), the total
    projected change over the observed span, the trend signal ratio, the share
    of consecutive deltas agreeing with the slope sign, the trailing run of
    same-sign deltas, and the target-point residual z against the fitted line.
    """
    n = len(xs)
    if n < 2:
        return {
            "n": float(n),
            "slope": 0.0,
            "intercept": float(ys[0]) if ys else 0.0,
            "sigma": max(noise_floor, 1e-9),
            "total_change": 0.0,
            "trend_z": 0.0,
            "monotonic_ratio": 0.0,
            "persistent_deltas": 0.0,
            "target_follow_z": 0.0,
            "target_residual": 0.0,
            "direction": "flat",
        }

    sx = sum(float(x) for x in xs)
    sy = sum(float(y) for y in ys)
    sxx = sum(float(x) * float(x) for x in xs)
    sxy = sum(float(x) * float(y) for x, y in zip(xs, ys))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-18:
        slope = 0.0
    else:
        slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n

    fitted = [intercept + slope * float(x) for x in xs]
    residuals = [float(y) - f for y, f in zip(ys, fitted)]
    sigma = mad_sigma(residuals, floor=noise_floor)

    x_first, x_last = float(xs[0]), float(xs[-1])
    total_change = slope * (x_last - x_first)
    trend_z = abs(total_change) / sigma

    deltas = [float(ys[i + 1]) - float(ys[i]) for i in range(n - 1)]
    if slope > 0.0:
        sign_matches = sum(1 for d in deltas if d > 0.0)
        direction = "rising"
    elif slope < 0.0:
        sign_matches = sum(1 for d in deltas if d < 0.0)
        direction = "falling"
    else:
        sign_matches = 0
        direction = "flat"
    monotonic_ratio = sign_matches / len(deltas) if deltas else 0.0

    persistent = 0
    wanted = 1 if slope > 0 else -1 if slope < 0 else 0
    if wanted != 0:
        for delta in reversed(deltas):
            if (delta > 0.0 and wanted > 0) or (delta < 0.0 and wanted < 0):
                persistent += 1
            else:
                break

    target_residual = residuals[-1]
    target_follow_z = abs(target_residual) / sigma if sigma > 0 else 0.0

    return {
        "n": float(n),
        "slope": slope,
        "intercept": intercept,
        "sigma": sigma,
        "total_change": total_change,
        "trend_z": trend_z,
        "monotonic_ratio": monotonic_ratio,
        "persistent_deltas": float(persistent),
        "target_follow_z": target_follow_z,
        "target_residual": target_residual,
        "direction": direction,
    }


def canonical_hash(payload: Any, *, digits: int | None = 9) -> str:
    """Deterministic 16-hex SHA-256 fingerprint over canonical JSON evidence."""
    if digits is not None:
        payload = _round_floats(payload, digits)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _round_floats(obj: Any, digits: int) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return obj
        return round(obj, digits)
    if isinstance(obj, dict):
        return {str(k): _round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, digits) for v in obj]
    return obj


def round6(value: float) -> float:
    return round(float(value), 6)
