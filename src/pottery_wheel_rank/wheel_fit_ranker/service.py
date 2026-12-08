"""Numerically stable wheel ranking, temperature scaling, and free-energy OOD gating."""

from __future__ import annotations

import math
from typing import Sequence

from pottery_wheel_rank.clay_welford_norm.contracts import NormalizedStationRow
from pottery_wheel_rank.potter_ctx_prep.contracts import FEATURE_ORDER
from pottery_wheel_rank.studio_policy_vault.contracts import StudioPolicySnapshot
from pottery_wheel_rank.studio_policy_vault.service import verify_policy_hash_active
from pottery_wheel_rank.studio_store import StudioSQLiteStore
from pottery_wheel_rank.wheel_fit_ranker.contracts import (
    CalibrationAuditResult,
    RankerOutput,
    ScoredWheelCandidate,
)


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute log(sum(exp(x / T))) without overflow or underflow for extreme logits."""
    if not logits:
        raise ValueError("shifted_logsumexp requires at least one logit")
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    scaled = [float(x) / temperature for x in logits]
    peak = max(scaled)
    if not math.isfinite(peak):
        raise ValueError("logits contain non-finite value")
    total = sum(math.exp(val - peak) for val in scaled)
    return peak + math.log(total)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Compute temperature-scaled Softmax probabilities via max-shift stabilization."""
    if not logits:
        return []
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    scaled = [float(x) / temperature for x in logits]
    peak = max(scaled)
    exps = [math.exp(val - peak) for val in scaled]
    denom = sum(exps)
    return [val / denom for val in exps]


def compute_expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels length mismatch")
    if not probs:
        return 0.0
    total = len(probs)
    ece = 0.0
    for bin_idx in range(num_bins):
        low = bin_idx / num_bins
        high = (bin_idx + 1) / num_bins
        indices = [
            i
            for i, p in enumerate(probs)
            if (low <= p <= high if bin_idx == num_bins - 1 else low <= p < high)
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(float(labels[i]) for i in indices) / len(indices)
        ece += (len(indices) / total) * abs(avg_acc - avg_conf)
    return ece


def _binary_nll(logits: Sequence[float], labels: Sequence[int], temperature: float) -> float:
    total = 0.0
    for logit, label in zip(logits, labels):
        scaled = logit / temperature
        # Stable softplus(scaled) - label * scaled
        if scaled >= 0.0:
            loss = scaled + math.log1p(math.exp(-scaled)) - label * scaled
        else:
            loss = math.log1p(math.exp(scaled)) - label * scaled
        total += loss
    return total / max(1, len(logits))


def calibrate_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    min_temp: float = 0.25,
    max_temp: float = 8.0,
    steps: int = 120,
) -> CalibrationAuditResult:
    """Fit scalar temperature minimizing NLL and verify ECE improvement."""
    if not logits or len(logits) != len(labels):
        raise ValueError("non-empty aligned logits and labels required")
    base_probs = [1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z)))) for z in logits]
    uncal_ece = compute_expected_calibration_error(base_probs, labels)
    uncal_nll = _binary_nll(logits, labels, 1.0)

    best_temp = 1.0
    best_nll = uncal_nll
    for step in range(steps + 1):
        cand_temp = min_temp + (max_temp - min_temp) * (step / steps)
        cand_nll = _binary_nll(logits, labels, cand_temp)
        if cand_nll < best_nll:
            best_nll = cand_nll
            best_temp = cand_temp

    cal_probs = [1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z / best_temp)))) for z in logits]
    cal_ece = compute_expected_calibration_error(cal_probs, labels)
    return CalibrationAuditResult(
        uncalibrated_ece=uncal_ece,
        calibrated_ece=cal_ece,
        optimal_temperature=best_temp,
        uncalibrated_nll=uncal_nll,
        calibrated_nll=best_nll,
    )


def score_single_station(
    row: NormalizedStationRow,
    policy: StudioPolicySnapshot,
    ood_centroid: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    max_mahalanobis_sq: float = 18.0,
) -> ScoredWheelCandidate:
    """Score one normalized wheel station deterministically with batch-invariant math."""
    linear = policy.bias
    for idx, feat_name in enumerate(FEATURE_ORDER):
        weight = float(policy.scorer_weights.get(feat_name, 0.0))
        linear += weight * row.z_features[idx]
    if row.clay_match:
        linear += 0.45
    if row.throw_load_ratio > 0.85:
        linear -= 1.8 * (row.throw_load_ratio - 0.85)

    # Three-regime affinity logits for per-station calibrated probability and free-energy OOD check.
    # For in-distribution stations, fit_optimal dominates; under extreme feature distortion or heavy
    # overload, the negative affinity drives free_energy above ood_energy_threshold.
    mahalanobis_sq = sum(
        (z - c) * (z - c) for z, c in zip(row.z_features, ood_centroid)
    )
    overload_penalty = max(0.0, row.throw_load_ratio - 0.75) * 2.5 + max(0.0, mahalanobis_sq - 8.0) * 0.18
    regime_logits = (
        linear - overload_penalty,
        0.25 * linear - 0.6 * overload_penalty,
        -0.9 * linear - 1.25 * overload_penalty,
    )
    temp = policy.temperature
    regime_probs = shifted_softmax(regime_logits, temperature=temp)
    free_energy = -temp * shifted_logsumexp(regime_logits, temperature=temp)
    is_ood = (free_energy > policy.ood_energy_threshold) or (mahalanobis_sq > max_mahalanobis_sq)

    flags = list(row.diagnostic_flags)
    if is_ood and "OOD_REJECTED" not in flags:
        flags.append("OOD_REJECTED")

    return ScoredWheelCandidate(
        wheel_id=row.wheel_id,
        bay=row.bay,
        kiln_zone=row.kiln_zone,
        clay_body=row.clay_body,
        raw_logit=linear,
        calibrated_prob=regime_probs[0],
        batch_softmax_weight=0.0,
        free_energy=free_energy,
        mahalanobis_sq=mahalanobis_sq,
        is_ood=is_ood,
        diagnostic_flags=tuple(flags),
    )


def rank_normalized_stations(
    request_id: str,
    rows: Sequence[NormalizedStationRow],
    policy: StudioPolicySnapshot,
    store: StudioSQLiteStore | None = None,
    ood_centroid: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    max_mahalanobis_sq: float = 18.0,
    use_cache: bool = True,
) -> RankerOutput:
    """Rank normalized stations under active policy hash and cache invalidation rules."""
    if store is not None:
        verify_policy_hash_active(store, policy.config_hash, policy.policy_id)

    if not rows:
        return RankerOutput(
            request_id=request_id,
            config_hash=policy.config_hash,
            policy_version=policy.version,
            temperature=policy.temperature,
            candidates=(),
            ood_rejected_ids=(),
            cache_hit=False,
            status_code="EMPTY_CANDIDATES",
        )

    cache_key = f"rank:{request_id}:{','.join(r.wheel_id for r in rows)}"
    if store is not None and use_cache:
        cached = store.get_rank_cache(cache_key, expected_config_hash=policy.config_hash)
        if cached is not None:
            rehydrated = tuple(
                ScoredWheelCandidate(
                    wheel_id=item["wheel_id"],
                    bay=item["bay"],
                    kiln_zone=item["kiln_zone"],
                    clay_body=item["clay_body"],
                    raw_logit=float(item["raw_logit"]),
                    calibrated_prob=float(item["calibrated_prob"]),
                    batch_softmax_weight=float(item["batch_softmax_weight"]),
                    free_energy=float(item["free_energy"]),
                    mahalanobis_sq=float(item["mahalanobis_sq"]),
                    is_ood=bool(item["is_ood"]),
                    diagnostic_flags=tuple(item["diagnostic_flags"]),
                )
                for item in cached["candidates"]
            )
            return RankerOutput(
                request_id=request_id,
                config_hash=policy.config_hash,
                policy_version=policy.version,
                temperature=policy.temperature,
                candidates=rehydrated,
                ood_rejected_ids=tuple(cached["ood_rejected_ids"]),
                cache_hit=True,
                status_code="OK",
            )

    scored = [
        score_single_station(row, policy, ood_centroid=ood_centroid, max_mahalanobis_sq=max_mahalanobis_sq)
        for row in rows
    ]
    batch_weights = shifted_softmax([c.raw_logit for c in scored], temperature=policy.temperature)
    enriched = [
        ScoredWheelCandidate(
            wheel_id=c.wheel_id,
            bay=c.bay,
            kiln_zone=c.kiln_zone,
            clay_body=c.clay_body,
            raw_logit=c.raw_logit,
            calibrated_prob=c.calibrated_prob,
            batch_softmax_weight=w,
            free_energy=c.free_energy,
            mahalanobis_sq=c.mahalanobis_sq,
            is_ood=c.is_ood,
            diagnostic_flags=c.diagnostic_flags,
        )
        for c, w in zip(scored, batch_weights)
    ]
    enriched.sort(key=lambda c: (c.is_ood, -c.calibrated_prob, -c.raw_logit, c.wheel_id))
    ood_ids = tuple(c.wheel_id for c in enriched if c.is_ood)

    output = RankerOutput(
        request_id=request_id,
        config_hash=policy.config_hash,
        policy_version=policy.version,
        temperature=policy.temperature,
        candidates=tuple(enriched),
        ood_rejected_ids=ood_ids,
        cache_hit=False,
        status_code="OK",
    )
    if store is not None:
        store.put_rank_cache(cache_key, policy.config_hash, output.to_dict())
    return output
