"""Largest-remainder clay quota apportionment and sliding-window diversity mixing."""

from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence

from pottery_wheel_rank.bodyclay_div_mixer.contracts import (
    ClayQuotaAllocation,
    DiversifiedWheelSlot,
    DiversityMixResult,
)
from pottery_wheel_rank.wheel_fit_ranker.contracts import ScoredWheelCandidate


def apportion_clay_quotas(
    total_slots: int,
    quota_weights: Mapping[str, float],
) -> ClayQuotaAllocation:
    """Allocate integer slot counts across clay bodies using the Largest Remainder Method.

    Guarantees exact conservation: sum(quotas.values()) == max(0, total_slots).
    """
    if total_slots < 0:
        raise ValueError("total_slots cannot be negative")
    cleaned = {str(k): max(0.0, float(v)) for k, v in quota_weights.items()}
    if not cleaned:
        return ClayQuotaAllocation(total_slots=0, quotas={}, remainders={}, conserved=(total_slots == 0))

    weight_sum = sum(cleaned.values())
    if weight_sum <= 0.0:
        raise ValueError("sum of quota_weights must be strictly positive")

    if total_slots == 0:
        zeros = {k: 0 for k in sorted(cleaned)}
        return ClayQuotaAllocation(total_slots=0, quotas=zeros, remainders={k: 0.0 for k in zeros}, conserved=True)

    exact = {k: (total_slots * w / weight_sum) for k, w in cleaned.items()}
    floors = {k: math.floor(val) for k, val in exact.items()}
    remainders = {k: exact[k] - floors[k] for k in exact}

    remaining = total_slots - sum(floors.values())
    order = sorted(cleaned.keys(), key=lambda key: (-remainders[key], key))
    alloc = dict(floors)
    for idx in range(remaining):
        alloc[order[idx % len(order)]] += 1

    conserved = sum(alloc.values()) == total_slots
    return ClayQuotaAllocation(
        total_slots=total_slots,
        quotas=alloc,
        remainders=remainders,
        conserved=conserved,
    )


def compute_shannon_clay_entropy(clay_sequence: Sequence[str]) -> float:
    """Compute Shannon entropy (base e) over selected clay bodies."""
    if not clay_sequence:
        return 0.0
    counts = Counter(clay_sequence)
    total = len(clay_sequence)
    entropy = 0.0
    for count in counts.values():
        prob = count / total
        if prob > 0.0:
            entropy -= prob * math.log(prob)
    return entropy


def diversify_wheel_slots(
    request_id: str,
    candidates: Sequence[ScoredWheelCandidate],
    quota_weights: Mapping[str, float],
    target_slots: int,
    sliding_window_size: int = 2,
    diversity_penalty: float = 0.42,
    config_hash: str = "",
) -> DiversityMixResult:
    """Reorder wheel candidates to balance clay-body quotas and prevent consecutive clustering."""
    in_dist = [c for c in candidates if not c.is_ood]
    ood_ids = tuple(c.wheel_id for c in candidates if c.is_ood)
    if not in_dist or target_slots <= 0:
        empty_alloc = apportion_clay_quotas(0, quota_weights)
        status = "ALL_OOD_REJECTED" if (candidates and not in_dist) else "EMPTY_CANDIDATES"
        return DiversityMixResult(
            request_id=request_id,
            config_hash=config_hash,
            slots=(),
            quota_allocation=empty_alloc,
            clay_entropy=0.0,
            consecutive_same_clay_pairs=0,
            excluded_ood_ids=ood_ids,
            status_code=status,
        )

    effective_slots = min(target_slots, len(in_dist))
    present_clays = {c.clay_body for c in in_dist}
    active_weights = {
        k: v for k, v in quota_weights.items() if k in present_clays and float(v) > 0.0
    }
    if not active_weights:
        active_weights = {clay: 1.0 for clay in sorted(present_clays)}

    allocation = apportion_clay_quotas(effective_slots, active_weights)
    target_counts = dict(allocation.quotas)
    used_counts: Counter[str] = Counter()

    pool = list(in_dist)
    selected: list[DiversifiedWheelSlot] = []
    win_size = max(1, int(sliding_window_size))

    while pool and len(selected) < effective_slots:
        recent_clays = [slot.clay_body for slot in selected[-win_size:]]
        best_idx = 0
        best_score = -float("inf")
        best_repeat = 0
        best_quota_ok = False

        for idx, cand in enumerate(pool):
            repeat_count = sum(1 for clay in recent_clays if clay == cand.clay_body)
            target_for_clay = target_counts.get(cand.clay_body, 0)
            under_quota = used_counts[cand.clay_body] < target_for_clay
            quota_bonus = 0.25 if under_quota else -0.15
            adj_score = cand.calibrated_prob + quota_bonus - (diversity_penalty * repeat_count)
            # Deterministic tie-breaking on raw_logit and wheel_id
            if (adj_score > best_score + 1e-12) or (
                abs(adj_score - best_score) <= 1e-12
                and (cand.raw_logit, cand.wheel_id) > (pool[best_idx].raw_logit, pool[best_idx].wheel_id)
            ):
                best_idx = idx
                best_score = adj_score
                best_repeat = repeat_count
                best_quota_ok = under_quota

        chosen = pool.pop(best_idx)
        used_counts[chosen.clay_body] += 1
        selected.append(
            DiversifiedWheelSlot(
                wheel_id=chosen.wheel_id,
                bay=chosen.bay,
                kiln_zone=chosen.kiln_zone,
                clay_body=chosen.clay_body,
                base_prob=chosen.calibrated_prob,
                diversity_adjusted_score=best_score,
                window_repeat_count=best_repeat,
                quota_satisfied=best_quota_ok,
                is_ood=chosen.is_ood,
                diagnostic_flags=chosen.diagnostic_flags,
            )
        )

    clay_seq = [s.clay_body for s in selected]
    consecutive_pairs = sum(1 for i in range(1, len(clay_seq)) if clay_seq[i] == clay_seq[i - 1])
    entropy = compute_shannon_clay_entropy(clay_seq)
    return DiversityMixResult(
        request_id=request_id,
        config_hash=config_hash,
        slots=tuple(selected),
        quota_allocation=allocation,
        clay_entropy=entropy,
        consecutive_same_clay_pairs=consecutive_pairs,
        excluded_ood_ids=ood_ids,
        status_code="OK",
    )
