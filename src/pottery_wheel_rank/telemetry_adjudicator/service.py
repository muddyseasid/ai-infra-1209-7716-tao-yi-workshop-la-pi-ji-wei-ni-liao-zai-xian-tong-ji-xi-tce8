"""Cross-batch telemetry adjudication: drift separation, splash isolation, trend ruling.

Pipeline per evaluation call (all math deterministic, O(total readings)):

1. Normalize the envelope into chronological batches and validate target rows
   with the existing ``potter_ctx_prep`` contract (hard malformed records are
   isolated with the established diagnostic codes).
2. Robust two-way median polish over the channel panel decomposes every reading
   into ``wheel level α`` + ``batch-common row drift β`` + idiosyncratic residual
   ``R``.  The median breakdown point means one splash probe and one trending
   wheel cannot move the common-drift boundary.
3. At the evaluated (target) batch, each station gets robust residual z-scores,
   jump corroboration, physical-range checks, and a cross-batch OLS trend with
   monotonicity/persistence.  The boundary rule arbitrates *splash* versus
   *gradual trend* explicitly and records every metric as evidence.
4. Quarantined probes never enter scoring.  Scoring uses the frozen seed
   normalization statistics and per-station independent ``score_single_station``
   math; the common drift correction is a shared additive term per channel, so
   removing one bad probe cannot reorder the other stations.
5. An internal leave-quarantined-out re-run audits order/score invariance and
   the report carries deterministic evidence/adjudication fingerprints plus
   elapsed-time and peak-memory redline measurements.
"""

from __future__ import annotations

import json
import resource
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from pottery_wheel_rank.clay_welford_norm import ClayNormConfig, normalize_batch
from pottery_wheel_rank.clay_welford_norm.service import build_seed_norm_stats
from pottery_wheel_rank.potter_ctx_prep import prepare_station_context
from pottery_wheel_rank.potter_ctx_prep.contracts import (
    FEATURE_ORDER,
    PotterProfile,
    PrepContextRequest,
)
from pottery_wheel_rank.studio_policy_vault.service import _parse_windows, compute_policy_hash
from pottery_wheel_rank.telemetry_adjudicator.contracts import (
    ADVISORY_GRADUAL_TREND,
    ADVISORY_ROW_DRIFT_CORRECTED,
    CODE_ABRUPT_BATCH_JUMP,
    CODE_GRADUAL_TREND,
    CODE_PROBE_SPLASH_JUMP,
    CODE_ROW_COMMON_DRIFT,
    CODE_TELEMETRY_PHYSICAL_RANGE,
    DEFAULT_CHANNEL_SCALE_FLOORS,
    RAW_CHANNELS,
    RULES_VERSION,
    SEED_STAT_KEYS,
    STATUS_EMPTY_CANDIDATES,
    STATUS_OK,
    VERDICT_QUARANTINED,
    VERDICT_USABLE,
    AdjudicationReport,
    AdjudicationRuntime,
    AdjudicationThresholds,
    RankedStation,
    StationAdjudication,
)
from pottery_wheel_rank.telemetry_adjudicator.robust import (
    canonical_hash,
    finite_float,
    linear_trend,
    mad_sigma,
    median,
    round6,
)
from pottery_wheel_rank.telemetry_adjudicator.scenario import generate_full_class_scenario
from pottery_wheel_rank.wheel_eval_suite import EvalQueryCase, evaluate_ranking_suite
from pottery_wheel_rank.wheel_fit_ranker import score_single_station

_REPO_ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------- #
# Runtime loading
# --------------------------------------------------------------------------- #
def policy_snapshot_from_dict(policy: dict[str, Any]):
    """Build a StudioPolicySnapshot from a policy JSON dict (same hash as vault)."""
    from pottery_wheel_rank.studio_policy_vault.contracts import StudioPolicySnapshot

    windows = _parse_windows(policy.get("kiln_windows") or ())
    return StudioPolicySnapshot(
        policy_id=str(policy.get("policy_id", "studio-default")),
        version=int(policy.get("version", 1)),
        config_hash=compute_policy_hash(policy),
        temperature=float(policy.get("temperature", 1.0)),
        ood_energy_threshold=float(policy.get("ood_energy_threshold", -1.25)),
        sliding_window_size=int(policy.get("sliding_window_size", 2)),
        diversity_penalty=float(policy.get("diversity_penalty", 0.4)),
        clay_quota_weights={str(k): float(v) for k, v in (policy.get("clay_quota_weights") or {}).items()},
        scorer_weights={str(k): float(v) for k, v in (policy.get("scorer_weights") or {}).items()},
        bias=float(policy.get("bias", 0.0)),
        kiln_windows=windows,
    )


def load_default_runtime(
    root: str | Path | None = None,
    policy_path: str | Path | None = None,
    seed_path: str | Path | None = None,
) -> AdjudicationRuntime:
    """Load policy + frozen seed stats from configs/ (repo layout by default)."""
    base = Path(root) if root is not None else _REPO_ROOT
    pol_file = Path(policy_path) if policy_path else base / "configs" / "studio_policy.json"
    seed_file = Path(seed_path) if seed_path else base / "configs" / "studio_seed.json"
    policy = json.loads(pol_file.read_text(encoding="utf-8"))
    seed = json.loads(seed_file.read_text(encoding="utf-8"))
    stats = build_seed_norm_stats(seed)
    return AdjudicationRuntime(
        policy=policy_snapshot_from_dict(policy),
        reference_stats=stats,
        norm_eps=float(seed.get("norm_eps", 1e-8)),
        ood_centroid=tuple(float(v) for v in seed.get("ood_centroid", [0.0] * 6)),
        max_mahalanobis_sq=float(seed.get("max_mahalanobis_sq", 18.0)),
        eval_k=int(seed.get("eval_k", 5)),
    )


# --------------------------------------------------------------------------- #
# Envelope normalization
# --------------------------------------------------------------------------- #
def _coerce_batches(payload: dict[str, Any]) -> tuple[str, PotterProfile, list[tuple[str, int, list[dict[str, Any]]]], int, dict[str, float]]:
    case_id = str(
        payload.get("request_id") or payload.get("case_id") or payload.get("scenario_id") or "fault-replay-case"
    )
    potter_raw = payload.get("potter")
    if isinstance(potter_raw, dict) and potter_raw:
        potter = PotterProfile.from_dict(potter_raw)
    else:
        potter = PotterProfile(
            potter_id=str(payload.get("potter_id", "telemetry-adjudicator")),
            skill_tier="intermediate",
            preferred_clay="",
            throw_weight_g=1000.0,
            required_rpm=float(payload.get("required_rpm", 0.0) or 0.0),
            vessel_form="telemetry_adjudication",
        )

    batches: list[tuple[str, int, list[dict[str, Any]]]] = []

    def _consume(raw_list: Any, prefix: str) -> None:
        if not isinstance(raw_list, list):
            return
        for idx, item in enumerate(raw_list):
            if not isinstance(item, dict):
                continue
            bid = str(item.get("batch_id") or item.get("id") or f"{prefix}{idx + 1:02d}")
            epoch = int(item.get("epoch") or item.get("ts") or item.get("timestamp") or 0)
            rows = item.get("readings") or item.get("stations") or item.get("rows") or []
            batches.append((bid, epoch, [r for r in rows if isinstance(r, dict)]))

    if isinstance(payload.get("batches"), list) and payload["batches"]:
        _consume(payload["batches"], "B")
    else:
        history = payload.get("history_batches") or payload.get("history")
        if isinstance(history, list) and history:
            _consume(history, "H")
        current_rows = payload.get("stations") or payload.get("readings") or payload.get("rows") or []
        if isinstance(current_rows, list) and current_rows:
            batches.append(
                (
                    str(payload.get("batch_id") or payload.get("current_batch_id") or "CURRENT"),
                    int(payload.get("booking_epoch") or 0),
                    [r for r in current_rows if isinstance(r, dict)],
                )
            )

    target_id = payload.get("target_batch_id") or payload.get("current_batch_id")
    if target_id:
        target_idx = next((i for i, (bid, _, _) in enumerate(batches) if bid == str(target_id)), len(batches) - 1)
    else:
        target_idx = len(batches) - 1

    relevance_raw = payload.get("relevance_grades") or {}
    relevance: dict[str, float] = {}
    if isinstance(relevance_raw, dict):
        for key, value in relevance_raw.items():
            parsed = finite_float(value)
            if parsed is not None:
                relevance[str(key)] = parsed

    return case_id, potter, batches, target_idx, relevance


def _remove_wheels_from_payload(payload: dict[str, Any], wheel_ids: Sequence[str]) -> dict[str, Any]:
    """Return a shallow-copied envelope with the given wheels stripped everywhere."""
    removed = set(wheel_ids)
    reduced = dict(payload)

    if isinstance(payload.get("batches"), list):
        new_batches: list[dict[str, Any]] = []
        for batch in payload["batches"]:
            if not isinstance(batch, dict):
                continue
            nb = dict(batch)
            for key in ("readings", "stations", "rows"):
                if isinstance(batch.get(key), list):
                    nb[key] = [
                        r for r in batch[key]
                        if isinstance(r, dict) and str(r.get("wheel_id", "")).strip() not in removed
                    ]
            new_batches.append(nb)
        reduced["batches"] = new_batches

    for key in ("stations", "readings", "rows"):
        if isinstance(payload.get(key), list):
            reduced[key] = [
                r for r in payload[key]
                if isinstance(r, dict) and str(r.get("wheel_id", "")).strip() not in removed
            ]

    for hist_key in ("history_batches", "history"):
        if isinstance(payload.get(hist_key), list):
            new_hist: list[dict[str, Any]] = []
            for batch in payload[hist_key]:
                if not isinstance(batch, dict):
                    continue
                nb = dict(batch)
                for key in ("readings", "stations", "rows"):
                    if isinstance(batch.get(key), list):
                        nb[key] = [
                            r for r in batch[key]
                            if isinstance(r, dict) and str(r.get("wheel_id", "")).strip() not in removed
                        ]
                new_hist.append(nb)
            reduced[hist_key] = new_hist

    return reduced


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def _prior_baseline_shifts(
    values: Sequence[Sequence[Sequence[tuple[int, float]]]],
    wids: Sequence[str],
    dims: int,
    batch_count: int,
    seed_std: Sequence[float],
    thr: AdjudicationThresholds,
) -> tuple[list[list[float]], list[list[float]]]:
    """Estimate per-batch common row shift from each wheel's prior-batch median.

    For batch ``b`` and channel ``f`` every wheel with at least one earlier
    reading contributes ``x[b,w,f] - median(x[<b,w,f])``; the cohort median of
    those deviations is the row-common drift, and a MAD-scale z scores how
    collectively the row moved.  A single splashing probe or one trending wheel
    is an extreme contributor and cannot move the median boundary.
    """
    wheel_count = len(wids)
    shifts = [[0.0] * dims for _ in range(batch_count)]
    z_scores = [[0.0] * dims for _ in range(batch_count)]
    for fi in range(dims):
        for bi in range(batch_count):
            deviations: list[float] = []
            for wi in range(wheel_count):
                series = values[fi][wi]
                current = None
                prior: list[float] = []
                for batch_index, value in series:
                    if batch_index == bi:
                        current = value
                    elif batch_index < bi:
                        prior.append(value)
                if current is None or not prior:
                    continue
                deviations.append(current - median(prior))
            if not deviations:
                continue
            center = median(deviations)
            scale = mad_sigma(
                deviations,
                floor=max(thr.trend_noise_floor_fraction * seed_std[fi], 1e-9),
            )
            shifts[bi][fi] = center
            z_scores[bi][fi] = abs(center) / scale if scale > 0.0 else 0.0
    return shifts, z_scores


def adjudicate_payload(
    payload: dict[str, Any],
    *,
    runtime: AdjudicationRuntime | None = None,
    thresholds: AdjudicationThresholds | dict[str, Any] | None = None,
    check_invariance: bool = True,
    measure_resources: bool = True,
    trace_memory: bool = False,
) -> AdjudicationReport:
    """Adjudicate one same-batch (plus optional cross-batch history) reading set.

    Returns an :class:`AdjudicationReport` with usable ranking, quarantined
    stations, drift/trend evidence, invariance audit, fingerprints and resource
    measurements.  Wall-clock timing is measured on the untraced execution path so
    the time red line reflects real evaluation cost; ``trace_memory=True`` adds a
    tracemalloc peak measurement for detailed memory credentials.
    """
    thr = _coerce_thresholds(thresholds, payload)
    rt = runtime or load_default_runtime()

    if trace_memory:
        tracemalloc.start()
    started = time.perf_counter()
    try:
        report = _build_adjudication(payload, rt, thr, check_invariance=check_invariance)
    finally:
        elapsed = time.perf_counter() - started
        peak_tm_mb = 0.0
        if trace_memory:
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_tm_mb = peak_bytes / (1024.0 * 1024.0)

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = float(rss_kb) / 1024.0
    memory_for_redline = peak_tm_mb if trace_memory else rss_mb
    violations: list[str] = []
    if elapsed > thr.max_elapsed_seconds:
        violations.append(f"elapsed {elapsed:.3f}s > redline {thr.max_elapsed_seconds:.3f}s")
    if memory_for_redline > thr.max_peak_memory_mb:
        metric = "peak_tracemalloc" if trace_memory else "process_max_rss"
        violations.append(f"{metric} {memory_for_redline:.1f}MB > redline {thr.max_peak_memory_mb:.1f}MB")
    report.performance = {
        "elapsed_seconds": round(elapsed, 6),
        "peak_tracemalloc_mb": round(peak_tm_mb, 3) if trace_memory else None,
        "process_max_rss_mb": round(rss_mb, 3),
        "memory_measure": (
            "tracemalloc peak (evaluation allocations) + resource.ru_maxrss process high-water"
            if trace_memory
            else "resource.ru_maxrss process high-water (trace_memory=true for tracemalloc peak)"
        ),
        "memory_redline_metric": "peak_tracemalloc_mb" if trace_memory else "process_max_rss_mb",
        "redlines": {
            "max_elapsed_seconds": thr.max_elapsed_seconds,
            "max_peak_memory_mb": thr.max_peak_memory_mb,
        },
        "redline_passed": not violations,
        "redline_violations": violations,
    }
    return report


def _coerce_thresholds(
    thresholds: AdjudicationThresholds | dict[str, Any] | None, payload: dict[str, Any]
) -> AdjudicationThresholds:
    if isinstance(thresholds, AdjudicationThresholds):
        return thresholds
    if isinstance(thresholds, dict):
        return AdjudicationThresholds.from_dict(thresholds)
    nested = payload.get("adjudication")
    if isinstance(nested, dict) and isinstance(nested.get("thresholds"), dict):
        return AdjudicationThresholds.from_dict(nested["thresholds"])
    if isinstance(payload.get("thresholds"), dict):
        return AdjudicationThresholds.from_dict(payload["thresholds"])
    return AdjudicationThresholds()


def run_fault_replay_file(
    input_path: str | Path,
    *,
    policy_path: str | Path | None = None,
    seed_path: str | Path | None = None,
    thresholds: AdjudicationThresholds | dict[str, Any] | None = None,
    check_invariance: bool = True,
) -> AdjudicationReport:
    """Load a scenario JSON file and run the adjudication entry."""
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("fault-replay input must be a JSON object")
    rt = load_default_runtime(policy_path=policy_path, seed_path=seed_path)
    thr = _coerce_thresholds(thresholds, payload)
    return adjudicate_payload(
        payload, runtime=rt, thresholds=thr, check_invariance=check_invariance
    )


# --------------------------------------------------------------------------- #
# Core build
# --------------------------------------------------------------------------- #
def _build_adjudication(
    payload: dict[str, Any],
    rt: AdjudicationRuntime,
    thr: AdjudicationThresholds,
    *,
    check_invariance: bool,
) -> AdjudicationReport:
    case_id, potter, batches, target_idx, relevance = _coerce_batches(payload)
    policy = rt.policy

    if not batches or not batches[target_idx][2]:
        return AdjudicationReport(
            status_code=STATUS_EMPTY_CANDIDATES,
            case_id=case_id,
            evaluated_batch_id=batches[target_idx][0] if batches else "",
            batch_count=len(batches),
            station_count=0,
            thresholds=thr,
            runtime_policy_id=policy.policy_id,
            config_hash=policy.config_hash,
            audit=_audit_block(case_id, policy, STATUS_EMPTY_CANDIDATES, [], [], []),
        )

    target_bid, target_epoch, target_rows = batches[target_idx]

    # --- Hard validation through the existing context-prep contract ----------
    prep_request = PrepContextRequest(
        request_id=case_id,
        booking_epoch=target_epoch,
        booking_end_epoch=int(payload.get("booking_end_epoch") or target_epoch + 3600),
        target_slots=max(0, int(payload.get("target_slots") or len(target_rows))),
        potter=potter,
        stations=tuple(target_rows),
    )
    prep = prepare_station_context(prep_request)
    prep_issue_by_id: dict[str, Any] = {}
    wildcard_issue = None
    for issue in prep.rejected:
        if issue.wheel_id == "*":
            wildcard_issue = issue
        else:
            prep_issue_by_id.setdefault(issue.wheel_id, issue)

    wids: list[str] = []
    seen_wids: set[str] = set()
    for row in target_rows:
        wid = str(row.get("wheel_id", "")).strip()
        if wid and wid not in seen_wids:
            seen_wids.add(wid)
            wids.append(wid)

    # Potter-level failure: nothing valid can be scored; isolate with the code.
    if wildcard_issue is not None and not prep.valid_rows:
        verdicts = tuple(
            StationAdjudication(
                wheel_id=issue.wheel_id or "*",
                verdict=VERDICT_QUARANTINED,
                reason_code=issue.reason_code,
                rule_codes=(issue.reason_code,),
                advisories=(),
                detail=issue.detail,
                evidence={"stage": "potter_context_prep", "reason_code": issue.reason_code},
                evidence_hash=canonical_hash({"stage": "prep", "code": issue.reason_code, "detail": issue.detail}),
            )
            for issue in prep.rejected
        )
        return AdjudicationReport(
            status_code=prep.status_code or "INVALID_REQUEST",
            case_id=case_id,
            evaluated_batch_id=target_bid,
            batch_count=len(batches),
            station_count=len(target_rows),
            thresholds=thr,
            runtime_policy_id=policy.policy_id,
            config_hash=policy.config_hash,
            verdicts=verdicts,
            prep_rejections=tuple(issue.to_dict() for issue in prep.rejected),
            audit=_audit_block(case_id, policy, prep.status_code, [], [], []),
        )

    # --- Panel construction: values[fi][wi] = [(batch_index, value), ...] ----
    batch_maps: list[dict[str, dict[str, Any]]] = []
    for _, _, rows in batches:
        mapping: dict[str, dict[str, Any]] = {}
        for row in rows:
            wid = str(row.get("wheel_id", "")).strip()
            if wid:
                mapping[wid] = row
        batch_maps.append(mapping)

    d = len(RAW_CHANNELS)
    w = len(wids)
    b_count = len(batches)
    values: list[list[list[tuple[int, float]]]] = [
        [[] for _ in range(w)] for _ in range(d)
    ]
    for bi in range(b_count):
        mapping = batch_maps[bi]
        for wi, wid in enumerate(wids):
            row = mapping.get(wid)
            if row is None:
                continue
            for fi, channel in enumerate(RAW_CHANNELS):
                parsed = finite_float(row.get(channel))
                if parsed is not None:
                    values[fi][wi].append((bi, parsed))

    seed_std: list[float] = []
    stats_map = {name: idx for idx, name in enumerate(rt.reference_stats.feature_names)}
    for key in SEED_STAT_KEYS:
        idx = stats_map.get(key)
        if idx is None:
            seed_std.append(DEFAULT_CHANNEL_SCALE_FLOORS[RAW_CHANNELS[len(seed_std)]] / 0.25)
        else:
            seed_std.append((max(0.0, rt.reference_stats.variances[idx])) ** 0.5)
    floor_f = [max(thr.scale_floor_fraction * seed_std[fi], 1e-9) for fi in range(d)]

    # --- Robust two-way median polish: x ≈ alpha_w + beta_b + R --------------
    alpha = [[0.0] * d for _ in range(w)]
    for wi in range(w):
        for fi in range(d):
            vals = [v for _, v in values[fi][wi]]
            alpha[wi][fi] = median(vals) if vals else 0.0

    beta = [[0.0] * d for _ in range(b_count)]
    for _polish_iter in range(2):
        for bi in range(b_count):
            for fi in range(d):
                devs: list[float] = []
                mapping = batch_maps[bi]
                for wi, wid in enumerate(wids):
                    row = mapping.get(wid)
                    if row is None:
                        continue
                    parsed = finite_float(row.get(RAW_CHANNELS[fi]))
                    if parsed is not None:
                        devs.append(parsed - alpha[wi][fi])
                beta[bi][fi] = median(devs) if devs else 0.0
        for wi in range(w):
            for fi in range(d):
                corrected = [v - beta[bi][fi] for bi, v in values[fi][wi]]
                alpha[wi][fi] = median(corrected) if corrected else alpha[wi][fi]

    # Global and target-batch robust scales per channel.
    cell_sigma = [0.0] * d
    target_sigma = [0.0] * d
    for fi in range(d):
        all_residuals: list[float] = []
        target_residuals: list[float] = []
        for wi, wid in enumerate(wids):
            for bi, v in values[fi][wi]:
                resid = v - alpha[wi][fi] - beta[bi][fi]
                all_residuals.append(resid)
                if bi == target_idx:
                    target_residuals.append(resid)
        cell_sigma[fi] = mad_sigma(all_residuals, floor=floor_f[fi])
        target_sigma[fi] = mad_sigma(target_residuals, floor=floor_f[fi])

    # Batch-to-batch jump scale on the transition into the target batch.
    jump_sigma = [0.0] * d
    if target_idx >= 1:
        prev_map = batch_maps[target_idx - 1]
        tgt_map = batch_maps[target_idx]
        for fi in range(d):
            jumps: list[float] = []
            for wid in wids:
                cur = finite_float(tgt_map.get(wid, {}).get(RAW_CHANNELS[fi]))
                prev = finite_float(prev_map.get(wid, {}).get(RAW_CHANNELS[fi]))
                if cur is not None and prev is not None:
                    jumps.append(cur - prev)
            jump_sigma[fi] = mad_sigma(jumps, floor=max(floor_f[fi], 0.5 * seed_std[fi]))

    # Target cross-sectional robust center/scale per channel.  This is the
    # primary outlier test for single-batch (no-history) envelopes and a
    # drift-immune corroborator for multi-batch panels: a common row shift moves
    # both center and values together, leaving robust z unchanged.
    cross_center = [0.0] * d
    cross_scale = [0.0] * d
    for fi, channel in enumerate(RAW_CHANNELS):
        raw_values = [
            finite_float(batch_maps[target_idx].get(wid, {}).get(channel)) for wid in wids
        ]
        raw_values = [v for v in raw_values if v is not None]
        if raw_values:
            cross_center[fi] = median(raw_values)
            cross_scale[fi] = mad_sigma(raw_values, floor=floor_f[fi])

    # --- Cross-batch trend rulings on drift-corrected series ------------------
    trend_info: dict[str, dict[int, dict[str, Any]]] = {}
    accepted_trends: list[dict[str, Any]] = []
    for wi, wid in enumerate(wids):
        trend_info[wid] = {}
        for fi, channel in enumerate(RAW_CHANNELS):
            series = values[fi][wi]
            if len(series) < 2:
                continue
            window = series[-thr.max_trend_window:]
            xs = [float(bi) for bi, _ in window]
            ys = [v - beta[bi][fi] for bi, v in window]
            tr = linear_trend(xs, ys, noise_floor=thr.trend_noise_floor_fraction * seed_std[fi])
            n_obs = int(tr["n"])
            need_persist = min(thr.trend_persist_deltas, max(0, n_obs - 1))
            accepted = (
                n_obs >= thr.trend_min_batches
                and tr["trend_z"] >= thr.trend_z
                and tr["monotonic_ratio"] >= thr.trend_monotonic_ratio
                and tr["persistent_deltas"] >= need_persist
                and abs(tr["total_change"]) >= 0.25 * seed_std[fi]
            )
            record = {**tr, "accepted": accepted, "channel": channel, "wheel_id": wid, "batches_observed": n_obs}
            trend_info[wid][fi] = record
            if accepted:
                accepted_trends.append(
                    {
                        "wheel_id": wid,
                        "channel": channel,
                        "direction": tr["direction"],
                        "slope_per_batch": round6(tr["slope"]),
                        "total_change": round6(tr["total_change"]),
                        "trend_z": round6(tr["trend_z"]),
                        "monotonic_ratio": round6(tr["monotonic_ratio"]),
                        "persistent_deltas": int(tr["persistent_deltas"]),
                        "target_follow_z": round6(tr["target_follow_z"]),
                        "batches_observed": n_obs,
                    }
                )

    # --- Target-batch row drift evidence --------------------------------------
    # Direct common-mode estimator: each wheel's target reading minus its own
    # robust baseline over PRIOR batches; the cohort median of those deviations
    # is the row-wide shift (breakdown-robust to the one splasher/trend wheel).
    row_shifts, row_shift_z = _prior_baseline_shifts(
        values, wids, d, b_count, seed_std, thr
    )
    target_shift = row_shifts[target_idx]
    target_shift_z = row_shift_z[target_idx]

    row_drift: list[dict[str, Any]] = []
    drift_detected_channels: list[str] = []
    seed_mean_map = {name: float(rt.reference_stats.means[idx]) for idx, name in enumerate(rt.reference_stats.feature_names)}
    for fi, channel in enumerate(RAW_CHANNELS):
        shift = target_shift[fi]
        drift_z = target_shift_z[fi]
        polish_shift = beta[target_idx][fi]
        target_raw_values = [
            finite_float(batch_maps[target_idx].get(wid, {}).get(channel))
            for wid in wids
        ]
        target_raw_values = [v for v in target_raw_values if v is not None]
        raw_center = median(target_raw_values) if target_raw_values else 0.0
        seed_key = SEED_STAT_KEYS[fi]
        # max_rpm is comparable to the frozen rpm_headroom mean only after
        # adding back the session potter's required_rpm.
        reference_raw_mean = seed_mean_map.get(seed_key, raw_center)
        if channel == "max_rpm":
            reference_raw_mean += potter.required_rpm
        anchor_shift = raw_center - reference_raw_mean
        detected = drift_z >= thr.row_drift_z
        if detected:
            drift_detected_channels.append(channel)
        row_drift.append(
            {
                "batch_id": target_bid,
                "channel": channel,
                "common_shift": round6(shift),
                "drift_z": round6(drift_z),
                "polish_batch_effect_beta": round6(polish_shift),
                "robust_cell_sigma": round6(cell_sigma[fi]),
                "raw_row_median": round6(raw_center),
                "frozen_reference_mean": round6(reference_raw_mean),
                "anchor_shift_vs_reference": round6(anchor_shift),
                "threshold_z": thr.row_drift_z,
                "detected": bool(detected),
                "rule_code": CODE_ROW_COMMON_DRIFT if detected else None,
            }
        )

    batch_drift_series = [
        {
            "batch_id": bid,
            "epoch": epoch,
            "shifts": {
                RAW_CHANNELS[fi]: round6(row_shifts[bi_idx][fi]) for fi in range(d)
            },
            "max_drift_z": round6(max(row_shift_z[bi_idx], default=0.0)),
        }
        for bi_idx, (bid, epoch, _) in enumerate(batches)
    ]

    # --- Per-station boundary adjudication -----------------------------------
    valid_by_id = {row.wheel_id: row for row in prep.valid_rows}
    verdicts: list[StationAdjudication] = []
    advisories_by_id: dict[str, tuple[str, ...]] = {}
    evidence_hash_by_id: dict[str, str] = {}
    decision_summary: list[tuple[str, str, str, tuple[str, ...], str]] = []

    for wi, wid in enumerate(wids):
        target_row = batch_maps[target_idx].get(wid, {})
        issue = prep_issue_by_id.get(wid)
        if wid not in valid_by_id:
            code = issue.reason_code if issue is not None else "MALFORMED_STATION_RECORD"
            detail = issue.detail if issue is not None else "station failed context preparation"
            evidence = {
                "stage": "potter_ctx_prep",
                "reason_code": code,
                "target_batch_id": target_bid,
                "detail": detail,
            }
            ehash = canonical_hash(evidence, digits=None)
            verdicts.append(
                StationAdjudication(
                    wheel_id=wid,
                    verdict=VERDICT_QUARANTINED,
                    reason_code=code,
                    rule_codes=(code,),
                    advisories=(),
                    detail=detail,
                    evidence=evidence,
                    evidence_hash=ehash,
                )
            )
            evidence_hash_by_id[wid] = ehash
            advisories_by_id[wid] = ()
            decision_summary.append((wid, VERDICT_QUARANTINED, code, (code,), ehash))
            continue

        channel_evidence: list[dict[str, Any]] = []
        spike_channels: list[str] = []
        range_channels: list[str] = []
        rule_codes: list[str] = []
        trend_channels_for_wheel: list[str] = []

        for fi, channel in enumerate(RAW_CHANNELS):
            raw_v = finite_float(target_row.get(channel))
            if raw_v is None:
                continue
            common_shift_applied = target_shift[fi]
            corrected_v = raw_v - common_shift_applied
            resid = raw_v - alpha[wi][fi] - beta[target_idx][fi]
            rz = abs(resid) / target_sigma[fi] if target_sigma[fi] > 0 else 0.0
            cross_z = (
                abs(raw_v - cross_center[fi]) / cross_scale[fi] if cross_scale[fi] > 0 else 0.0
            )

            jump_z = None
            jump_raw = None
            if target_idx >= 1:
                prev_v = finite_float(batch_maps[target_idx - 1].get(wid, {}).get(channel))
                if prev_v is not None:
                    jump_raw = raw_v - prev_v
                    if jump_sigma[fi] > 0:
                        jump_z = abs(jump_raw) / jump_sigma[fi]

            low_high = thr.physical_ranges.get(channel)
            range_violation = False
            if low_high is not None:
                lo, hi = low_high
                range_violation = corrected_v < lo or corrected_v > hi
                if range_violation:
                    range_channels.append(channel)

            tr = trend_info[wid].get(fi)
            trend_absorbs = bool(
                tr is not None
                and tr["accepted"]
                and tr["target_follow_z"] < thr.trend_target_z
            )
            if tr is not None and tr["accepted"]:
                trend_channels_for_wheel.append(channel)

            panel_spike = rz >= thr.splash_z
            cross_spike = cross_z >= thr.splash_z
            is_spike = (panel_spike or cross_spike) and not trend_absorbs
            spike_basis = (
                "panel_residual" if panel_spike else "cross_sectional_robust" if cross_spike else None
            )
            abrupt = (
                jump_z is not None
                and jump_z >= thr.jump_z
                and max(rz, cross_z) >= thr.splash_z
            )
            if is_spike:
                spike_channels.append(channel)
                if CODE_PROBE_SPLASH_JUMP not in rule_codes:
                    rule_codes.append(CODE_PROBE_SPLASH_JUMP)
            if range_violation and CODE_TELEMETRY_PHYSICAL_RANGE not in rule_codes:
                rule_codes.append(CODE_TELEMETRY_PHYSICAL_RANGE)
            if abrupt and CODE_ABRUPT_BATCH_JUMP not in rule_codes:
                rule_codes.append(CODE_ABRUPT_BATCH_JUMP)
            if trend_absorbs and CODE_GRADUAL_TREND not in rule_codes:
                rule_codes.append(CODE_GRADUAL_TREND)

            channel_evidence.append(
                {
                    "channel": channel,
                    "raw_value": round6(raw_v),
                    "common_shift_applied": round6(common_shift_applied),
                    "drift_corrected_value": round6(corrected_v),
                    "wheel_level_alpha": round6(alpha[wi][fi]),
                    "polish_batch_effect_beta": round6(beta[target_idx][fi]),
                    "idiosyncratic_residual": round6(resid),
                    "robust_residual_z": round6(rz),
                    "cross_sectional_z": round6(cross_z),
                    "batch_to_batch_jump": round6(jump_raw) if jump_raw is not None else None,
                    "jump_robust_z": round6(jump_z) if jump_z is not None else None,
                    "physical_range": list(low_high) if low_high is not None else None,
                    "physical_range_violation": bool(range_violation),
                    "splash_threshold_z": thr.splash_z,
                    "trend_accepted": bool(tr is not None and tr["accepted"]),
                    "trend_direction": tr["direction"] if tr is not None else None,
                    "trend_target_follow_z": round6(tr["target_follow_z"]) if tr is not None else None,
                    "spike_flag": bool(is_spike),
                    "spike_basis": spike_basis,
                    "trend_absorbed": bool(trend_absorbs),
                }
            )

        advisories: list[str] = []
        if drift_detected_channels:
            advisories.append(ADVISORY_ROW_DRIFT_CORRECTED)
        if trend_channels_for_wheel:
            advisories.append(ADVISORY_GRADUAL_TREND)

        quarantined = bool(spike_channels or range_channels)
        if quarantined:
            if spike_channels:
                reason_code = CODE_PROBE_SPLASH_JUMP
                detail = (
                    f"splash-jump probe {wid}: idiosyncratic robust spike on "
                    f"{', '.join(spike_channels)} (residual z >= {thr.splash_z})"
                )
            else:
                reason_code = CODE_TELEMETRY_PHYSICAL_RANGE
                detail = (
                    f"probe {wid} readings out of physical domain on "
                    f"{', '.join(range_channels)} after common-drift correction"
                )
            verdict = VERDICT_QUARANTINED
        else:
            reason_code = STATUS_OK
            if trend_channels_for_wheel:
                detail = (
                    f"station {wid} follows a sustained multi-batch {', '.join(trend_channels_for_wheel)} "
                    f"trend; target reading lies on the trend projection and stays usable"
                )
            elif drift_detected_channels:
                detail = (
                    f"station {wid} usable; batch-common drift on {', '.join(drift_detected_channels)} "
                    "was estimated robustly and removed before scoring"
                )
            else:
                detail = f"station {wid} passed cross-batch and cross-station adjudication"
            verdict = VERDICT_USABLE

        evidence = {
            "target_batch_id": target_bid,
            "decision": "QUARANTINE" if quarantined else "KEEP_USABLE",
            "primary_reason": reason_code,
            "triggered_rule_codes": list(rule_codes),
            "spike_channels": spike_channels,
            "physical_range_channels": range_channels,
            "trend_channels": trend_channels_for_wheel,
            "channels": channel_evidence,
            "competing_hypotheses": {
                "isolated_splash_z_max": round6(
                    max(
                        (max(c["robust_residual_z"], c["cross_sectional_z"]) for c in channel_evidence),
                        default=0.0,
                    )
                ),
                "gradual_trend_channels": trend_channels_for_wheel,
                "row_common_drift_channels": drift_detected_channels,
            },
            "boundary_thresholds": {
                "splash_z": thr.splash_z,
                "jump_z": thr.jump_z,
                "row_drift_z": thr.row_drift_z,
                "trend_z": thr.trend_z,
                "trend_target_z": thr.trend_target_z,
                "trend_min_batches": thr.trend_min_batches,
                "trend_monotonic_ratio": thr.trend_monotonic_ratio,
                "trend_persist_deltas": thr.trend_persist_deltas,
            },
            "rules_version": RULES_VERSION,
        }
        ehash = canonical_hash(evidence, digits=None)
        verdict_obj = StationAdjudication(
            wheel_id=wid,
            verdict=verdict,
            reason_code=reason_code,
            rule_codes=tuple(rule_codes + ([reason_code] if reason_code not in rule_codes and reason_code != STATUS_OK else [])),
            advisories=tuple(advisories),
            detail=detail,
            evidence=evidence,
            evidence_hash=ehash,
        )
        verdicts.append(verdict_obj)
        evidence_hash_by_id[wid] = ehash
        advisories_by_id[wid] = tuple(advisories)
        decision_summary.append((wid, verdict, reason_code, verdict_obj.rule_codes, ehash))

    # --- Score only usable stations with frozen batch-invariant statistics ----
    ranked: list[RankedStation] = []
    usable_ids = [v.wheel_id for v in verdicts if v.verdict == VERDICT_USABLE]
    if usable_ids:
        corrected_rows = []
        for row in prep.valid_rows:
            if row.wheel_id not in usable_ids:
                continue
            corrected_features = []
            for fi, value in enumerate(row.features):
                corrected_features.append(value - target_shift[fi])
            corrected_rows.append(replace(row, features=tuple(corrected_features)))

        norm_cfg = ClayNormConfig(eps=rt.norm_eps, freeze_reference_stats=True)
        norm_batch = normalize_batch(
            case_id,
            corrected_rows,
            reference_stats=rt.reference_stats,
            config=norm_cfg,
        )
        scored_by_id = {}
        for nrow in norm_batch.rows:
            scored = score_single_station(
                nrow,
                policy,
                ood_centroid=rt.ood_centroid,
                max_mahalanobis_sq=rt.max_mahalanobis_sq,
            )
            scored_by_id[scored.wheel_id] = (nrow, scored)

        ordered_scores = sorted(
            usable_ids,
            key=lambda wid_id: (-scored_by_id[wid_id][1].raw_logit, wid_id),
        )
        for rank, wid_id in enumerate(ordered_scores, start=1):
            nrow, scored = scored_by_id[wid_id]
            ranked.append(
                RankedStation(
                    rank=rank,
                    wheel_id=wid_id,
                    score=scored.raw_logit,
                    calibrated_prob=scored.calibrated_prob,
                    free_energy=scored.free_energy,
                    mahalanobis_sq=scored.mahalanobis_sq,
                    is_ood=scored.is_ood,
                    clay_body=nrow.clay_body,
                    bay=nrow.bay,
                    kiln_zone=nrow.kiln_zone,
                    z_features=nrow.z_features,
                    advisories=advisories_by_id.get(wid_id, ()),
                    diagnostic_flags=scored.diagnostic_flags,
                    evidence_hash=evidence_hash_by_id.get(wid_id, ""),
                )
            )

    # --- Optional offline metrics over the adjudicated ranking ---------------
    evaluation = None
    if relevance:
        clay_by_id = {r.wheel_id: r.clay_body for r in prep.valid_rows}
        eval_case = EvalQueryCase(
            query_id=case_id,
            ranked_wheel_ids=tuple(item.wheel_id for item in ranked),
            ranked_clay_bodies=tuple(clay_by_id.get(item.wheel_id, "unknown") for item in ranked),
            relevance_grades=relevance,
        )
        evaluation = evaluate_ranking_suite([eval_case], k=rt.eval_k).to_dict()

    # --- Order-invariance audit: re-run with quarantined probes removed ------
    invariance_audit: dict[str, Any]
    quarantined_ids = [v.wheel_id for v in verdicts if v.verdict == VERDICT_QUARANTINED]
    if check_invariance and quarantined_ids:
        reduced_payload = _remove_wheels_from_payload(payload, quarantined_ids)
        inner = _build_adjudication(reduced_payload, rt, thr, check_invariance=False)
        outer_order = [item.wheel_id for item in ranked]
        inner_order = inner.ranking_ids
        outer_scores = {item.wheel_id: item.score for item in ranked}
        inner_scores = {item.wheel_id: item.score for item in inner.usable}
        shared = [wid_id for wid_id in outer_order if wid_id in inner_scores]
        max_delta = max(
            (abs(outer_scores[wid_id] - inner_scores[wid_id]) for wid_id in shared),
            default=0.0,
        )
        inner_orders = list(inner_order)
        del inner  # release the second full evidence tree before building the report
        invariance_audit = {
            "checked": True,
            "order_preserved": outer_order == inner_orders,
            "shared_wheel_count": len(shared),
            "outer_order": outer_order,
            "leave_quarantined_out_order": inner_orders,
            "max_score_delta": round6(max_delta),
            "quarantined_ids": quarantined_ids,
            "guarantee": (
                "scoring uses frozen per-station statistics; robust drift boundary is "
                "median-based and the quarantined probe is excluded before scoring"
            ),
        }
    else:
        invariance_audit = {
            "checked": False,
            "order_preserved": True,
            "reason": "NO_QUARANTINED_STATIONS" if not quarantined_ids else "DISABLED",
            "quarantined_ids": quarantined_ids,
        }

    status_code = STATUS_OK if prep.status_code == STATUS_OK else prep.status_code
    audit = _audit_block(case_id, policy, status_code, decision_summary, [r["channel"] for r in row_drift if r["detected"]], accepted_trends)
    return AdjudicationReport(
        status_code=status_code,
        case_id=case_id,
        evaluated_batch_id=target_bid,
        batch_count=len(batches),
        station_count=len(wids),
        thresholds=thr,
        runtime_policy_id=policy.policy_id,
        config_hash=policy.config_hash,
        usable=tuple(ranked),
        verdicts=tuple(verdicts),
        row_drift=tuple(row_drift),
        batch_drift_series=tuple(batch_drift_series),
        trends=tuple(accepted_trends),
        invariance_audit=invariance_audit,
        audit=audit,
        evaluation=evaluation,
        prep_rejections=tuple(issue.to_dict() for issue in prep.rejected),
    )


def _audit_block(
    case_id: str,
    policy: Any,
    status_code: str,
    decision_summary: Sequence[tuple[str, str, str, tuple[str, ...], str]],
    drift_channels: Sequence[str],
    trends: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    fingerprint_payload = {
        "case_id": case_id,
        "status_code": status_code,
        "policy_id": policy.policy_id,
        "config_hash": policy.config_hash,
        "decisions": [
            {"wheel_id": wid, "verdict": verdict, "reason_code": reason, "rule_codes": list(rules), "evidence_hash": ehash}
            for wid, verdict, reason, rules, ehash in decision_summary
        ],
        "drift_channels": list(drift_channels),
        "trends": [{"wheel_id": t["wheel_id"], "channel": t["channel"], "direction": t["direction"]} for t in trends],
    }
    return {
        "engine": "pottery_wheel_rank.telemetry_adjudicator",
        "rules_version": RULES_VERSION,
        "policy_id": policy.policy_id,
        "config_hash": policy.config_hash,
        "evidence_algorithm": "sha256(canonical_json(evidence))[:16]",
        "adjudication_hash": canonical_hash(fingerprint_payload, digits=None),
        "deterministic": True,
        "feature_order": list(FEATURE_ORDER),
    }


# --------------------------------------------------------------------------- #
# Bench and fuzz entry points (used by `cli bench` / `cli fuzz`)
# --------------------------------------------------------------------------- #
def run_bench(
    *,
    stations: int = 3000,
    batches: int = 10,
    seed: int = 2611,
    max_elapsed_seconds: float = 10.0,
    max_peak_memory_mb: float = 256.0,
    inject_faults: bool = True,
) -> dict[str, Any]:
    """Generate a large full-class batch and gate it against time/memory red lines."""
    payload = generate_full_class_scenario(
        seed=seed,
        station_count=stations,
        batch_count=batches,
        inject_drift=inject_faults,
        inject_splash=inject_faults,
        inject_trend=inject_faults,
    )
    thr = AdjudicationThresholds(
        max_elapsed_seconds=max_elapsed_seconds,
        max_peak_memory_mb=max_peak_memory_mb,
    )
    report = adjudicate_payload(payload, thresholds=thr)
    perf = report.performance
    injected = payload["scenario"]["injected"]
    splash_id = injected["splash_probe"]
    trend_id = injected["trend_wheel"]
    quarantined = set(report.quarantined_ids)
    functional = {
        "splash_probe_quarantined": (splash_id in quarantined) if splash_id else None,
        "trend_wheel_kept_usable": (trend_id in report.ranking_ids) if trend_id else None,
        "invariance_order_preserved": bool(report.invariance_audit.get("order_preserved")),
        "usable_count_matches": len(report.ranking_ids) == stations - len(quarantined),
        "no_extra_quarantine": quarantined <= {splash_id} if splash_id else True,
    }
    ok = (
        report.status_code == STATUS_OK
        and perf["redline_passed"]
        and all(value is not False for value in functional.values())
    )
    return {
        "mode": "bench",
        "ok": ok,
        "seed": seed,
        "stations": stations,
        "batches": batches,
        "station_batch_observations": stations * batches,
        "elapsed_seconds": perf["elapsed_seconds"],
        "peak_tracemalloc_mb": perf["peak_tracemalloc_mb"],
        "process_max_rss_mb": perf["process_max_rss_mb"],
        "memory_redline_metric": perf["memory_redline_metric"],
        "redlines": perf["redlines"],
        "redline_passed": perf["redline_passed"],
        "redline_violations": perf["redline_violations"],
        "quarantined_ids": report.quarantined_ids,
        "usable_count": len(report.ranking_ids),
        "top_ranked": report.ranking_ids[:5],
        "functional_checks": functional,
        "adjudication_hash": report.audit.get("adjudication_hash"),
    }


def run_fuzz(
    *,
    cases: int = 24,
    seed_base: int = 2611,
    stations: int = 24,
    batches: int = 6,
) -> dict[str, Any]:
    """Run randomized adversarial replays and verify the core invariants."""
    import random

    details: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    passed = 0
    for i in range(max(1, cases)):
        case_seed = seed_base + i * 7919
        rng = random.Random(case_seed ^ 0x5EED)
        case_batches = rng.choice([4, 5, 6, 8]) if batches == 6 else batches
        case_stations = max(8, stations + rng.choice([-6, 0, 8]))
        flags = i % 4
        inject_drift = flags != 1
        inject_splash = flags != 2
        inject_trend = flags != 3
        try:
            payload = generate_full_class_scenario(
                seed=case_seed,
                station_count=case_stations,
                batch_count=case_batches,
                inject_drift=inject_drift,
                inject_splash=inject_splash,
                inject_trend=inject_trend,
                drift_scale=rng.uniform(0.6, 1.7),
                noise_scale=rng.uniform(0.6, 1.6),
                splash_target_moisture_jump=rng.uniform(22.0, 46.0),
                splash_target_torque_jump=rng.uniform(10.0, 22.0),
                trend_torque_slope=rng.uniform(0.7, 1.5),
                trend_moisture_slope=rng.uniform(-1.25, -0.55),
                case_id=f"fuzz-{i:03d}",
            )
            report = adjudicate_payload(payload)
            injected = payload["scenario"]["injected"]
            qids = set(report.quarantined_ids)
            checks = {
                "completed": report.status_code == STATUS_OK,
                "invariance_order_preserved": bool(report.invariance_audit.get("order_preserved")),
            }
            if inject_splash:
                checks["splash_quarantined"] = injected["splash_probe"] in qids
            if inject_trend:
                checks["trend_kept_usable"] = injected["trend_wheel"] in report.ranking_ids
            if inject_drift:
                checks["drift_detected"] = any(d["detected"] for d in report.row_drift)
            case_ok = all(checks.values())
            detail = {
                "case": i,
                "seed": case_seed,
                "stations": case_stations,
                "batches": case_batches,
                "ok": case_ok,
                "checks": checks,
                "quarantined": report.quarantined_ids,
                "elapsed_seconds": report.performance.get("elapsed_seconds"),
            }
            details.append(detail)
            if case_ok:
                passed += 1
            else:
                failures.append(detail)
        except Exception as exc:  # noqa: BLE001 - fuzz records every failure class
            failure = {"case": i, "seed": case_seed, "ok": False, "exception": f"{type(exc).__name__}: {exc}"}
            failures.append(failure)
            details.append(failure)

    return {
        "mode": "fuzz",
        "cases": max(1, cases),
        "passed": passed,
        "failed": len(failures),
        "ok": not failures,
        "seed_base": seed_base,
        "failures": failures,
        "case_results": details,
    }
