"""Contracts for cross-batch telemetry fault adjudication and replay evaluation.

The adjudicator sits in front of the existing ranking engine and answers the
full-class-day question with the *same* batch readings:

* which station probes are trustworthy enough to enter scoring (``USABLE``);
* which probes must be isolated (``QUARANTINED``) with rule codes and evidence;
* how the row-common drift, single-probe splash jumps, and multi-batch gradual
  kiln-drying trends were bounded, plus deterministic evidence fingerprints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pottery_wheel_rank.clay_welford_norm.contracts import ClayNormStats
from pottery_wheel_rank.studio_policy_vault.contracts import StudioPolicySnapshot

# Verdict vocabulary ---------------------------------------------------------
VERDICT_USABLE = "USABLE"
VERDICT_QUARANTINED = "QUARANTINED"

# Reason / rule codes (new codes keep the existing diagnostic vocabulary style)
CODE_PROBE_SPLASH_JUMP = "PROBE_SPLASH_JUMP"
CODE_TELEMETRY_PHYSICAL_RANGE = "TELEMETRY_PHYSICAL_RANGE"
CODE_ABRUPT_BATCH_JUMP = "ABRUPT_BATCH_JUMP"
CODE_ROW_COMMON_DRIFT = "ROW_COMMON_DRIFT"
CODE_GRADUAL_TREND = "GRADUAL_TREND"

# Advisory flags attached to usable stations
ADVISORY_ROW_DRIFT_CORRECTED = "ROW_COMMON_DRIFT_CORRECTED"
ADVISORY_GRADUAL_TREND = "GRADUAL_TREND"

STATUS_OK = "OK"
STATUS_EMPTY_CANDIDATES = "EMPTY_CANDIDATES"

# Raw telemetry channels in panel order. Index i maps to FEATURE_ORDER[i] for
# scoring: channel 0 ``max_rpm`` feeds the derived ``rpm_headroom`` feature
# (max_rpm - required_rpm); channels 1..5 share their names with FEATURE_ORDER.
RAW_CHANNELS: tuple[str, ...] = (
    "max_rpm",
    "clay_moisture_pct",
    "clay_shrinkage_pct",
    "wheel_torque_nm",
    "distance_to_sink_m",
    "historical_finish_rate",
)

SEED_STAT_KEYS: tuple[str, ...] = (
    "rpm_headroom",
    "clay_moisture_pct",
    "clay_shrinkage_pct",
    "wheel_torque_nm",
    "distance_to_sink_m",
    "historical_finish_rate",
)

# Physical domains from docs/SPEC.md section 1.1 (percent / ratio channels).
DEFAULT_PHYSICAL_RANGES: dict[str, tuple[float, float]] = {
    "clay_moisture_pct": (12.0, 38.0),
    "clay_shrinkage_pct": (3.0, 22.0),
    "historical_finish_rate": (0.0, 1.0),
}

# Fallback robust-scale floors (raw units) when no frozen seed stats are given.
DEFAULT_CHANNEL_SCALE_FLOORS: dict[str, float] = {
    "max_rpm": 8.0,
    "clay_moisture_pct": 0.6,
    "clay_shrinkage_pct": 0.3,
    "wheel_torque_nm": 1.05,
    "distance_to_sink_m": 0.5,
    "historical_finish_rate": 0.02,
}

RULES_VERSION = "telemetry-adjudicator-1.0.0"


@dataclass(frozen=True)
class AdjudicationThresholds:
    """Tunable boundary between loose filtering and tight trend-blind filtering.

    All z-scores are robust (median / MAD with the usual 1.4826 consistency
    factor) so a single splash probe or a single drifting row cannot move the
    boundary by itself.
    """

    #: robust residual z above which an idiosyncratic target cell is a splash candidate
    splash_z: float = 6.0
    #: robust z of the batch-to-batch jump corroborating a splash ("跳变")
    jump_z: float = 5.0
    #: robust z of the target-batch common row shift that labels ROW_COMMON_DRIFT
    row_drift_z: float = 3.0
    #: minimum observed batches for a cross-batch trend ruling
    trend_min_batches: int = 4
    #: total projected trend move divided by detrended robust noise
    trend_z: float = 3.0
    #: minimum fraction of consecutive deltas sharing the trend sign
    trend_monotonic_ratio: float = 0.7
    #: consecutive same-sign final deltas required for persistence
    trend_persist_deltas: int = 3
    #: target point deviation from the trend line (robust z) below which the
    #: trend is considered to explain/absorb the target reading
    trend_target_z: float = 4.0
    #: MAD scale floor as a fraction of the frozen seed std per channel
    scale_floor_fraction: float = 0.25
    #: detrended trend-noise floor as a fraction of the frozen seed std
    trend_noise_floor_fraction: float = 0.10
    #: keep at most this many trailing batches when fitting a trend
    max_trend_window: int = 12
    #: performance red lines for the evaluation entry itself
    max_elapsed_seconds: float = 10.0
    max_peak_memory_mb: float = 256.0
    physical_ranges: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_PHYSICAL_RANGES)
    )

    @classmethod
    def from_dict(cls, raw: Any) -> "AdjudicationThresholds":
        if not isinstance(raw, dict):
            return cls()
        redlines = raw.get("redlines") if isinstance(raw.get("redlines"), dict) else {}
        ranges_raw = raw.get("physical_ranges")
        ranges = dict(DEFAULT_PHYSICAL_RANGES)
        if isinstance(ranges_raw, dict):
            for key, span in ranges_raw.items():
                if isinstance(span, (list, tuple)) and len(span) == 2:
                    ranges[str(key)] = (float(span[0]), float(span[1]))
        float_keys = {
            "splash_z",
            "jump_z",
            "row_drift_z",
            "trend_z",
            "trend_monotonic_ratio",
            "trend_target_z",
            "scale_floor_fraction",
            "trend_noise_floor_fraction",
        }
        int_keys = {
            "trend_min_batches",
            "trend_persist_deltas",
            "max_trend_window",
        }
        kwargs: dict[str, Any] = {"physical_ranges": ranges}
        for key in float_keys:
            if key in raw and raw[key] is not None:
                kwargs[key] = float(raw[key])
        for key in int_keys:
            if key in raw and raw[key] is not None:
                kwargs[key] = int(raw[key])
        for key in ("max_elapsed_seconds", "max_peak_memory_mb"):
            if key in raw and raw[key] is not None:
                kwargs[key] = float(raw[key])
            elif key in redlines and redlines[key] is not None:
                kwargs[key] = float(redlines[key])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "splash_z": self.splash_z,
            "jump_z": self.jump_z,
            "row_drift_z": self.row_drift_z,
            "trend_min_batches": self.trend_min_batches,
            "trend_z": self.trend_z,
            "trend_monotonic_ratio": self.trend_monotonic_ratio,
            "trend_persist_deltas": self.trend_persist_deltas,
            "trend_target_z": self.trend_target_z,
            "scale_floor_fraction": self.scale_floor_fraction,
            "trend_noise_floor_fraction": self.trend_noise_floor_fraction,
            "max_trend_window": self.max_trend_window,
            "max_elapsed_seconds": self.max_elapsed_seconds,
            "max_peak_memory_mb": self.max_peak_memory_mb,
            "physical_ranges": {k: [v[0], v[1]] for k, v in sorted(self.physical_ranges.items())},
        }


@dataclass(frozen=True)
class AdjudicationRuntime:
    """Scoring runtime: active policy snapshot plus frozen normalization stats."""

    policy: StudioPolicySnapshot
    reference_stats: ClayNormStats
    norm_eps: float = 1e-8
    ood_centroid: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    max_mahalanobis_sq: float = 18.0
    eval_k: int = 5


@dataclass(frozen=True)
class RankedStation:
    """One usable station with its adjudicated score and rank."""

    rank: int
    wheel_id: str
    score: float
    calibrated_prob: float
    free_energy: float
    mahalanobis_sq: float
    is_ood: bool
    clay_body: str
    bay: str
    kiln_zone: str
    z_features: tuple[float, ...]
    advisories: tuple[str, ...]
    diagnostic_flags: tuple[str, ...]
    evidence_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "wheel_id": self.wheel_id,
            "score": round(self.score, 9),
            "calibrated_prob": round(self.calibrated_prob, 9),
            "free_energy": round(self.free_energy, 6),
            "mahalanobis_sq": round(self.mahalanobis_sq, 6),
            "is_ood": self.is_ood,
            "clay_body": self.clay_body,
            "bay": self.bay,
            "kiln_zone": self.kiln_zone,
            "z_features": [round(v, 6) for v in self.z_features],
            "advisories": list(self.advisories),
            "diagnostic_flags": list(self.diagnostic_flags),
            "evidence_hash": self.evidence_hash,
        }


@dataclass(frozen=True)
class StationAdjudication:
    """Per-station verdict with the rule evidence that justifies it."""

    wheel_id: str
    verdict: str
    reason_code: str
    rule_codes: tuple[str, ...]
    advisories: tuple[str, ...]
    detail: str
    evidence: dict[str, Any]
    evidence_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "wheel_id": self.wheel_id,
            "verdict": self.verdict,
            "reason_code": self.reason_code,
            "rule_codes": list(self.rule_codes),
            "advisories": list(self.advisories),
            "detail": self.detail,
            "evidence": self.evidence,
            "evidence_hash": self.evidence_hash,
        }


@dataclass
class AdjudicationReport:
    """Full reviewable result of one fault-replay evaluation entry."""

    status_code: str
    case_id: str
    evaluated_batch_id: str
    batch_count: int
    station_count: int
    thresholds: AdjudicationThresholds
    runtime_policy_id: str
    config_hash: str
    usable: tuple[RankedStation, ...] = ()
    verdicts: tuple[StationAdjudication, ...] = ()
    row_drift: tuple[dict[str, Any], ...] = ()
    batch_drift_series: tuple[dict[str, Any], ...] = ()
    trends: tuple[dict[str, Any], ...] = ()
    invariance_audit: dict[str, Any] = field(default_factory=dict)
    audit: dict[str, Any] = field(default_factory=dict)
    performance: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] | None = None
    prep_rejections: tuple[dict[str, Any], ...] = ()

    @property
    def ranking_ids(self) -> list[str]:
        return [item.wheel_id for item in self.usable]

    @property
    def quarantined_verdicts(self) -> list[StationAdjudication]:
        return [v for v in self.verdicts if v.verdict == VERDICT_QUARANTINED]

    @property
    def quarantined_ids(self) -> list[str]:
        return [v.wheel_id for v in self.quarantined_verdicts]

    def to_dict(self) -> dict[str, Any]:
        verdicts = [v.to_dict() for v in self.verdicts]
        quarantined = [v.to_dict() for v in self.quarantined_verdicts]
        usable = [u.to_dict() for u in self.usable]
        watchlist = [
            {
                "wheel_id": u.wheel_id,
                "rank": u.rank,
                "score": round(u.score, 9),
                "advisories": list(u.advisories),
                "trend_channels": [
                    {
                        k: t[k]
                        for k in (
                            "channel",
                            "direction",
                            "slope_per_batch",
                            "total_change",
                            "trend_z",
                            "monotonic_ratio",
                            "persistent_deltas",
                            "batches_observed",
                        )
                    }
                    for t in self.trends
                    if t.get("wheel_id") == u.wheel_id
                ],
                "trend": next(
                    (
                        {
                            k: t[k]
                            for k in (
                                "channel",
                                "direction",
                                "slope_per_batch",
                                "total_change",
                                "trend_z",
                                "monotonic_ratio",
                                "persistent_deltas",
                                "batches_observed",
                            )
                        }
                        for t in self.trends
                        if t.get("wheel_id") == u.wheel_id
                    ),
                    None,
                ),
                "evidence_hash": u.evidence_hash,
            }
            for u in self.usable
            if ADVISORY_GRADUAL_TREND in u.advisories
        ]
        return {
            "status_code": self.status_code,
            "case_id": self.case_id,
            "evaluated_batch_id": self.evaluated_batch_id,
            "batch_count": self.batch_count,
            "station_count": self.station_count,
            "usable_count": len(usable),
            "quarantined_count": len(quarantined),
            "watchlist_count": len(watchlist),
            "thresholds": self.thresholds.to_dict(),
            "policy_id": self.runtime_policy_id,
            "config_hash": self.config_hash,
            "ranking": self.ranking_ids,
            "usable": usable,
            "scores": [
                {"wheel_id": u.wheel_id, "rank": u.rank, "score": round(u.score, 9)} for u in self.usable
            ],
            "verdicts": verdicts,
            "quarantined": quarantined,
            # Wording aliases for the brief's "哪些可用、哪些隔离" contract.
            "isolated": quarantined,
            "watchlist": watchlist,
            "row_drift": list(self.row_drift),
            "batch_drift_series": list(self.batch_drift_series),
            "trends": list(self.trends),
            "invariance_audit": self.invariance_audit,
            "audit": self.audit,
            "performance": self.performance,
            "evaluation": self.evaluation,
            "prep_rejections": list(self.prep_rejections),
        }
