"""Deterministic full-class-day fault scenarios for replay, bench, and fuzz.

The generator encodes the exact operational story from the evaluation brief:

* a full class day with several chronological batches of the same wheel cohort;
* a **row-common drift** applied to every probe in later batches (whole-row
  sensor baseline shift, here on ``clay_moisture_pct``);
* one **splash-jump probe** (``W-SPLASH-07``) with an intermittent mid-day jump
  and a violent target-batch splash on moisture/torque;
* one **kiln-drying trend wheel** (``W-KILN-TREND``) whose torque rises and
  moisture falls steadily across consecutive batches (gradual water loss from
  nearby electric-kiln baking) — a sustained trend, not an isolated glitch.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from pottery_wheel_rank.potter_ctx_prep.contracts import KNOWN_CLAY_BODIES

# Deterministic display order (matches configs/studio_policy.json quota weights).
CLAY_BODY_ORDER: tuple[str, ...] = (
    "kaolin_porcelain",
    "zisha_clay",
    "stoneware",
    "terracotta",
    "black_clay",
)
assert set(CLAY_BODY_ORDER) == set(KNOWN_CLAY_BODIES)

SPLASH_WHEEL_ID = "W-SPLASH-07"
TREND_WHEEL_ID = "W-KILN-TREND"

_EPOCH0 = 1765105200  # fictional studio class-day morning (same timeline as samples)
_BATCH_STEP_SECONDS = 1800

# Per-channel benign noise scales (raw units).
_NOISE_SCALE: dict[str, float] = {
    "max_rpm": 3.0,
    "clay_moisture_pct": 0.25,
    "clay_shrinkage_pct": 0.15,
    "wheel_torque_nm": 0.35,
    "distance_to_sink_m": 0.15,
    "historical_finish_rate": 0.008,
}

# Deterministic baseline profiles for ordinary wheels (kept inside SPEC domains).
_NORMAL_BASE_PROFILES: tuple[dict[str, float], ...] = (
    {"max_rpm": 280.0, "clay_moisture_pct": 24.8, "clay_shrinkage_pct": 11.4, "wheel_torque_nm": 22.5, "distance_to_sink_m": 2.4, "historical_finish_rate": 0.92},
    {"max_rpm": 260.0, "clay_moisture_pct": 21.2, "clay_shrinkage_pct": 8.6, "wheel_torque_nm": 24.0, "distance_to_sink_m": 4.1, "historical_finish_rate": 0.89},
    {"max_rpm": 270.0, "clay_moisture_pct": 24.2, "clay_shrinkage_pct": 11.0, "wheel_torque_nm": 21.0, "distance_to_sink_m": 3.0, "historical_finish_rate": 0.90},
    {"max_rpm": 250.0, "clay_moisture_pct": 23.0, "clay_shrinkage_pct": 9.8, "wheel_torque_nm": 20.5, "distance_to_sink_m": 5.2, "historical_finish_rate": 0.87},
    {"max_rpm": 230.0, "clay_moisture_pct": 25.1, "clay_shrinkage_pct": 9.2, "wheel_torque_nm": 17.5, "distance_to_sink_m": 6.4, "historical_finish_rate": 0.84},
    {"max_rpm": 255.0, "clay_moisture_pct": 20.8, "clay_shrinkage_pct": 8.4, "wheel_torque_nm": 23.2, "distance_to_sink_m": 3.8, "historical_finish_rate": 0.88},
    {"max_rpm": 245.0, "clay_moisture_pct": 22.6, "clay_shrinkage_pct": 10.5, "wheel_torque_nm": 19.8, "distance_to_sink_m": 4.9, "historical_finish_rate": 0.85},
    {"max_rpm": 265.0, "clay_moisture_pct": 24.5, "clay_shrinkage_pct": 11.2, "wheel_torque_nm": 20.0, "distance_to_sink_m": 3.6, "historical_finish_rate": 0.86},
    {"max_rpm": 240.0, "clay_moisture_pct": 22.8, "clay_shrinkage_pct": 10.1, "wheel_torque_nm": 18.6, "distance_to_sink_m": 5.8, "historical_finish_rate": 0.82},
    {"max_rpm": 275.0, "clay_moisture_pct": 23.9, "clay_shrinkage_pct": 10.8, "wheel_torque_nm": 21.8, "distance_to_sink_m": 2.8, "historical_finish_rate": 0.91},
)

_BAYS = ("north_window", "west_wall", "center_island", "east_corner", "south_bench", "north_alcove", "east_bench", "west_bench", "south_wall", "kids_corner")
_ZONES = ("north_bay", "west_bay", "north_bay", "east_bay", "south_bay", "north_bay", "east_bay", "west_bay", "south_bay", "south_bay")


def _default_drift_schedule(batch_count: int, scale: float) -> list[float]:
    """Ramp the common row drift in from the middle of the class day."""
    start = max(1, batch_count // 3)
    span = max(1, batch_count - start)
    return [0.0 if i < start else round(3.3 * scale * (i - start + 1) / span, 6) for i in range(batch_count)]


def generate_full_class_scenario(
    *,
    seed: int = 2611,
    station_count: int = 12,
    batch_count: int = 6,
    drift_schedule: Sequence[float] | None = None,
    drift_channel: str = "clay_moisture_pct",
    drift_scale: float = 1.0,
    inject_drift: bool = True,
    inject_splash: bool = True,
    inject_trend: bool = True,
    splash_wheel_id: str = SPLASH_WHEEL_ID,
    trend_wheel_id: str = TREND_WHEEL_ID,
    splash_target_moisture_jump: float = 34.0,
    splash_target_torque_jump: float = 17.0,
    splash_early_moisture_jump: float = 13.0,
    splash_early_torque_jump: float = 6.0,
    splash_early_batch_index: int | None = None,
    trend_torque_slope: float = 1.15,
    trend_moisture_slope: float = -0.85,
    noise_scale: float = 1.0,
    case_id: str = "req-full-class-fault-replay",
) -> dict[str, Any]:
    """Build a self-contained adjudication envelope (same shape as studio batches)."""
    if station_count < 3:
        raise ValueError("station_count must be at least 3 (two special probes plus one normal)")
    if batch_count < 2:
        raise ValueError("batch_count must be at least 2")

    rng = random.Random(seed)
    normal_count = station_count - 2
    if drift_schedule is None:
        schedule = _default_drift_schedule(batch_count, drift_scale if inject_drift else 0.0)
    else:
        schedule = [float(v) * drift_scale for v in schedule]
    if not inject_drift:
        schedule = [0.0] * batch_count

    early_idx = splash_early_batch_index
    if early_idx is None:
        early_idx = min(3, batch_count - 2)

    # --- Stable per-wheel profiles -------------------------------------------
    wheels: list[dict[str, Any]] = []
    for i in range(normal_count):
        base = dict(_NORMAL_BASE_PROFILES[i % len(_NORMAL_BASE_PROFILES)])
        # Spread large cohorts deterministically around the curated profiles.
        if i >= len(_NORMAL_BASE_PROFILES):
            jitter = rng.uniform(-1.0, 1.0)
            for key in base:
                base[key] += jitter * _NOISE_SCALE[key] * 4.0
        clay = CLAY_BODY_ORDER[i % len(CLAY_BODY_ORDER)]
        wheels.append(
            {
                "wheel_id": f"W-{i + 1:03d}",
                "bay": _BAYS[i % len(_BAYS)],
                "kiln_zone": _ZONES[i % len(_ZONES)],
                "clay_body": clay,
                "_base": base,
            }
        )

    splash_profile = {
        "max_rpm": 245.0,
        "clay_moisture_pct": 22.6,
        "clay_shrinkage_pct": 10.5,
        "wheel_torque_nm": 19.8,
        "distance_to_sink_m": 4.9,
        "historical_finish_rate": 0.85,
    }
    trend_profile = {
        "max_rpm": 250.0,
        "clay_moisture_pct": 24.6,
        "clay_shrinkage_pct": 9.8,
        "wheel_torque_nm": 19.0,
        "distance_to_sink_m": 5.2,
        "historical_finish_rate": 0.87,
    }
    wheels.append(
        {
            "wheel_id": splash_wheel_id,
            "bay": "slurry_splash_corner",
            "kiln_zone": "south_bay",
            "clay_body": "black_clay",
            "_base": splash_profile,
            "_role": "splash_probe",
        }
    )
    wheels.append(
        {
            "wheel_id": trend_wheel_id,
            "bay": "kiln_drying_rack",
            "kiln_zone": "east_bay",
            "clay_body": "stoneware",
            "_base": trend_profile,
            "_role": "kiln_trend",
        }
    )

    channels = tuple(_NOISE_SCALE.keys())
    batches: list[dict[str, Any]] = []
    for b in range(batch_count):
        epoch = _EPOCH0 + b * _BATCH_STEP_SECONDS
        rows: list[dict[str, Any]] = []
        for wheel in wheels:
            base = wheel["_base"]
            row: dict[str, Any] = {
                "wheel_id": wheel["wheel_id"],
                "bay": wheel["bay"],
                "kiln_zone": wheel["kiln_zone"],
                "clay_body": wheel["clay_body"],
            }
            for ch in channels:
                value = base[ch] + rng.uniform(-1.0, 1.0) * _NOISE_SCALE[ch] * noise_scale
                row[ch] = round(value, 4)

            role = wheel.get("_role")
            # Cross-batch gradual kiln-baking water loss / stiffening trend.
            if inject_trend and role == "kiln_trend":
                row["clay_moisture_pct"] = round(
                    row["clay_moisture_pct"] + trend_moisture_slope * b, 4
                )
                row["wheel_torque_nm"] = round(
                    row["wheel_torque_nm"] + trend_torque_slope * b, 4
                )

            # Whole-row common drift (same additive sensor baseline shift for
            # every probe in this batch).
            if inject_drift and drift_channel in row:
                row[drift_channel] = round(row[drift_channel] + schedule[b], 4)

            # Single-probe slurry splash jumps (intermittent mid-day + violent
            # jump in the evaluated target batch).
            if inject_splash and role == "splash_probe":
                if b == early_idx:
                    row["clay_moisture_pct"] = round(
                        row["clay_moisture_pct"] + splash_early_moisture_jump, 4
                    )
                    row["wheel_torque_nm"] = round(
                        row["wheel_torque_nm"] + splash_early_torque_jump, 4
                    )
                if b == batch_count - 1:
                    row["clay_moisture_pct"] = round(
                        row["clay_moisture_pct"] + splash_target_moisture_jump, 4
                    )
                    row["wheel_torque_nm"] = round(
                        row["wheel_torque_nm"] + splash_target_torque_jump, 4
                    )

            rows.append(row)

        batches.append(
            {
                "batch_id": f"B{b + 1:02d}",
                "epoch": epoch,
                "readings": rows,
            }
        )

    target_epoch = batches[-1]["epoch"]
    return {
        "request_id": case_id,
        "case_id": case_id,
        "booking_epoch": target_epoch,
        "booking_end_epoch": target_epoch + 3600,
        "target_slots": min(8, station_count),
        "potter": {
            "potter_id": "potter-fullclass-01",
            "skill_tier": "intermediate",
            "preferred_clay": "kaolin_porcelain",
            "throw_weight_g": 1650.0,
            "required_rpm": 140.0,
            "vessel_form": "mixed_class_session",
        },
        "target_batch_id": batches[-1]["batch_id"],
        "batches": batches,
        "stations": [dict(r) for r in batches[-1]["readings"]],
        "scenario": {
            "kind": "full_class_row_drift_splash_cross_batch_trend",
            "seed": seed,
            "station_count": station_count,
            "batch_count": batch_count,
            "injected": {
                "row_drift": inject_drift,
                "drift_channel": drift_channel if inject_drift else None,
                "drift_schedule": list(schedule) if inject_drift else [],
                "splash_probe": splash_wheel_id if inject_splash else None,
                "splash_early_batch": batches[early_idx]["batch_id"] if inject_splash else None,
                "trend_wheel": trend_wheel_id if inject_trend else None,
                "trend_channels": ["clay_moisture_pct", "wheel_torque_nm"] if inject_trend else [],
            },
        },
    }


def attach_relevance_for_ranking(
    payload: dict[str, Any],
    ranking_ids: Sequence[str],
    grades: Sequence[float] = (3.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0),
) -> dict[str, Any]:
    """Set ``relevance_grades`` for the top ``len(grades)`` ranked stations."""
    relevance: dict[str, float] = {}
    for idx, wheel_id in enumerate(ranking_ids[: len(grades)]):
        relevance[str(wheel_id)] = float(grades[idx])
    payload["relevance_grades"] = relevance
    return payload
