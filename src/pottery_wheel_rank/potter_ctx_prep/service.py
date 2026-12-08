"""Validation, sanitization, and feature extraction for pottery wheel stations."""

from __future__ import annotations

import math
from typing import Any

from pottery_wheel_rank.potter_ctx_prep.contracts import (
    KNOWN_CLAY_BODIES,
    PotterProfile,
    PrepContextRequest,
    PrepContextResult,
    RejectedStationIssue,
    StationFeatureRow,
)

SKILL_TORQUE_FACTOR: dict[str, float] = {
    "beginner": 0.85,
    "intermediate": 1.0,
    "advanced": 1.15,
    "master": 1.25,
}


def _safe_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _validate_potter(potter: PotterProfile) -> str | None:
    if not potter.potter_id:
        return "INVALID_POTTER_ID"
    if not math.isfinite(potter.throw_weight_g) or potter.throw_weight_g <= 0.0:
        return "INVALID_THROW_WEIGHT"
    if not math.isfinite(potter.required_rpm) or potter.required_rpm <= 0.0:
        return "INVALID_REQUIRED_RPM"
    return None


def _parse_station_row(
    raw: dict[str, Any],
    potter: PotterProfile,
    seen_ids: set[str],
) -> tuple[StationFeatureRow | None, RejectedStationIssue | None]:
    wheel_id = str(raw.get("wheel_id", "")).strip()
    if not wheel_id:
        return None, RejectedStationIssue("", "MISSING_WHEEL_ID", "wheel_id is empty")
    if wheel_id in seen_ids:
        return None, RejectedStationIssue(wheel_id, "DUPLICATE_WHEEL_ID", f"duplicate station {wheel_id}")
    seen_ids.add(wheel_id)

    clay_body = str(raw.get("clay_body", "")).strip().lower()
    if clay_body not in KNOWN_CLAY_BODIES:
        return None, RejectedStationIssue(
            wheel_id,
            "UNKNOWN_CLAY_BODY",
            f"unsupported clay body '{clay_body}'",
        )

    numeric_keys = (
        "max_rpm",
        "clay_moisture_pct",
        "clay_shrinkage_pct",
        "wheel_torque_nm",
        "distance_to_sink_m",
        "historical_finish_rate",
    )
    parsed: dict[str, float] = {}
    for key in numeric_keys:
        val = _safe_float(raw.get(key))
        if val is None:
            return None, RejectedStationIssue(
                wheel_id,
                "NEGATIVE_OR_NAN_TELEMETRY",
                f"field '{key}' is non-finite or unparseable: {raw.get(key)!r}",
            )
        parsed[key] = val

    if parsed["max_rpm"] <= 0.0 or parsed["wheel_torque_nm"] <= 0.0:
        return None, RejectedStationIssue(
            wheel_id,
            "NEGATIVE_OR_NAN_TELEMETRY",
            "max_rpm and wheel_torque_nm must be strictly positive",
        )
    if parsed["clay_shrinkage_pct"] < 0.0 or parsed["distance_to_sink_m"] < 0.0:
        return None, RejectedStationIssue(
            wheel_id,
            "NEGATIVE_OR_NAN_TELEMETRY",
            "clay_shrinkage_pct and distance_to_sink_m cannot be negative",
        )
    if not (0.0 <= parsed["historical_finish_rate"] <= 1.0):
        return None, RejectedStationIssue(
            wheel_id,
            "NEGATIVE_OR_NAN_TELEMETRY",
            "historical_finish_rate must lie in [0.0, 1.0]",
        )

    rpm_headroom = parsed["max_rpm"] - potter.required_rpm
    flags: list[str] = []
    if rpm_headroom < 0.0:
        flags.append("LOW_RPM_HEADROOM")

    skill_factor = SKILL_TORQUE_FACTOR.get(potter.skill_tier, 1.0)
    throw_load_ratio = (potter.throw_weight_g / 1000.0) / max(parsed["wheel_torque_nm"] * skill_factor, 1e-6)
    if throw_load_ratio > 0.65:
        flags.append("HEAVY_THROW_LOAD")

    features = (
        rpm_headroom,
        parsed["clay_moisture_pct"],
        parsed["clay_shrinkage_pct"],
        parsed["wheel_torque_nm"],
        parsed["distance_to_sink_m"],
        parsed["historical_finish_rate"],
    )
    row = StationFeatureRow(
        wheel_id=wheel_id,
        bay=str(raw.get("bay", "main_floor")).strip(),
        kiln_zone=str(raw.get("kiln_zone", "north_bay")).strip(),
        clay_body=clay_body,
        features=features,
        clay_match=(clay_body == potter.preferred_clay),
        throw_load_ratio=throw_load_ratio,
        diagnostic_flags=tuple(flags),
    )
    return row, None


def prepare_station_context(raw_payload: dict[str, Any] | PrepContextRequest) -> PrepContextResult:
    """Validate incoming potter request and transform candidate stations into feature rows."""
    if isinstance(raw_payload, PrepContextRequest):
        req = raw_payload
    else:
        potter = PotterProfile.from_dict(dict(raw_payload.get("potter") or {}))
        req = PrepContextRequest(
            request_id=str(raw_payload.get("request_id", "req-anon")).strip(),
            booking_epoch=int(raw_payload.get("booking_epoch", 0)),
            booking_end_epoch=int(raw_payload.get("booking_end_epoch", 0)),
            target_slots=max(0, int(raw_payload.get("target_slots", 5))),
            potter=potter,
            stations=tuple(raw_payload.get("stations") or ()),
        )

    potter_err = _validate_potter(req.potter)
    if potter_err is not None:
        return PrepContextResult(
            request_id=req.request_id,
            booking_epoch=req.booking_epoch,
            booking_end_epoch=req.booking_end_epoch,
            target_slots=req.target_slots,
            potter=req.potter,
            valid_rows=(),
            rejected=(RejectedStationIssue("*", potter_err, "invalid potter profile parameters"),),
            status_code=potter_err,
        )

    if req.booking_end_epoch < req.booking_epoch:
        return PrepContextResult(
            request_id=req.request_id,
            booking_epoch=req.booking_epoch,
            booking_end_epoch=req.booking_end_epoch,
            target_slots=req.target_slots,
            potter=req.potter,
            valid_rows=(),
            rejected=(
                RejectedStationIssue(
                    "*",
                    "INVALID_BOOKING_WINDOW",
                    f"booking_end_epoch ({req.booking_end_epoch}) < booking_epoch ({req.booking_epoch})",
                ),
            ),
            status_code="INVALID_BOOKING_WINDOW",
        )

    seen_ids: set[str] = set()
    valid_rows: list[StationFeatureRow] = []
    rejected: list[RejectedStationIssue] = []
    for item in req.stations:
        if not isinstance(item, dict):
            rejected.append(RejectedStationIssue("*", "MALFORMED_STATION_RECORD", "station item is not an object"))
            continue
        row, issue = _parse_station_row(item, req.potter, seen_ids)
        if issue is not None:
            rejected.append(issue)
        elif row is not None:
            valid_rows.append(row)

    status_code = "OK" if valid_rows else "EMPTY_CANDIDATES"
    return PrepContextResult(
        request_id=req.request_id,
        booking_epoch=req.booking_epoch,
        booking_end_epoch=req.booking_end_epoch,
        target_slots=req.target_slots,
        potter=req.potter,
        valid_rows=tuple(valid_rows),
        rejected=tuple(rejected),
        status_code=status_code,
    )
