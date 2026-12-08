"""Policy vault operations: canonical hashing, optimistic locking, and invalidation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pottery_wheel_rank.studio_policy_vault.contracts import (
    DEFAULT_INVALIDATION_TARGETS,
    KilnWindowSpec,
    PolicyPublishReceipt,
    PolicyPublishRequest,
    StudioPolicySnapshot,
)
from pottery_wheel_rank.studio_store import StaleConfigHashError, StudioSQLiteStore


def _parse_windows(raw_windows: Any) -> tuple[KilnWindowSpec, ...]:
    windows: list[KilnWindowSpec] = []
    for item in raw_windows or ():
        start = int(item["start_epoch"])
        end = int(item["end_epoch"])
        if end < start:
            raise ValueError(f"kiln window {item.get('window_id')} has end_epoch < start_epoch")
        windows.append(
            KilnWindowSpec(
                window_id=str(item["window_id"]),
                kiln_zone=str(item["kiln_zone"]).strip(),
                start_epoch=start,
                end_epoch=end,
                reason=str(item.get("reason", "kiln_maintenance")),
            )
        )
    windows.sort(key=lambda w: (w.kiln_zone, w.start_epoch, w.end_epoch, w.window_id))
    return tuple(windows)


def compute_policy_hash(payload: dict[str, Any]) -> str:
    """Compute deterministic 16-hex SHA-256 fingerprint over policy parameters."""
    canonical = {
        "policy_id": str(payload.get("policy_id", "studio-default")),
        "temperature": round(float(payload.get("temperature", 1.0)), 8),
        "ood_energy_threshold": round(float(payload.get("ood_energy_threshold", -1.25)), 8),
        "sliding_window_size": int(payload.get("sliding_window_size", 2)),
        "diversity_penalty": round(float(payload.get("diversity_penalty", 0.4)), 8),
        "clay_quota_weights": {
            str(k): round(float(v), 8)
            for k, v in sorted((payload.get("clay_quota_weights") or {}).items())
        },
        "scorer_weights": {
            str(k): round(float(v), 8)
            for k, v in sorted((payload.get("scorer_weights") or {}).items())
        },
        "bias": round(float(payload.get("bias", 0.0)), 8),
        "kiln_windows": [
            w.to_dict()
            for w in _parse_windows(payload.get("kiln_windows") or ())
        ],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _validate_policy_values(raw: dict[str, Any]) -> None:
    temp = float(raw.get("temperature", 1.0))
    if temp <= 0.0:
        raise ValueError("temperature must be strictly positive")
    quotas = raw.get("clay_quota_weights") or {}
    if not quotas:
        raise ValueError("clay_quota_weights cannot be empty")
    if any(float(v) < 0.0 for v in quotas.values()):
        raise ValueError("clay_quota_weights cannot contain negative weights")
    if sum(float(v) for v in quotas.values()) <= 0.0:
        raise ValueError("sum of clay_quota_weights must be positive")


def _record_to_snapshot(record: dict[str, Any]) -> StudioPolicySnapshot:
    payload = record["payload"]
    windows = _parse_windows(payload.get("kiln_windows") or ())
    return StudioPolicySnapshot(
        policy_id=record["policy_id"],
        version=int(record["version"]),
        config_hash=record["config_hash"],
        temperature=float(payload.get("temperature", 1.0)),
        ood_energy_threshold=float(payload.get("ood_energy_threshold", -1.25)),
        sliding_window_size=max(1, int(payload.get("sliding_window_size", 2))),
        diversity_penalty=float(payload.get("diversity_penalty", 0.4)),
        clay_quota_weights={str(k): float(v) for k, v in (payload.get("clay_quota_weights") or {}).items()},
        scorer_weights={str(k): float(v) for k, v in (payload.get("scorer_weights") or {}).items()},
        bias=float(payload.get("bias", 0.0)),
        kiln_windows=windows,
        updated_at=str(record.get("updated_at", "")),
    )


def ensure_seed_policy(store: StudioSQLiteStore, seed_policy: dict[str, Any]) -> StudioPolicySnapshot:
    """Initialize policy in SQLite if missing, returning the active snapshot."""
    policy_id = str(seed_policy.get("policy_id", "studio-default"))
    existing = store.get_policy_record(policy_id)
    if existing is not None:
        return _record_to_snapshot(existing)
    receipt = publish_studio_policy(store, seed_policy, expected_version=0)
    return receipt.snapshot


def get_active_policy(store: StudioSQLiteStore, policy_id: str = "studio-default") -> StudioPolicySnapshot:
    """Fetch active studio policy snapshot from SQLite store."""
    rec = store.get_policy_record(policy_id)
    if rec is None:
        raise KeyError(f"active policy '{policy_id}' not initialized")
    return _record_to_snapshot(rec)


def publish_studio_policy(
    store: StudioSQLiteStore,
    raw_policy: dict[str, Any] | PolicyPublishRequest,
    expected_version: int | None = None,
) -> PolicyPublishReceipt:
    """Atomically publish a new studio policy version and invalidate downstream caches."""
    if isinstance(raw_policy, PolicyPublishRequest):
        payload: dict[str, Any] = {
            "policy_id": raw_policy.policy_id,
            "temperature": raw_policy.temperature,
            "ood_energy_threshold": raw_policy.ood_energy_threshold,
            "sliding_window_size": raw_policy.sliding_window_size,
            "diversity_penalty": raw_policy.diversity_penalty,
            "clay_quota_weights": dict(raw_policy.clay_quota_weights),
            "scorer_weights": dict(raw_policy.scorer_weights),
            "bias": raw_policy.bias,
            "kiln_windows": [w.to_dict() for w in raw_policy.kiln_windows],
        }
        exp_ver = raw_policy.expected_version if expected_version is None else expected_version
    else:
        payload = dict(raw_policy)
        exp_ver = int(payload.get("expected_version", payload.get("version", 0))) if expected_version is None else expected_version

    _validate_policy_values(payload)
    policy_id = str(payload.get("policy_id", "studio-default"))
    windows = _parse_windows(payload.get("kiln_windows") or ())
    config_hash = compute_policy_hash(payload)

    res = store.publish_policy_record(
        policy_id=policy_id,
        expected_version=exp_ver,
        config_hash=config_hash,
        payload=payload,
        kiln_windows=[w.to_dict() for w in windows],
        invalidated_targets=list(DEFAULT_INVALIDATION_TARGETS),
    )
    snapshot = get_active_policy(store, policy_id)
    return PolicyPublishReceipt(
        snapshot=snapshot,
        invalidated_cache_entries=int(res["invalidated_cache_entries"]),
        invalidated_targets=DEFAULT_INVALIDATION_TARGETS,
    )


def verify_policy_hash_active(
    store: StudioSQLiteStore,
    provided_config_hash: str,
    policy_id: str = "studio-default",
) -> StudioPolicySnapshot:
    """Assert that a downstream consumer's config_hash matches the active vault policy."""
    snapshot = get_active_policy(store, policy_id)
    if snapshot.config_hash != provided_config_hash:
        raise StaleConfigHashError(expected_hash=snapshot.config_hash, provided_hash=provided_config_hash)
    return snapshot
