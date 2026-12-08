"""Data contracts for pottery studio policy versioning and hash propagation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_INVALIDATION_TARGETS: tuple[str, ...] = (
    "wheel_fit_ranker",
    "kiln_service_rerank",
    "pottery_rank_ledger",
)


@dataclass(frozen=True)
class KilnWindowSpec:
    """Half-open kiln maintenance outage interval [start_epoch, end_epoch)."""

    window_id: str
    kiln_zone: str
    start_epoch: int
    end_epoch: int
    reason: str = "kiln_maintenance"

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "kiln_zone": self.kiln_zone,
            "start_epoch": self.start_epoch,
            "end_epoch": self.end_epoch,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StudioPolicySnapshot:
    """Immutable snapshot of active studio clay quotas, kiln windows, and ranker weights."""

    policy_id: str
    version: int
    config_hash: str
    temperature: float
    ood_energy_threshold: float
    sliding_window_size: int
    diversity_penalty: float
    clay_quota_weights: dict[str, float]
    scorer_weights: dict[str, float]
    bias: float
    kiln_windows: tuple[KilnWindowSpec, ...]
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "config_hash": self.config_hash,
            "temperature": self.temperature,
            "ood_energy_threshold": self.ood_energy_threshold,
            "sliding_window_size": self.sliding_window_size,
            "diversity_penalty": self.diversity_penalty,
            "clay_quota_weights": dict(self.clay_quota_weights),
            "scorer_weights": dict(self.scorer_weights),
            "bias": self.bias,
            "kiln_windows": [win.to_dict() for win in self.kiln_windows],
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class PolicyPublishRequest:
    """Versioned update request enforcing optimistic locking via expected_version."""

    policy_id: str
    expected_version: int
    temperature: float
    ood_energy_threshold: float
    sliding_window_size: int
    diversity_penalty: float
    clay_quota_weights: dict[str, float]
    scorer_weights: dict[str, float]
    bias: float
    kiln_windows: tuple[KilnWindowSpec, ...]


@dataclass(frozen=True)
class PolicyPublishReceipt:
    """Receipt returned after atomic policy publication and downstream invalidation."""

    snapshot: StudioPolicySnapshot
    invalidated_cache_entries: int
    invalidated_targets: tuple[str, ...] = field(default_factory=lambda: DEFAULT_INVALIDATION_TARGETS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot.to_dict(),
            "invalidated_cache_entries": self.invalidated_cache_entries,
            "invalidated_targets": list(self.invalidated_targets),
        }
