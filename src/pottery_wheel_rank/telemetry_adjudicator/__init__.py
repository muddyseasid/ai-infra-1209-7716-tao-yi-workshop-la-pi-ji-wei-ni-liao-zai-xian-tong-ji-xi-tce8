"""Telemetry fault adjudication and cross-batch fault-replay evaluation entry.

Public API::

    from pottery_wheel_rank.telemetry_adjudicator import (
        AdjudicationThresholds,
        AdjudicationReport,
        adjudicate_payload,
        run_fault_replay_file,
        run_bench,
        run_fuzz,
        load_default_runtime,
        generate_full_class_scenario,
    )
"""

from __future__ import annotations

from pottery_wheel_rank.telemetry_adjudicator.contracts import (
    ADVISORY_GRADUAL_TREND,
    ADVISORY_ROW_DRIFT_CORRECTED,
    CODE_ABRUPT_BATCH_JUMP,
    CODE_GRADUAL_TREND,
    CODE_PROBE_SPLASH_JUMP,
    CODE_ROW_COMMON_DRIFT,
    CODE_TELEMETRY_PHYSICAL_RANGE,
    RAW_CHANNELS,
    RULES_VERSION,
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
from pottery_wheel_rank.telemetry_adjudicator.scenario import (
    SPLASH_WHEEL_ID,
    TREND_WHEEL_ID,
    attach_relevance_for_ranking,
    generate_full_class_scenario,
)
from pottery_wheel_rank.telemetry_adjudicator.service import (
    adjudicate_payload,
    load_default_runtime,
    policy_snapshot_from_dict,
    run_bench,
    run_fault_replay_file,
    run_fuzz,
)

# Common aliases for callers that think in terms of "fault replay".
adjudicate_scenario = adjudicate_payload
replay_faults = adjudicate_payload
FaultReplayReport = AdjudicationReport
FaultReplayThresholds = AdjudicationThresholds

__all__ = [
    "ADVISORY_GRADUAL_TREND",
    "ADVISORY_ROW_DRIFT_CORRECTED",
    "CODE_ABRUPT_BATCH_JUMP",
    "CODE_GRADUAL_TREND",
    "CODE_PROBE_SPLASH_JUMP",
    "CODE_ROW_COMMON_DRIFT",
    "CODE_TELEMETRY_PHYSICAL_RANGE",
    "RAW_CHANNELS",
    "RULES_VERSION",
    "SPLASH_WHEEL_ID",
    "STATUS_EMPTY_CANDIDATES",
    "STATUS_OK",
    "TREND_WHEEL_ID",
    "VERDICT_QUARANTINED",
    "VERDICT_USABLE",
    "AdjudicationReport",
    "AdjudicationRuntime",
    "AdjudicationThresholds",
    "FaultReplayReport",
    "FaultReplayThresholds",
    "RankedStation",
    "StationAdjudication",
    "adjudicate_payload",
    "adjudicate_scenario",
    "attach_relevance_for_ranking",
    "generate_full_class_scenario",
    "load_default_runtime",
    "policy_snapshot_from_dict",
    "replay_faults",
    "run_bench",
    "run_fault_replay_file",
    "run_fuzz",
]
