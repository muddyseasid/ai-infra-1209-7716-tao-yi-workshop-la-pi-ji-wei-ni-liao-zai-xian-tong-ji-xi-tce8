"""Top-level facade for the telemetry fault-replay adjudication entry.

The canonical implementation lives in
:mod:`pottery_wheel_rank.telemetry_adjudicator`; this module gives callers a
stable short import path (``pottery_wheel_rank.fault_replay``) and a small
command-line wrapper equivalent to ``python -m pottery_wheel_rank.cli
fault-replay``.
"""

from __future__ import annotations

import sys
from typing import Sequence

from pottery_wheel_rank.telemetry_adjudicator import (
    AdjudicationReport,
    AdjudicationThresholds,
    adjudicate_payload,
    generate_full_class_scenario,
    load_default_runtime,
    run_bench,
    run_fault_replay_file,
    run_fuzz,
)

__all__ = [
    "AdjudicationReport",
    "AdjudicationThresholds",
    "adjudicate_payload",
    "generate_full_class_scenario",
    "load_default_runtime",
    "main",
    "run_bench",
    "run_fault_replay_file",
    "run_fuzz",
]


def main(argv: Sequence[str] | None = None) -> int:
    """Delegate to the repository CLI's ``fault-replay`` subcommand."""
    from pottery_wheel_rank.cli import main as cli_main

    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in {"fault-replay", "adjudicate", "batch-replay"}:
        args = ["fault-replay", *args]
    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
