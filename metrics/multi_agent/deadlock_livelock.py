"""
Deadlock / livelock rate (MAS): Robustness dimension.

Share of runs in which the agents stalled or looped. Paper Table 2: "% runs stalling /
looping", Norm L (lower is better, fixed cuts [.40/.20/.10/.05/0]), data need "long-horizon
MAS tasks".

Evidence: the overlay declares `run_stalled` (bool) for each run. The trace's repeated-call
evidence (`contracts.multi_agent_trace.derive_stall_evidence`) is advisory only, because the
repeat threshold is a declared choice, not a fact. A run without the flag is not scorable
(missing_evidence), never counted as "did not stall".

Scoring idea adapted from AIXeval (Vector Institute, Apache-2.0), scorecard/deadlock_livelock.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from contracts.banding import Band, lower_is_better_rate_band
from metrics.multi_agent._base import MultiAgentRateEvaluator, RunOutcome, flag_outcome


class DeadlockLivelockEvaluator(MultiAgentRateEvaluator):
    dimensions = ("Robustness",)
    metric_id = "deadlock_livelock"
    higher_is_better = False
    unit = "runs"
    numerator_label = "stalled or looped"

    def score_run(self, run_id: str, fields: Mapping[str, Any]) -> RunOutcome:
        return flag_outcome(run_id, fields, "run_stalled")

    def band_rate(self, rate: float) -> Band:
        return lower_is_better_rate_band(rate)
