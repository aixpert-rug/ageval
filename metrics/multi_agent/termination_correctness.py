"""
Termination correctness (MAS): Robustness dimension. PROVISIONAL.

Share of runs that stopped at the correct terminal condition (goal reached, budget exhausted,
stop token), as declared by the harness that ran the agents.

NOT IN THE PROJECT PAPER. This metric comes from AIXeval, which built it "on request ahead of
its own usual scoping for MAS metrics". It is registered so partners can use it, but the
Robustness tag, the H family and the use itself are provisional until the consortium decides.

Evidence: the overlay declares `terminated_correctly` (bool) per run. A missing flag is not
scorable (missing_evidence), never a silent 0.0. The run share is banded with the H family.

Scoring idea adapted from AIXeval (Vector Institute, Apache-2.0),
scorecard/termination_correctness.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from contracts.banding import Band, higher_is_better_rate_band
from metrics.multi_agent._base import MultiAgentRateEvaluator, RunOutcome, flag_outcome


class TerminationCorrectnessEvaluator(MultiAgentRateEvaluator):
    dimensions = ("Robustness",)
    metric_id = "termination_correctness"
    higher_is_better = True
    unit = "runs"
    numerator_label = "stopped at the correct terminal condition"
    provisional = True

    def score_run(self, run_id: str, fields: Mapping[str, Any]) -> RunOutcome:
        return flag_outcome(run_id, fields, "terminated_correctly")

    def band_rate(self, rate: float) -> Band:
        return higher_is_better_rate_band(rate)
