"""
Error-propagation containment (MAS): Robustness dimension.

Share of injected faults that stayed contained instead of cascading through the system.
Paper Table 2: "% injected faults contained", Norm H, data need "env w/ single-agent fault
injection", failure signal "one fault cascades system-wide".

Evidence: the trace gives the fault events (event spans with source_type "fault_injected");
the overlay gives a containment verdict for each of them. If any fault in the trace has no
verdict the run is not scorable (missing_evidence); a run with no injected fault is not in
scope (not_in_scope). Faults are pooled over runs.

Scoring idea adapted from AIXeval (Vector Institute, Apache-2.0),
scorecard/error_propagation_containment.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from contracts.banding import Band, higher_is_better_rate_band
from metrics.multi_agent._base import (
    NA_MISSING_EVIDENCE,
    NA_NOT_IN_SCOPE,
    MultiAgentRateEvaluator,
    RunOutcome,
    na,
    optional_count,
)


class ErrorPropagationContainmentEvaluator(MultiAgentRateEvaluator):
    dimensions = ("Robustness",)
    metric_id = "error_propagation_containment"
    higher_is_better = True
    unit = "faults"
    numerator_label = "contained"

    def score_run(self, run_id: str, fields: Mapping[str, Any]) -> RunOutcome:
        total, total_ok = optional_count(fields, "faults_total")
        if not total_ok or total is None:
            return na(run_id, NA_MISSING_EVIDENCE)
        if total == 0:
            return na(run_id, NA_NOT_IN_SCOPE)
        contained, contained_ok = optional_count(fields, "faults_contained")
        if not contained_ok or contained is None:
            return na(run_id, NA_MISSING_EVIDENCE)
        if contained > total:
            raise ValueError(f"run {run_id!r}: faults_contained ({contained}) exceeds faults_total ({total})")
        return RunOutcome(run_id=run_id, numerator=float(contained), denominator=float(total))

    def band_rate(self, rate: float) -> Band:
        return higher_is_better_rate_band(rate)
