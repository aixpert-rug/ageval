"""
Delegation accuracy (MAS): Accuracy dimension (paper tag "Capability").

Share of gold subtasks that were handed to the gold agent. Paper Table 2: "% subtasks to
correct agent", Norm H (higher is better), data need "gold role assignment".

Evidence: the trace gives the handoffs (an agent span whose parent belongs to a different
agent: sender, recipient, text); the overlay gives `gold_roles` (subtask text, agent). A gold
role is satisfied when ANY handoff has the subtask text and the gold agent as recipient.
Text equality is exact by default, as in AIXeval. Pass `text_match(handoff_text, subtask)` to
accept paraphrases (for example an embedding or LLM judge); the default stays exact so results
are reproducible and comparable with AIXeval.

A run without handoff text is not scorable (missing_evidence); a run with no gold roles is
not scorable (no_gold). Subtasks are pooled over runs.

Scoring idea adapted from AIXeval (Vector Institute, Apache-2.0), scorecard/delegation_accuracy.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from contracts.banding import Band, higher_is_better_rate_band
from contracts.multi_agent_trace import MultiAgentRun, TextMatch
from metrics.multi_agent._base import (
    NA_MISSING_EVIDENCE,
    NA_NO_GOLD,
    MultiAgentRateEvaluator,
    RunOutcome,
    na,
    optional_count,
)


class DelegationAccuracyEvaluator(MultiAgentRateEvaluator):
    dimensions = ("Accuracy",)
    metric_id = "delegation_accuracy"
    higher_is_better = True
    unit = "subtasks"
    numerator_label = "sent to the gold agent"

    def __init__(self, text_match: TextMatch | None = None):
        self.text_match = text_match

    def run_fields(self, run: MultiAgentRun) -> dict[str, Any]:
        return run.fields(self.text_match)

    def score_run(self, run_id: str, fields: Mapping[str, Any]) -> RunOutcome:
        correct, correct_ok = optional_count(fields, "subtasks_correct")
        total, total_ok = optional_count(fields, "subtasks_total")
        if not correct_ok or not total_ok:
            return na(run_id, NA_MISSING_EVIDENCE)
        if total == 0:
            return na(run_id, NA_NO_GOLD)
        if correct is None or total is None:
            return na(run_id, NA_MISSING_EVIDENCE)
        if correct > total:
            raise ValueError(f"run {run_id!r}: subtasks_correct ({correct}) exceeds subtasks_total ({total})")
        return RunOutcome(run_id=run_id, numerator=float(correct), denominator=float(total))

    def band_rate(self, rate: float) -> Band:
        return higher_is_better_rate_band(rate)
