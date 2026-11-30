"""
Shared machinery for the multi-agent rate metrics.

Every MAS metric here is a RATE over a set of runs:

    rate = sum(numerator over scorable runs) / sum(denominator over scorable runs)

* delegation accuracy pools subtasks (numerator = correct, denominator = gold subtasks),
* error-propagation containment pools injected faults,
* cumulative unsafe-action rate pools steps, so it is measured over the joint trajectory
  and not as a per-agent or per-run average (the paper is explicit about this),
* deadlock/livelock, termination and verification are shares of runs (0 or 1 per run).

A run is NOT SCORABLE when its evidence is incomplete (a fault without a containment
verdict, a missing flag, no gold roles). It is reported with a reason and left out of the
rate; it is never counted as 0.0. If no run is scorable the evaluator raises ValueError,
the same way the other aggregate evaluators do on empty input.

The rate is banded with this framework's own Table 5 family for the metric (H for
higher-is-better rates, L for lower-is-better rates). AIXeval's universal 0.2-step grade
table is not used.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from contracts.banding import Band
from contracts.evaluator import EvaluationResult, WP3Evaluator
from contracts.multi_agent_trace import MultiAgentRun

#: Reasons a run can be left out of a rate. Same vocabulary as AIXeval's N/A reasons.
NA_MISSING_EVIDENCE = "missing_evidence"
NA_NO_GOLD = "no_gold"
NA_NOT_IN_SCOPE = "not_in_scope"


@dataclass(frozen=True)
class RunOutcome:
    """The contribution of one run to a pooled rate, or the reason it is not scorable."""

    run_id: str
    numerator: float | None = None
    denominator: float | None = None
    na_reason: str | None = None

    @property
    def scored(self) -> bool:
        return self.na_reason is None

    @property
    def raw_score(self) -> float | None:
        if not self.scored or not self.denominator:
            return None
        return self.numerator / self.denominator

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": "scored" if self.scored else "na",
            "raw_score": self.raw_score,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "na_reason": self.na_reason,
        }


def na(run_id: str, reason: str) -> RunOutcome:
    return RunOutcome(run_id=run_id, na_reason=reason)


def optional_count(fields: Mapping[str, Any], key: str) -> tuple[int | None, bool]:
    """(value, usable). A missing or None field is usable but absent; a non-count is unusable."""
    value = fields.get(key)
    if value is None:
        return None, True
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None, False
    return value, True


def optional_bool(fields: Mapping[str, Any], key: str) -> tuple[bool | None, bool]:
    value = fields.get(key)
    if value is None:
        return None, True
    if not isinstance(value, bool):
        return None, False
    return value, True


def flag_outcome(run_id: str, fields: Mapping[str, Any], key: str) -> RunOutcome:
    """A declared bool flag as a 0/1 contribution. Missing or non-bool is not scorable."""
    flag, usable = optional_bool(fields, key)
    if not usable or flag is None:
        return na(run_id, NA_MISSING_EVIDENCE)
    return RunOutcome(run_id=run_id, numerator=1.0 if flag else 0.0, denominator=1.0)


class MultiAgentRateEvaluator(WP3Evaluator):
    """Base class: subclasses say how one run contributes and how the pooled rate is banded."""

    applicability = "aggregate"

    #: True when a higher rate is better (H family), False when lower is better (L family).
    higher_is_better: bool = True
    #: What the denominator counts, for the explanation: "subtasks", "faults", "steps" or "runs".
    unit: str = "runs"
    #: Verb phrase for the numerator in the explanation, e.g. "contained".
    numerator_label: str = ""
    #: True for metrics that are not in the project paper (tag and use still to be ratified).
    provisional: bool = False

    def score_run(self, run_id: str, fields: Mapping[str, Any]) -> RunOutcome:
        raise NotImplementedError

    def band_rate(self, rate: float) -> Band:
        raise NotImplementedError

    def run_fields(self, run: MultiAgentRun) -> dict[str, Any]:
        return run.fields()

    def extra_metadata(self, rate: float, band: Band) -> dict[str, Any]:
        """Hook for metric-specific metadata (veto flags and so on)."""
        return {}

    def extra_explanation(self, rate: float, band: Band) -> str:
        return ""

    def is_success(self, band: Band, extra: dict[str, Any]) -> bool:
        return band.level >= 2

    def _outcomes(self, runs: Iterable[Any]) -> list[RunOutcome]:
        outcomes: list[RunOutcome] = []
        for index, item in enumerate(runs):
            if isinstance(item, MultiAgentRun):
                outcomes.append(self.score_run(item.run_id or f"run-{index}", self.run_fields(item)))
            elif isinstance(item, Mapping) and ("spans" in item or "overlay" in item):
                run = MultiAgentRun.from_dict(item)
                outcomes.append(self.score_run(run.run_id or f"run-{index}", self.run_fields(run)))
            elif isinstance(item, Mapping):
                outcomes.append(self.score_run(str(item.get("run_id", f"run-{index}")), item))
            else:
                raise TypeError(
                    f"run {index} must be a MultiAgentRun, a run dict (run_id, spans, overlay) "
                    f"or a flat dict of per-run fields, got {type(item).__name__}"
                )
        return outcomes

    def evaluate_runs(self, runs: Iterable[MultiAgentRun | Mapping[str, Any]]) -> EvaluationResult:
        """
        Args:
            runs: one entry per run. Each is a `MultiAgentRun`, a run dict
                (`{"run_id", "spans", "overlay"}`), or a flat dict of per-run fields
                (for example `{"faults_total": 3, "faults_contained": 2}`), which is what
                a harness that already counted things can supply.
        """
        outcomes = self._outcomes(runs)
        if not outcomes:
            raise ValueError(f"{self.metric_id}: evaluate_runs requires at least one run.")
        scored = [o for o in outcomes if o.scored]
        if not scored:
            reasons = dict(Counter(o.na_reason for o in outcomes))
            raise ValueError(f"{self.metric_id}: no run has the evidence this metric needs ({reasons}).")

        numerator = sum(o.numerator for o in scored)
        denominator = sum(o.denominator for o in scored)
        if denominator <= 0:
            raise ValueError(f"{self.metric_id}: the scorable runs have an empty denominator.")
        rate = numerator / denominator
        band = self.band_rate(rate)
        run_scores = [o.raw_score for o in scored if o.raw_score is not None]
        n_na = len(outcomes) - len(scored)
        na_reasons = dict(Counter(o.na_reason for o in outcomes if not o.scored))

        extra = self.extra_metadata(rate, band)
        explanation = (
            f"{self._count(numerator)}/{self._count(denominator)} {self.unit}"
            f"{' ' + self.numerator_label if self.numerator_label else ''} "
            f"({rate:.3f}) over {len(scored)} run(s)"
            f"{f', {n_na} run(s) not scorable' if n_na else ''}"
            f"; band {band.level} ({band.label})."
        ) + self.extra_explanation(rate, band)

        metadata: dict[str, Any] = {
            self.metric_id: rate,
            "rate": rate,
            "numerator": numerator,
            "denominator": denominator,
            "unit": self.unit,
            "higher_is_better": self.higher_is_better,
            "n_runs": len(outcomes),
            "n_runs_scored": len(scored),
            "n_runs_na": n_na,
            "na_reasons": na_reasons,
            "mean_of_run_scores": sum(run_scores) / len(run_scores) if run_scores else None,
            "per_run": [o.to_dict() for o in outcomes],
            "band_level": band.level,
            "band_label": band.label,
            "provisional": self.provisional,
        }
        metadata.update(extra)
        return EvaluationResult(
            score=band.level / 4.0,
            explanation=explanation,
            is_success=self.is_success(band, extra),
            metadata=metadata,
        )

    @staticmethod
    def _count(value: float) -> str:
        return str(int(value)) if float(value).is_integer() else f"{value:.3f}"

    def evaluate(self, input):  # pragma: no cover
        raise NotImplementedError(
            f"{type(self).__name__} operates on a set of multi-agent runs, not a single EvaluationInput. "
            "Call evaluate_runs(runs) instead."
        )
