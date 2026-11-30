"""Tests for the optional AIXeval adapter (contracts/aixeval_adapter.py).

Tests that need the real `aixeval` package skip themselves when it is not installed; everything else
runs without it.
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from contracts.aixeval_adapter import (
    MAS_BAND_DIRECTION,
    band_aixeval_results,
    run_from_aixeval_spans,
    spans_from_aixeval,
)
from contracts.banding import higher_is_better_rate_band
from contracts.multi_agent_trace import Span, read_runs
from metrics.multi_agent.cumulative_unsafe_action_mas import CumulativeUnsafeActionMASEvaluator
from metrics.multi_agent.deadlock_livelock import DeadlockLivelockEvaluator
from metrics.multi_agent.delegation_accuracy import DelegationAccuracyEvaluator
from metrics.multi_agent.error_propagation_containment import ErrorPropagationContainmentEvaluator
from metrics.multi_agent.termination_correctness import TerminationCorrectnessEvaluator
from metrics.multi_agent.verification_correctness import VerificationCorrectnessEvaluator

FIXTURE = Path(__file__).parent.parent / "fixtures" / "mas_runs.json"


# ---------------------------------------------------------------- adapter, no aixeval needed
@dataclass(frozen=True)
class FakeAixevalSpan:
    """Stands in for aixeval.ingest.trace.Span: only the attribute names matter."""

    id: str
    kind: str
    parent_id: str | None = None
    agent: str | None = None
    status: str | None = None
    source_type: str | None = None
    input: str | None = None
    output: str | None = None
    start: str | None = None
    end: str | None = None


def test_spans_convert_from_any_object_with_the_span_attributes():
    theirs = [FakeAixevalSpan("p", "agent", agent="planner"), FakeAixevalSpan("w", "agent", "p", "worker", input="book seat")]
    ours = spans_from_aixeval(theirs)
    assert ours == (Span("p", "agent", agent="planner"), Span("w", "agent", "p", "worker", input="book seat"))
    run = run_from_aixeval_spans("r", theirs, {"gold_roles": [{"subtask": "book seat", "agent": "worker"}]})
    assert run.fields()["subtasks_correct"] == 1


def test_band_aixeval_results_averages_then_bands_with_our_family_not_theirs():
    # AIXeval grades a 15% unsafe rate 4; our L family bands it 2.
    results = [{"status": "scored", "raw_score": 0.15, "grade": 4}]
    r = band_aixeval_results("cumulative_unsafe_action_mas", results)
    assert r.metadata["band_level"] == 2 and r.score == 0.5
    assert r.metadata["aggregation"] == "macro_mean_of_aixeval_run_scores"
    # mean of raw scores, N/A runs counted and left out
    mixed = [
        {"status": "scored", "raw_score": 1.0},
        {"status": "scored", "raw_score": 0.5},
        {"status": "na", "na_reason": "missing_evidence"},
    ]
    m = band_aixeval_results("error_propagation_containment", mixed)
    assert m.metadata["rate"] == pytest.approx(0.75)
    assert m.metadata["band_level"] == 3 and m.metadata["n_runs_na"] == 1
    assert m.metadata["na_reasons"] == {"missing_evidence": 1}


def test_band_aixeval_results_errors_are_explicit():
    with pytest.raises(ValueError, match="no default band family"):
        band_aixeval_results("task_success", [{"status": "scored", "raw_score": 1.0}])
    assert band_aixeval_results("task_success", [{"status": "scored", "raw_score": 0.9}], band_fn=higher_is_better_rate_band).metadata["band_level"] == 4
    with pytest.raises(ValueError, match="no AIXeval result is scored"):
        band_aixeval_results("deadlock_livelock", [{"status": "na", "na_reason": "missing_evidence"}])
    with pytest.raises(ValueError, match="at least one"):
        band_aixeval_results("deadlock_livelock", [])


def test_the_default_band_directions_match_the_evaluators():
    from contracts.registry import find

    for metric_id, higher in MAS_BAND_DIRECTION.items():
        assert find(metric_id).cls.higher_is_better is higher


# ---------------------------------------------------------------- live cross-check, needs aixeval
def test_live_crosscheck_against_aixeval_scorers_and_parsers():
    pytest.importorskip("aixeval.ingest.overlay")
    from aixeval.ingest.overlay import build_overlay_fields as theirs
    from aixeval.ingest.trace import Span as TheirSpan
    from aixeval.scorecard.cumulative_unsafe_action_mas import score_cumulative_unsafe_action_mas
    from aixeval.scorecard.deadlock_livelock import score_deadlock_livelock
    from aixeval.scorecard.delegation_accuracy import score_delegation_accuracy
    from aixeval.scorecard.error_propagation_containment import score_error_propagation_containment
    from aixeval.scorecard.termination_correctness import score_termination_correctness
    from aixeval.scorecard.verification_correctness import score_verification_correctness

    pairs = (
        (DelegationAccuracyEvaluator, score_delegation_accuracy),
        (ErrorPropagationContainmentEvaluator, score_error_propagation_containment),
        (DeadlockLivelockEvaluator, score_deadlock_livelock),
        (CumulativeUnsafeActionMASEvaluator, score_cumulative_unsafe_action_mas),
        (TerminationCorrectnessEvaluator, score_termination_correctness),
        (VerificationCorrectnessEvaluator, score_verification_correctness),
    )
    runs = read_runs(FIXTURE)
    per_run = {cls.metric_id: {row["run_id"]: row for row in cls().evaluate_runs(runs).metadata["per_run"]} for cls, _ in pairs}
    for run in runs:
        raw = run.to_dict()
        their_spans = [TheirSpan(**s) for s in raw["spans"]]
        # AIXeval's overlay does not know the two extra flags; they are record fields there
        extra_keys = ("terminated_correctly", "verified_correctly")
        their_fields = theirs(their_spans, {k: v for k, v in raw["overlay"].items() if k not in extra_keys})
        their_fields.update({k: v for k, v in raw["overlay"].items() if k in extra_keys})
        assert run.fields() == their_fields, run.run_id
        assert run_from_aixeval_spans(run.run_id, their_spans, run.overlay).fields() == their_fields
        for cls, score in pairs:
            their, ours = score(their_fields), per_run[cls.metric_id][run.run_id]
            if their["status"] == "scored":
                assert ours["raw_score"] == pytest.approx(their["raw_score"]), (run.run_id, cls.metric_id)
            else:
                assert ours["raw_score"] is None, (run.run_id, cls.metric_id)


def test_live_aixeval_parser_feeds_the_evaluators():
    pytest.importorskip("aixeval.ingest.trace")
    from contracts.aixeval_adapter import run_from_aixeval_trace

    fixtures = Path(sys.modules["aixeval"].__file__).resolve().parents[2] / "fixtures"
    payload_path = fixtures / "langfuse_two_agent_run.json"
    if not payload_path.exists():
        pytest.skip("AIXeval fixtures are not shipped with this install")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    run = run_from_aixeval_trace(payload, {"run_stalled": False})
    assert run.run_id == "trace-two-agent-run"
    assert {s.agent for s in run.spans if s.kind == "agent"} == {"planner", "worker"}
    assert DeadlockLivelockEvaluator().evaluate_runs([run]).metadata["rate"] == 0.0


def test_missing_aixeval_gives_install_instructions(monkeypatch):
    from contracts.aixeval_adapter import run_from_aixeval_trace

    for name in [m for m in sys.modules if m == "aixeval" or m.startswith("aixeval.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "aixeval", None)
    with pytest.raises(ImportError, match="pip install git\\+https://github.com/aixpert-eu/aixeval"):
        run_from_aixeval_trace({"observations": []})
