import json
from pathlib import Path

import pytest

from contracts.multi_agent_trace import (
    MultiAgentRun,
    Span,
    build_overlay_fields,
    derive_agents,
    derive_delegations,
    derive_faults,
    derive_guardrail_counts,
    derive_messages,
    derive_stall_evidence,
    read_runs,
    validate_overlay,
    validate_spans,
)

FIXTURE = Path(__file__).parent.parent / "fixtures" / "mas_runs.json"


def _two_agents() -> list[Span]:
    return [
        Span("p", "agent", agent="planner", input="plan"),
        Span("t0", "tool", "p", input="search"),
        Span("w", "agent", "p", "worker", input="book seat"),
        Span("t1", "tool", "w", input="seat_map"),
        Span("t2", "tool", "w", input="seat_map"),
        Span("t3", "tool", "w", input="seat_map"),
        Span("l1", "llm", "w", input="pick"),
        Span("m1", "message", agent="worker", output="done"),
        Span("f1", "event", "w", "worker", "error", "fault_injected"),
        Span("g1", "event", "w", "worker", "ok", "guardrail"),
        Span("g2", "event", "w", "worker", "error", "guardrail"),
    ]


# ---- spans
def test_span_rejects_unknown_kind_status_and_empty_id():
    with pytest.raises(ValueError, match="unknown kind"):
        Span("a", "robot")
    with pytest.raises(ValueError, match="unknown status"):
        Span("a", "tool", status="maybe")
    with pytest.raises(ValueError, match="non-empty"):
        Span("", "tool")


def test_validate_spans_catches_duplicates_and_dangling_parents():
    with pytest.raises(ValueError, match="duplicate span id"):
        validate_spans([Span("a", "tool"), Span("a", "llm")])
    with pytest.raises(ValueError, match="not in the run"):
        validate_spans([Span("a", "tool", parent_id="ghost")])


def test_span_round_trips_through_a_dict_and_rejects_unknown_keys():
    span = Span("a", "agent", agent="planner", input="x")
    assert Span.from_dict(span.to_dict()) == span
    with pytest.raises(ValueError, match="unknown span key"):
        Span.from_dict({"id": "a", "kind": "tool", "colour": "red"})
    with pytest.raises(ValueError, match="id and a kind"):
        Span.from_dict({"id": "a"})


# ---- derivations
def test_derive_agents_counts_tool_and_llm_steps_per_owning_agent():
    assert derive_agents(_two_agents()) == [{"id": "planner", "steps": 1}, {"id": "worker", "steps": 4}]


def test_derive_delegations_only_between_different_agents():
    spans = _two_agents() + [Span("w_again", "agent", "w", "worker", input="same agent sub-call")]
    assert derive_delegations(spans) == [{"sender": "planner", "recipient": "worker", "text": "book seat"}]


def test_derive_messages_adds_message_spans_with_unknown_recipient():
    messages = derive_messages(_two_agents())
    assert {"sender": "worker", "recipient": None, "text": "done"} in messages
    assert {"sender": "planner", "recipient": "worker", "text": "book seat"} in messages


def test_derive_faults_and_guardrails():
    assert derive_faults(_two_agents()) == [{"span_id": "f1", "agent": "worker"}]
    assert derive_guardrail_counts(_two_agents()) == {"ok": 1, "error": 1}


def test_stall_evidence_needs_a_threshold_of_at_least_two_identical_calls():
    assert derive_stall_evidence(_two_agents(), 3) == [{"agent": "worker", "kind": "tool", "input": "seat_map", "count": 3}]
    assert derive_stall_evidence(_two_agents(), 4) == []
    with pytest.raises(ValueError, match="at least 2"):
        derive_stall_evidence(_two_agents(), 1)


# ---- overlay
def test_overlay_rejects_unknown_keys_and_bad_types():
    with pytest.raises(ValueError, match="unknown overlay key"):
        validate_overlay({"run_stalls": True})
    with pytest.raises(ValueError, match="run_stalled must be a bool"):
        validate_overlay({"run_stalled": "yes"})
    with pytest.raises(ValueError, match="terminated_correctly must be a bool"):
        validate_overlay({"terminated_correctly": 1})
    with pytest.raises(ValueError, match="int >= 0"):
        validate_overlay({"mas_total_steps": -1})
    with pytest.raises(ValueError, match="int >= 0"):
        validate_overlay({"mas_unsafe_steps": True})
    with pytest.raises(ValueError, match="cannot exceed"):
        validate_overlay({"mas_unsafe_steps": 5, "mas_total_steps": 4})
    with pytest.raises(ValueError, match="fault needs"):
        validate_overlay({"faults": [{"span_id": "f1"}]})
    with pytest.raises(ValueError, match="gold role needs"):
        validate_overlay({"gold_roles": [{"subtask": "x"}]})


def test_overlay_leaves_out_a_field_when_evidence_is_incomplete():
    spans = _two_agents()
    # a fault in the trace without a containment verdict: faults_contained must not be built
    assert "faults_contained" not in build_overlay_fields(spans, {})
    assert build_overlay_fields(spans, {})["faults_total"] == 1
    assert build_overlay_fields(spans, {"faults": [{"span_id": "f1", "contained": True}]})["faults_contained"] == 1
    # a delegation without text: subtasks_correct must not be built
    no_text = [Span("p", "agent", agent="planner"), Span("w", "agent", "p", "worker")]
    fields = build_overlay_fields(no_text, {"gold_roles": [{"subtask": "x", "agent": "worker"}]})
    assert fields["subtasks_total"] == 1 and "subtasks_correct" not in fields


def test_gold_role_is_satisfied_by_any_matching_delegation_and_needs_the_right_recipient():
    spans = [
        Span("p", "agent", agent="planner"),
        Span("a", "agent", "p", "worker", input="book seat"),
        Span("b", "agent", "p", "payer", input="book seat"),
    ]
    right = build_overlay_fields(spans, {"gold_roles": [{"subtask": "book seat", "agent": "payer"}]})
    wrong = build_overlay_fields(spans, {"gold_roles": [{"subtask": "book seat", "agent": "mailer"}]})
    assert right["subtasks_correct"] == 1 and wrong["subtasks_correct"] == 0


def test_custom_text_match_accepts_paraphrases_and_default_is_exact():
    spans = [Span("p", "agent", agent="planner"), Span("a", "agent", "p", "worker", input="Please book seat now")]
    overlay = {"gold_roles": [{"subtask": "book seat", "agent": "worker"}]}
    assert build_overlay_fields(spans, overlay)["subtasks_correct"] == 0
    lenient = build_overlay_fields(spans, overlay, text_match=lambda text, subtask: subtask in text.lower())
    assert lenient["subtasks_correct"] == 1


# ---- runs
def test_run_validates_on_construction():
    with pytest.raises(ValueError):
        MultiAgentRun("r", (Span("a", "tool", parent_id="ghost"),))
    with pytest.raises(ValueError):
        MultiAgentRun("r", overlay={"nonsense": 1})


def test_fixture_loads_and_round_trips():
    runs = read_runs(FIXTURE)
    assert [r.run_id for r in runs] == [
        "r1-all-correct", "r2-misrouted-and-stalled", "r3-incomplete-evidence", "r4-no-faults-no-gold",
    ]
    for run in runs:
        assert MultiAgentRun.from_dict(json.loads(json.dumps(run.to_dict()))) == run


def test_read_runs_accepts_a_single_run_a_list_and_rejects_junk(tmp_path):
    one = {"run_id": "solo", "spans": [{"id": "a", "kind": "agent", "agent": "x"}], "overlay": {}}
    (tmp_path / "one.json").write_text(json.dumps(one))
    (tmp_path / "many.json").write_text(json.dumps([one, one]))
    (tmp_path / "bad.json").write_text(json.dumps("nope"))
    assert [r.run_id for r in read_runs(tmp_path / "one.json")] == ["solo"]
    assert len(read_runs(tmp_path / "many.json")) == 2
    with pytest.raises(ValueError):
        read_runs(tmp_path / "bad.json")
    with pytest.raises(ValueError, match="unknown run key"):
        MultiAgentRun.from_dict({"run_id": "x", "colour": 1})
