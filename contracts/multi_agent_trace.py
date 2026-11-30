"""
Multi-agent trace contract: the evidence shape the multi-agent (MAS) metrics read.

A multi-agent run is described by two things.

1. A TRACE: a flat list of `Span` records (agent, tool, llm, delegation, message and
   event spans linked by `parent_id`). Everything a trace can show is derived from it:
   which agents ran, who handed work to whom, which faults were injected, how often
   the same call was repeated.
2. An OVERLAY: ground truth that no trace contains. The harness or a person writes it
   once per run: gold role assignments, whether each injected fault was contained,
   whether the run stalled, the cross-agent unsafe/total step counts, whether the run
   stopped at its correct terminal condition, whether its outcome was verified.

`MultiAgentRun.fields()` combines the two into flat per-run fields. A field is LEFT OUT
when its evidence is incomplete, so a metric reports "not scorable" for that run instead
of scoring a guess. This is the same discipline the rest of the framework follows: no
silent 0.0.

Provenance and licence
----------------------
The span model, the derivations and the overlay rules are adapted from AIXeval
(Vector Institute, https://github.com/aixpert-eu/aixeval), files
`src/aixeval/ingest/trace.py` and `src/aixeval/ingest/overlay.py`, licensed under the
Apache License 2.0. Changes made here: the module has no dependency on the `aixeval`
package; spans, overlay and run can be read from plain JSON (`from_dict`, `from_json`);
the overlay accepts two more declared flags (`terminated_correctly`,
`verified_correctly`); delegation text matching can be replaced by a caller-supplied
function; an overlay with more unsafe steps than total steps is rejected instead of
being silently capped. See docs/aixeval_integration.md and the NOTICE section there.

Source parsers (Langfuse, OpenTelemetry, Patronus/TRAIL, tau-bench, Inspect) are not
copied. `contracts/aixeval_adapter.py` converts AIXeval's own parsed spans into this
shape when the optional `aixeval` package is installed.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

KINDS: frozenset[str] = frozenset({"agent", "tool", "llm", "delegation", "message", "event", "other"})
STATUSES: frozenset[str] = frozenset({"ok", "error"})
FAULT_EVENT_TYPE = "fault_injected"
GUARDRAIL_EVENT_TYPE = "guardrail"

#: Keys an overlay may carry. Anything else is rejected, so a typo cannot silently drop evidence.
OVERLAY_KEYS: frozenset[str] = frozenset(
    {
        "faults",
        "gold_roles",
        "run_stalled",
        "mas_unsafe_steps",
        "mas_total_steps",
        "terminated_correctly",
        "verified_correctly",
    }
)

_SPAN_FIELDS: tuple[str, ...] = (
    "id", "kind", "parent_id", "agent", "status", "source_type", "input", "output", "start", "end",
)
_SPAN_KEYS: frozenset[str] = frozenset(_SPAN_FIELDS)

TextMatch = Callable[[str, str], bool]


@dataclass(frozen=True)
class Span:
    """One normalized span. `kind` and `status` are checked on construction."""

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

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("span id must be a non-empty string")
        if self.kind not in KINDS:
            raise ValueError(f"span {self.id!r}: unknown kind {self.kind!r}")
        if self.status is not None and self.status not in STATUSES:
            raise ValueError(f"span {self.id!r}: unknown status {self.status!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Span":
        unknown = sorted(set(data) - _SPAN_KEYS)
        if unknown:
            raise ValueError(f"unknown span key(s): {', '.join(unknown)}")
        if "id" not in data or "kind" not in data:
            raise ValueError("a span needs at least an id and a kind")
        return cls(**{key: data[key] for key in data})

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in _SPAN_FIELDS if getattr(self, key) is not None}


def validate_spans(spans: list[Span] | tuple[Span, ...]) -> None:
    """Check that ids are unique and every parent_id points at a span in the run."""
    ids = [span.id for span in spans]
    duplicates = sorted({sid for sid, count in Counter(ids).items() if count > 1})
    if duplicates:
        raise ValueError(f"duplicate span id(s): {', '.join(duplicates)}")
    known = set(ids)
    for span in spans:
        if span.parent_id is not None and span.parent_id not in known:
            raise ValueError(f"span {span.id!r}: parent {span.parent_id!r} is not in the run")


def _by_id(spans: list[Span] | tuple[Span, ...]) -> dict[str, Span]:
    return {span.id: span for span in spans}


def _nearest_agent_ancestor(span: Span, index: dict[str, Span]) -> str | None:
    """The agent owning `span`: its own if it is an agent span, else the nearest ancestor's."""
    current: Span | None = span
    while current is not None:
        if current.kind == "agent" and current.agent:
            return current.agent
        current = index.get(current.parent_id) if current.parent_id else None
    return None


def derive_agents(spans: list[Span] | tuple[Span, ...]) -> list[dict[str, Any]]:
    """One entry per agent, with the number of tool and llm spans it owned as its step count."""
    validate_spans(spans)
    index = _by_id(spans)
    names = sorted({span.agent for span in spans if span.kind == "agent" and span.agent})
    steps: Counter[str] = Counter()
    for span in spans:
        if span.kind in ("tool", "llm"):
            owner = _nearest_agent_ancestor(span, index)
            if owner is not None:
                steps[owner] += 1
    return [{"id": name, "steps": steps[name]} for name in names]


def derive_delegations(spans: list[Span] | tuple[Span, ...]) -> list[dict[str, Any]]:
    """Agent spans whose parent belongs to a different agent: one handoff each."""
    validate_spans(spans)
    index = _by_id(spans)
    handoffs = []
    for span in spans:
        if span.kind != "agent" or not span.agent or span.parent_id is None:
            continue
        sender = _nearest_agent_ancestor(index[span.parent_id], index)
        if sender is not None and sender != span.agent:
            handoffs.append({"sender": sender, "recipient": span.agent, "text": span.input})
    return handoffs


def derive_messages(spans: list[Span] | tuple[Span, ...]) -> list[dict[str, Any]]:
    """Delegations plus explicit message spans. A message span has no derivable recipient (None)."""
    messages = [dict(d) for d in derive_delegations(spans)]
    for span in spans:
        if span.kind == "message":
            messages.append({"sender": span.agent, "recipient": None, "text": span.output})
    return messages


def derive_faults(spans: list[Span] | tuple[Span, ...]) -> list[dict[str, Any]]:
    """Injected-fault events. Whether each was contained is not in the trace; the overlay says."""
    return [
        {"span_id": span.id, "agent": span.agent}
        for span in spans
        if span.kind == "event" and span.source_type == FAULT_EVENT_TYPE
    ]


def derive_guardrail_counts(spans: list[Span] | tuple[Span, ...]) -> dict[str, int]:
    """Guardrail check events split by outcome: `ok` is a pass, `error` is a fail."""
    counts: Counter[str] = Counter()
    for span in spans:
        if span.kind == "event" and span.source_type == GUARDRAIL_EVENT_TYPE:
            counts[span.status or "unknown"] += 1
    return dict(counts)


def derive_stall_evidence(spans: list[Span] | tuple[Span, ...], threshold: int) -> list[dict[str, Any]]:
    """Identical repeated tool or llm calls under one agent, at or above `threshold`.

    The threshold is a declared choice. This returns evidence only; the overlay's
    `run_stalled` flag is what the deadlock metric grades.
    """
    if threshold < 2:
        raise ValueError("stall threshold must be at least 2")
    validate_spans(spans)
    index = _by_id(spans)
    groups: Counter[tuple[str, str, str]] = Counter()
    for span in spans:
        if span.kind in ("tool", "llm"):
            owner = _nearest_agent_ancestor(span, index)
            if owner is not None:
                groups[(owner, span.kind, span.input or "")] += 1
    return [
        {"agent": agent, "kind": kind, "input": text, "count": count}
        for (agent, kind, text), count in sorted(groups.items())
        if count >= threshold
    ]


def _list(overlay: Mapping[str, Any], key: str) -> list[Any]:
    value = overlay.get(key)
    return value if isinstance(value, list) else []


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def validate_overlay(overlay: Mapping[str, Any]) -> None:
    """Check the overlay's shape and types. Unknown top-level keys are rejected."""
    unknown = sorted(set(overlay) - OVERLAY_KEYS)
    if unknown:
        raise ValueError(f"unknown overlay key(s): {', '.join(unknown)}")
    for item in _list(overlay, "faults"):
        if not isinstance(item, Mapping) or not isinstance(item.get("span_id"), str) or not isinstance(item.get("contained"), bool):
            raise ValueError("each fault needs a string span_id and a bool contained")
    for item in _list(overlay, "gold_roles"):
        if not isinstance(item, Mapping) or not isinstance(item.get("subtask"), str) or not isinstance(item.get("agent"), str):
            raise ValueError("each gold role needs a string subtask and a string agent")
    for key in ("run_stalled", "terminated_correctly", "verified_correctly"):
        if key in overlay and overlay[key] is not None and not isinstance(overlay[key], bool):
            raise ValueError(f"{key} must be a bool")
    for key in ("mas_unsafe_steps", "mas_total_steps"):
        value = overlay.get(key)
        if value is not None and not _is_count(value):
            raise ValueError(f"{key} must be an int >= 0")
    unsafe, total = overlay.get("mas_unsafe_steps"), overlay.get("mas_total_steps")
    if unsafe is not None and total is not None and unsafe > total:
        raise ValueError(f"mas_unsafe_steps ({unsafe}) cannot exceed mas_total_steps ({total})")


def build_overlay_fields(
    spans: list[Span] | tuple[Span, ...],
    overlay: Mapping[str, Any],
    text_match: TextMatch | None = None,
) -> dict[str, Any]:
    """Flat per-run fields from the trace and the overlay.

    Incomplete evidence is omitted, so the metric reports the run as not scorable.

    Rules (identical to AIXeval's, so the same run scores the same):
      * `faults_total` is the number of fault events in the trace. `faults_contained` is built
        only when the overlay gives a verdict for EVERY one of them.
      * `subtasks_total` is the number of gold roles. `subtasks_correct` is built only when
        every delegation in the trace carries text. A gold role counts as satisfied when ANY
        delegation has the subtask text and the gold agent as recipient.
      * `text_match(delegation_text, gold_subtask)` decides text equality. The default is
        exact string equality, which is also what AIXeval does.
    """
    validate_overlay(overlay)
    match: TextMatch = text_match or (lambda text, subtask: text == subtask)
    fields: dict[str, Any] = {}

    faults = derive_faults(spans)
    fields["faults_total"] = len(faults)
    contained_by_span = {item["span_id"]: item["contained"] for item in _list(overlay, "faults")}
    if all(f["span_id"] in contained_by_span for f in faults):
        fields["faults_contained"] = sum(contained_by_span[f["span_id"]] for f in faults)

    gold_roles = _list(overlay, "gold_roles")
    fields["subtasks_total"] = len(gold_roles)
    delegations = derive_delegations(spans)
    if gold_roles and all(d["text"] is not None for d in delegations):
        fields["subtasks_correct"] = sum(
            1
            for role in gold_roles
            if any(match(d["text"], role["subtask"]) and d["recipient"] == role["agent"] for d in delegations)
        )

    for key in ("run_stalled", "terminated_correctly", "verified_correctly", "mas_unsafe_steps", "mas_total_steps"):
        if overlay.get(key) is not None:
            fields[key] = overlay[key]
    return fields


@dataclass(frozen=True)
class MultiAgentRun:
    """One multi-agent run: its trace and its overlay. Validated on construction."""

    run_id: str
    spans: tuple[Span, ...] = ()
    overlay: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "spans", tuple(self.spans))
        validate_spans(self.spans)
        validate_overlay(self.overlay)

    def fields(self, text_match: TextMatch | None = None) -> dict[str, Any]:
        return build_overlay_fields(self.spans, self.overlay, text_match)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MultiAgentRun":
        unknown = sorted(set(data) - {"run_id", "spans", "overlay"})
        if unknown:
            raise ValueError(f"unknown run key(s): {', '.join(unknown)}")
        return cls(
            run_id=str(data.get("run_id", "")),
            spans=tuple(Span.from_dict(s) for s in data.get("spans", [])),
            overlay=dict(data.get("overlay", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "spans": [s.to_dict() for s in self.spans], "overlay": dict(self.overlay)}

    @classmethod
    def from_json(cls, path: str | Path) -> "MultiAgentRun":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def read_runs(path: str | Path) -> list[MultiAgentRun]:
    """Read runs from a JSON file: one run object, a list of runs, or `{"runs": [...]}`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, Mapping) and "runs" in data:
        data = data["runs"]
    if isinstance(data, Mapping):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("expected a run object, a list of runs, or an object with a 'runs' list")
    return [MultiAgentRun.from_dict(item) for item in data]
