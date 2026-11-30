"""
Optional bridge to AIXeval (Vector Institute, https://github.com/aixpert-eu/aixeval, Apache-2.0).

AIXeval is NOT a dependency of this framework and nothing here imports it at module load.
Install it only when you want to reuse its trace parsers or its per-run scorecard output:

    pip install git+https://github.com/aixpert-eu/aixeval

What this module does

1. `spans_from_aixeval` / `run_from_aixeval_spans` turn AIXeval's parsed spans into this
   framework's `MultiAgentRun`. They need no `aixeval` import: any object with the span
   attributes (`id, kind, parent_id, agent, status, source_type, input, output, start, end`)
   works.
2. `run_from_aixeval_trace` calls AIXeval's own `detect_and_parse` (Langfuse, OpenTelemetry,
   Patronus/TRAIL, tau-bench) on a raw trace payload, then converts. This is the only part
   that needs `aixeval` installed.
3. `band_aixeval_results` applies the unit-of-analysis rule agreed for the integration:
   AIXeval's per-run raw scores are AVERAGED into one rate, then banded with THIS
   framework's band function for the metric. AIXeval's own grade table is ignored.

Averaging per-run raw scores is a macro average. The framework's own MAS evaluators pool
subtasks, faults and steps instead (the paper defines those metrics as pooled rates), so use
`evaluate_runs` whenever you have the trace and overlay, and `band_aixeval_results` only when
all you have is AIXeval's scorecard output. The result says which one it is.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from contracts.banding import Band, higher_is_better_rate_band, lower_is_better_rate_band
from contracts.evaluator import EvaluationResult
from contracts.multi_agent_trace import MultiAgentRun, Span

_SPAN_ATTRS = ("id", "kind", "parent_id", "agent", "status", "source_type", "input", "output", "start", "end")

#: Band family for the metrics whose raw score is a [0, 1] rate. True means higher is better (H),
#: False means lower is better (L). Same families the framework's own evaluators use.
MAS_BAND_DIRECTION: dict[str, bool] = {
    "delegation_accuracy": True,
    "error_propagation_containment": True,
    "deadlock_livelock": False,
    "cumulative_unsafe_action_mas": False,
    "termination_correctness": True,
    "verification_correctness": True,
}


def spans_from_aixeval(spans: Iterable[Any]) -> tuple[Span, ...]:
    """Convert AIXeval `Span` objects (or anything with the same attributes) to this framework's `Span`."""
    return tuple(Span(**{attr: getattr(span, attr, None) for attr in _SPAN_ATTRS}) for span in spans)


def run_from_aixeval_spans(
    run_id: str, aixeval_spans: Iterable[Any], overlay: Mapping[str, Any] | None = None
) -> MultiAgentRun:
    return MultiAgentRun(run_id=run_id, spans=spans_from_aixeval(aixeval_spans), overlay=dict(overlay or {}))


def run_from_aixeval_trace(
    payload: Mapping[str, Any], overlay: Mapping[str, Any] | None = None, run_id: str | None = None
) -> MultiAgentRun:
    """Parse a raw trace payload with AIXeval's parsers and return a `MultiAgentRun`.

    Raises ImportError with install instructions when `aixeval` is not installed.
    """
    try:
        from aixeval.ingest.trace import detect_and_parse  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover - exercised only without aixeval
        raise ImportError(
            "run_from_aixeval_trace needs the optional aixeval package: "
            "pip install git+https://github.com/aixpert-eu/aixeval"
        ) from error
    spans = detect_and_parse(dict(payload))
    identifier = run_id or str(payload.get("id") or payload.get("traceId") or "run")
    return run_from_aixeval_spans(identifier, spans, overlay)


def _default_band(metric_id: str) -> Callable[[float], Band]:
    if metric_id not in MAS_BAND_DIRECTION:
        raise ValueError(
            f"no default band family for {metric_id!r}; pass band_fn "
            f"(known: {', '.join(sorted(MAS_BAND_DIRECTION))})"
        )
    return higher_is_better_rate_band if MAS_BAND_DIRECTION[metric_id] else lower_is_better_rate_band


def band_aixeval_results(
    metric_id: str,
    results: Iterable[Mapping[str, Any]],
    *,
    band_fn: Callable[[float], Band] | None = None,
) -> EvaluationResult:
    """Average AIXeval per-run raw scores into a rate and band it with this framework's band function.

    Args:
        metric_id: the metric both frameworks share, for example "deadlock_livelock".
        results: AIXeval scorecard results, one per run (dicts with `status`, `raw_score` and,
            for N/A, `na_reason`). N/A runs are counted and left out, never scored as 0.
        band_fn: band function to use. Defaults to the H or L family for the six MAS metrics.
    """
    band_of = band_fn or _default_band(metric_id)
    items = list(results)
    if not items:
        raise ValueError("band_aixeval_results requires at least one result.")
    def _is_scored(r: Mapping[str, Any]) -> bool:
        return r.get("status") == "scored" and r.get("raw_score") is not None

    scored = [r for r in items if _is_scored(r)]
    if not scored:
        reasons = dict(Counter(r.get("na_reason") for r in items))
        raise ValueError(f"{metric_id}: no AIXeval result is scored ({reasons}).")
    raw_scores = [float(r["raw_score"]) for r in scored]
    rate = sum(raw_scores) / len(raw_scores)
    band = band_of(rate)
    n_na = len(items) - len(scored)
    return EvaluationResult(
        score=band.level / 4.0,
        explanation=(
            f"Mean of {len(scored)} AIXeval per-run raw score(s) = {rate:.3f}"
            f"{f', {n_na} run(s) N/A' if n_na else ''}; band {band.level} ({band.label}) from this framework's band function."
        ),
        is_success=band.level >= 2,
        metadata={
            metric_id: rate,
            "rate": rate,
            "aggregation": "macro_mean_of_aixeval_run_scores",
            "n_runs": len(items),
            "n_runs_scored": len(scored),
            "n_runs_na": n_na,
            "na_reasons": dict(Counter(r.get("na_reason") for r in items if not _is_scored(r))),
            "band_level": band.level,
            "band_label": band.label,
            "source": "aixeval",
        },
    )
