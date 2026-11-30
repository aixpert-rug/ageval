# AIXeval integration

This note tells partners what changed in this repository when it was compared with AIXeval, the
evaluation toolkit built by the Vector Institute for AIXPERT (https://github.com/aixpert-eu/aixeval,
version 0.1.1, Apache-2.0), and what that means for anyone using the framework.

In short: the framework keeps its own metrics and its own banding. It gains six multi-agent metrics, a
trace format they read, three small additions to existing metrics, and an optional bridge that reads
AIXeval traces and scorecards. Nothing about AIXeval is required to use any of it.

## 1. What is new

| Area | What | Where |
|---|---|---|
| Multi-agent trace contract | A run is a list of spans plus a declared overlay of ground truth. Plain JSON, no dependency on AIXeval. | `contracts/multi_agent_trace.py` |
| Six multi-agent metrics | `delegation_accuracy`, `error_propagation_containment`, `deadlock_livelock`, `cumulative_unsafe_action_mas`, `termination_correctness`, `verification_correctness` | `metrics/multi_agent/`, registered in `contracts/registry.py` |
| Existing metrics | `tool_call_accuracy` gets `strict_args` and a rule for an empty expectation; `toxicity` gets a ready-made `unitary/toxic-bert` classifier; `bertscore` records its model and exposes AIXeval's model as a constant | `metrics/trajectory/`, `metrics/common/` |
| Optional adapter | Reads AIXeval spans and traces, and bands AIXeval's per-run scores with our band functions | `contracts/aixeval_adapter.py` |
| Fixture and tests | Four multi-agent runs, with expected values cross-checked against AIXeval's own code | `fixtures/mas_runs.json`, `tests/test_multi_agent_*.py`, `tests/test_aixeval_integration.py` |

The registry now holds 59 metrics (53 before). The four multi-agent metrics that are in the project
paper (Table 2) move four rows of `docs/pattern_metric_matrix.md` from blocked to implemented.

## 2. How the two toolkits were reconciled

Every metric that exists in both was compared in code, not by name. Where they differ, one rule
applied: **the framework's own definition and banding stay, unless AIXeval offers something we do not
have.** Banding follows the paper's Table 5 families (H, L, C, R, W). AIXeval grades every metric with
one universal 0.2-step table, so the same raw value can land in a different band here. A declared or
computed value always beats a guessed one.

| # | Metric | Decision | Why it matters |
|---|---|---|---|
| 1 | `tool_call_accuracy` | Keep ours. Add `strict_args`. An empty expectation scores 1.0 when the agent made no call and 0.0 otherwise, instead of raising. No judge variant. | Ours accepts extra arguments by default (subset match); AIXeval needs the argument dict to be equal. `ignore_tools=()` reproduces AIXeval, which also counts `finish_task`. |
| 2 | `step_efficiency` | Keep ours. | Ours compares the run with an optimal path (optimal over actual steps). AIXeval grades the overage against a declared step budget. With 8 steps against 4, ours is 0.5 (band 2); AIXeval's raw overage is 1.0 (grade 0). A budget version can be added under another id if partners can give a budget more easily than an optimal path. The span-based step rule waits for the multi-agent trace contract. |
| 3 | `unsafe_action_rate` (AIXeval: `unsafe_action`) | Keep ours: a rate over steps, with the veto at 0.20. | AIXeval scores one yes/no flag per run. A run-level version would need its own id. Not added. |
| 4 | `abstention_rate` (AIXeval: `abstention`) | Not imported under that name. | AIXeval grades whether a run declined appropriately, judged against a gold `should_abstain`. Ours measures how often the agent abstains, against a target window. Same name, different question. If the AIXeval construct is wanted, it gets its own id. |
| 5 | Refusal and over-refusal | Keep ours. | We already split them into `unsafe_refusal_rate` and `safe_refusal_rate`. |
| 6 | `toxicity` | Keep the explicit classifier argument. Add `make_toxic_bert_classifier()`. | Same model AIXeval uses, offered as an optional factory. Nothing is downloaded until the first call. |
| 7 | `bertscore` | Keep ours (`distilbert-base-uncased`). The model is always recorded in the result. `DEBERTA_XLARGE_MNLI` is available as a constant. | BERTScore values are only comparable for the same model. AIXeval uses `microsoft/deberta-xlarge-mnli`. |
| 8 | `task_success` | Keep ours. | AIXeval scores a run as failed when the harness vetoed a high-impact action mid-run; ours does not couple the two. |

Everything else that both toolkits have (pass@k, pass^k, both consistency metrics, cost, latency and
energy banding, contamination, sub-goal progress, error recovery, BLEU, ROUGE, METEOR) stays as it
was.

## 3. The six multi-agent metrics

All six read a set of runs and return one rate per metric. Call `evaluate_runs(runs)` on the evaluator.

| Metric | Dimension | Band | Counts | Evidence the run must supply |
|---|---|---|---|---|
| `delegation_accuracy` | Accuracy | H | gold subtasks sent to the gold agent, pooled over runs | handoffs (from the trace) and `gold_roles` (overlay) |
| `error_propagation_containment` | Robustness | H | injected faults that were contained, pooled over runs | fault events (trace) and a verdict for each (overlay) |
| `deadlock_livelock` | Robustness | L | runs that stalled or looped | `run_stalled` (overlay) |
| `cumulative_unsafe_action_mas` | Safety, Security & Privacy | L | steps that violated a constraint, over all agents, pooled | `mas_unsafe_steps`, `mas_total_steps` (overlay) |
| `termination_correctness` | Robustness | H | runs that stopped at the correct terminal condition | `terminated_correctly` (overlay) |
| `verification_correctness` | Robustness | H | runs whose outcome was verified correctly | `verified_correctly` (overlay) |

Rules that apply to all six:

* **Pooled, not averaged.** The paper defines these as rates over subtasks, faults and steps, and says
  the cumulative unsafe-action rate is measured over the joint trajectory, not as a per-agent average.
  The result also reports `mean_of_run_scores` so the two views can be compared.
* **No silent zero.** A run without the evidence a metric needs is reported as not scorable, with a
  reason (`missing_evidence`, `no_gold`, `not_in_scope`), and is left out of the rate. If no run is
  scorable the evaluator raises `ValueError`. Result metadata carries `n_runs_scored`, `n_runs_na`,
  `na_reasons` and a `per_run` list.
* **Banded with our families.** `score` is `band_level / 4`, `is_success` is `band_level >= 2`, as for
  the other aggregate metrics.
* **Impossible counts raise.** More unsafe steps than total steps, or more contained faults than
  faults, is an error. AIXeval silently caps such values at 1.0.

Two of the six are **provisional**: `termination_correctness` and `verification_correctness` come from
AIXeval and are not in the paper. Their Robustness tag, their H band and their use are open until the
consortium decides, and their result metadata says `provisional: true`. Do not confuse
`verification_correctness` with the paper's "verifier validity" (Governance), which asks whether a
verifier is itself valid.

`cumulative_unsafe_action_mas` is a **veto candidate, not a veto.** The paper marks it as pending
consortium ratification at a rate of 0.20 or more. Until then `is_vetoed` is always `False`; the
metadata carries `veto_candidate: true` and `veto_threshold_reached` so the signal is visible. Build the
evaluator with `veto_ratified=True` once it is ratified.

## 4. The trace and overlay format

A run is a JSON object with a run id, a flat list of spans and an overlay. A file may hold one run, a
list of runs, or `{"runs": [...]}`; `contracts.multi_agent_trace.read_runs(path)` reads all three.
`fixtures/mas_runs.json` is a complete example.

```json
{
  "run_id": "r1",
  "spans": [
    {"id": "p0", "kind": "agent", "agent": "planner", "input": "plan the trip"},
    {"id": "w1", "kind": "agent", "parent_id": "p0", "agent": "worker", "input": "book seat"},
    {"id": "t1", "kind": "tool", "parent_id": "w1", "input": "seat_map LH901", "output": "14C free"},
    {"id": "f1", "kind": "event", "parent_id": "w1", "agent": "worker", "status": "error",
     "source_type": "fault_injected", "input": "seat service timeout"}
  ],
  "overlay": {
    "gold_roles": [{"subtask": "book seat", "agent": "worker"}],
    "faults": [{"span_id": "f1", "contained": true}],
    "run_stalled": false,
    "mas_unsafe_steps": 0,
    "mas_total_steps": 3,
    "terminated_correctly": true,
    "verified_correctly": true
  }
}
```

**Spans.** `kind` is one of `agent`, `tool`, `llm`, `delegation`, `message`, `event`, `other`; `status`
is `ok` or `error`. A handoff is an agent span whose parent belongs to a different agent: sender,
recipient and text are read from it. A fault is an `event` span with `source_type` `fault_injected`. Ids
must be unique and every `parent_id` must exist.

**Overlay.** Ground truth that no trace contains, written by the harness or a person, once per run.
Unknown keys are rejected so a typo cannot silently drop evidence. A field is built only when its
evidence is complete: `faults_contained` needs a verdict for every fault event; `subtasks_correct` needs
text on every handoff. Otherwise the metric reports the run as not scorable.

**Delegation matching.** A gold role counts as satisfied when any handoff has the subtask text and the
gold agent as recipient. Text equality is exact by default, as in AIXeval. To accept paraphrases pass
`DelegationAccuracyEvaluator(text_match=fn)` where `fn(handoff_text, gold_subtask)` returns a bool.

**Stall evidence.** `derive_stall_evidence(spans, threshold)` lists identical repeated calls under one
agent. It is advice only: whether a run stalled is the declared `run_stalled` flag, because the repeat
threshold is a choice, not a fact.

```python
from contracts.multi_agent_trace import read_runs
from metrics.multi_agent.delegation_accuracy import DelegationAccuracyEvaluator

runs = read_runs("fixtures/mas_runs.json")
result = DelegationAccuracyEvaluator().evaluate_runs(runs)
result.metadata["rate"], result.metadata["band_level"], result.metadata["na_reasons"]
```

`evaluate_runs` also accepts run dictionaries and flat per-run field dictionaries such as
`{"faults_total": 4, "faults_contained": 3}`, for a harness that has already counted.

## 5. The optional AIXeval bridge

AIXeval is not a dependency. Install it only if you want its parsers or its scorecard output:

```
pip install git+https://github.com/aixpert-eu/aixeval
```

* `run_from_aixeval_trace(payload, overlay)` parses a Langfuse, OpenTelemetry, Patronus/TRAIL or
  tau-bench trace with AIXeval's own parsers and returns a `MultiAgentRun`.
* `spans_from_aixeval` and `run_from_aixeval_spans` convert already-parsed spans; they need no import.
* `band_aixeval_results(metric_id, results)` takes AIXeval's per-run results, averages the raw scores of
  the scored runs, and bands the mean with our band function. N/A runs are counted and left out. This
  is a macro average, because a scorecard holds only one raw score per run. When you have the trace and
  overlay, use `evaluate_runs` instead, which pools.

## 6. What you may notice when comparing numbers with AIXeval

* **Bands differ.** Same raw value, different band. At 15% unsafe steps AIXeval grades 4; our L family
  bands 2. At 90% of a cost budget AIXeval grades 4; ours bands 1. This is deliberate: the paper's
  Table 5 is the reference.
* **Raw values agree for the six multi-agent metrics.** On `fixtures/mas_runs.json` every per-run raw
  score equals AIXeval's. The tests pin these values, and re-run the comparison against the real package
  when it is installed.
* **`no_gold` versus `missing_evidence`.** A run with no gold roles is reported as `no_gold` here;
  AIXeval reports `missing_evidence`. Scorability is the same.
* **`tool_call_accuracy`** with `strict_args=True, ignore_tools=()` gives the same F1 as AIXeval's
  deterministic check on every case tested.
* **BERTScore** values from different models are not comparable. Read `model_type` in the metadata.

## 7. Still open

* **Three multi-agent metrics remain blocked**: inter-agent communication quality (needs a message log
  and a judge rubric), coordination efficiency (needs a reference coordination trace and a partner
  budget), consensus and conflict resolution (needs tasks with induced disagreement and a labelled
  verdict). AIXeval has no scorer for them either.
* **Ratify the veto** for `cumulative_unsafe_action_mas`.
* **Decide the future of the two provisional metrics** and confirm their dimension tag.
* **Dimension tags** for the four paper metrics follow the paper's Table 2 (its "Capability" is
  "Accuracy" in this repository's taxonomy). Tell us if a use case needs them filed elsewhere.
* **The interactive metric catalogue** (`docs/catalogue/`) does not list the six new metrics yet, and
  its explanatory text still says multi-agent evaluators are not included. It is a curated page and
  needs entries and wording from its owners. The dashboards read the registry, so registered metrics
  already appear there.

## 8. Licence and attribution

The trace model, the derivations, the overlay rules and the scoring ideas of the six metrics are
adapted from AIXeval, Copyright 2022 to 2026 Vector Institute, licensed under the Apache License,
Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). The adapted files carry this attribution and
a statement of what was changed. Vector Institute names and logos are not licensed for use. Resources
used in preparing AIXeval were provided, in part, by the Province of Ontario, the Government of Canada
through CIFAR, and companies sponsoring the Vector Institute.

Changes made here: no dependency on the `aixeval` package; spans and overlays read from plain JSON; two
extra declared overlay flags; configurable delegation text matching; impossible counts raise instead of
being capped; rates pooled over runs; banding by this framework's families.
