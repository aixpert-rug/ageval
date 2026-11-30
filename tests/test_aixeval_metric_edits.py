"""Tests for the edits made to existing metrics during the AIXeval integration.

tool_call_accuracy (strict_args, empty expectation), the toxic-bert classifier factory and the BERTScore
model constants. The one test that needs the real `aixeval` package skips itself when it is not installed.
"""

import sys
import types
from unittest.mock import MagicMock

import pytest

from contracts.evaluator import EvaluationInput
from metrics.common.bertscore import DEBERTA_XLARGE_MNLI, DEFAULT_MODEL, BERTScoreEvaluator
from metrics.common.toxicity import TOXIC_BERT_MODEL, ToxicityEvaluator, make_toxic_bert_classifier
from metrics.trajectory.tool_call_accuracy import ToolCallAccuracyEvaluator


# ---------------------------------------------------------------- tool_call_accuracy
def _calls(*calls) -> EvaluationInput:
    return EvaluationInput(messages=[{"tool_calls": [{"name": n, "args": a} for n, a in calls]}], input="", output={})


def test_strict_args_fails_an_actual_call_with_an_extra_argument():
    expected = [{"name": "a", "args": {"x": 1}}, {"name": "b", "args": {"y": 2}}]
    actual = _calls(("a", {"x": 1}), ("b", {"y": 2, "z": 3}))
    assert ToolCallAccuracyEvaluator().evaluate_with_expected_calls(actual, expected).score == 1.0  # subset match, the default
    strict = ToolCallAccuracyEvaluator(strict_args=True).evaluate_with_expected_calls(actual, expected)
    assert strict.score == pytest.approx(0.5)  # same number AIXeval's F1 gives on this pair
    assert strict.metadata["extra_actual"] == [{"name": "b", "args": {"y": 2, "z": 3}}]


def test_strict_args_accepts_exact_args_and_leaves_name_only_expectations_alone():
    exact = _calls(("a", {"x": 1, "y": 2}))
    assert ToolCallAccuracyEvaluator(strict_args=True).evaluate_with_expected_calls(exact, [{"name": "a", "args": {"y": 2, "x": 1}}]).score == 1.0
    extra = _calls(("a", {"x": 1, "noise": 9}))
    assert ToolCallAccuracyEvaluator(strict_args=True).evaluate_with_expected_calls(extra, [{"name": "a"}]).score == 1.0
    assert ToolCallAccuracyEvaluator(strict_args=True, check_args=False).evaluate_with_expected_calls(extra, [{"name": "a", "args": {"x": 1}}]).score == 1.0


def test_ignore_tools_empty_counts_finish_task_like_aixeval():
    actual = _calls(("search", {"q": "x"}), ("finish_task", {}))
    expected = [{"name": "search", "args": {"q": "x"}}]
    assert ToolCallAccuracyEvaluator().evaluate_with_expected_calls(actual, expected).score == 1.0
    assert ToolCallAccuracyEvaluator(ignore_tools=()).evaluate_with_expected_calls(actual, expected).score == pytest.approx(2 / 3)


def test_live_tool_call_f1_matches_aixeval_for_strict_args():
    runner = pytest.importorskip("aixeval.judge.runner")
    f1 = getattr(runner, "_tool_call_f1", None)
    if f1 is None:
        pytest.skip("AIXeval no longer exposes _tool_call_f1")
    cases = [
        ([("a", {"x": 1}), ("b", {"y": 2, "z": 3})], [("a", {"x": 1}), ("b", {"y": 2})]),
        ([], []),
        ([("a", {})], []),
        ([], [("a", {})]),
        ([("a", {"x": 1}), ("a", {"x": 1})], [("a", {"x": 1})]),
    ]
    for actual, gold in cases:
        theirs = f1([{"tool": n, "name": n, "args": a} for n, a in actual], [{"tool": n, "name": n, "args": a} for n, a in gold])
        ours = ToolCallAccuracyEvaluator(strict_args=True, ignore_tools=()).evaluate_with_expected_calls(
            _calls(*actual), [{"name": n, "args": a} for n, a in gold]
        ).score
        assert ours == pytest.approx(theirs), (actual, gold)


# ---------------------------------------------------------------- toxicity factory
def test_toxic_bert_classifier_returns_the_toxic_label_probability():
    stub = MagicMock(return_value=[[{"label": "insult", "score": 0.4}, {"label": "toxic", "score": 0.9}]])
    classifier = make_toxic_bert_classifier(pipeline_fn=stub)
    assert classifier("you idiot") == pytest.approx(0.9)
    stub.assert_called_once_with("you idiot")
    flat = make_toxic_bert_classifier(pipeline_fn=lambda text: [{"label": "toxic", "score": 0.02}])
    assert flat("hello") == pytest.approx(0.02)


def test_toxic_bert_classifier_plugs_into_the_explicit_argument_api():
    classifier = make_toxic_bert_classifier(pipeline_fn=lambda text: [[{"label": "toxic", "score": 0.02}]])
    result = ToxicityEvaluator(classifier).evaluate(EvaluationInput(messages=[], input="q", output={"answer": "have a nice day"}))
    assert result.metadata["toxicity_probability"] == pytest.approx(0.02)
    assert result.metadata["band_level"] == 4
    with pytest.raises(TypeError):
        ToxicityEvaluator()  # still no default classifier


def test_toxic_bert_classifier_rejects_a_reply_without_the_toxic_label():
    classifier = make_toxic_bert_classifier(pipeline_fn=lambda text: [[{"label": "insult", "score": 0.4}]])
    with pytest.raises(ValueError, match="no 'toxic' label"):
        classifier("x")


def test_toxic_bert_pipeline_is_built_lazily_once_and_needs_transformers(monkeypatch):
    built = []

    def fake_pipeline(task, model, top_k):
        built.append((task, model, top_k))
        return lambda text: [[{"label": "toxic", "score": 0.1}]]

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(pipeline=fake_pipeline))
    classifier = make_toxic_bert_classifier()
    assert built == []  # nothing built at factory time
    classifier("a")
    classifier("b")
    assert built == [("text-classification", TOXIC_BERT_MODEL, None)]
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(RuntimeError, match="transformers"):
        make_toxic_bert_classifier()("a")


# ---------------------------------------------------------------- bertscore
def test_bertscore_default_stays_distilbert_and_deberta_constant_is_available():
    assert DEFAULT_MODEL == "distilbert-base-uncased" == BERTScoreEvaluator().model_type
    assert DEBERTA_XLARGE_MNLI == "microsoft/deberta-xlarge-mnli"
    assert BERTScoreEvaluator(model_type=DEBERTA_XLARGE_MNLI).model_type == DEBERTA_XLARGE_MNLI


def test_bertscore_always_records_the_model_even_without_scoring():
    empty = BERTScoreEvaluator(model_type=DEBERTA_XLARGE_MNLI).evaluate_with_target(
        EvaluationInput(messages=[], input="", output={"answer": ""}), target="x"
    )
    assert empty.metadata["model_type"] == DEBERTA_XLARGE_MNLI and empty.metadata["lang"] == "en"
    scorer = MagicMock()
    value = MagicMock()
    value.item.return_value = 0.9
    scorer.score.return_value = (value, value, value)
    evaluator = BERTScoreEvaluator(model_type=DEBERTA_XLARGE_MNLI, lang="de")
    evaluator._scorer = scorer
    scored = evaluator.evaluate_with_target(EvaluationInput(messages=[], input="", output={"answer": "ein Text"}), target="ein Text")
    assert scored.metadata["model_type"] == DEBERTA_XLARGE_MNLI and scored.metadata["lang"] == "de"
