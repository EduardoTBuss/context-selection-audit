"""The hermetic executor contract spends first, renders exactly, and scores apart.

Only ``RecordingExecutor`` is exercised here. No test loads a model, imports a
provider client, reaches the network, or turns the smoke harness into a result.
"""

from __future__ import annotations

import pytest

from fuzzy_context.llm.executor import (
    CallBudget,
    CallBudgetExceeded,
    RecordingExecutor,
)
from fuzzy_context.llm.identity import DecodingConfig, ModelSnapshot, RunIdentity
from fuzzy_context.llm.prompts import ANSWER_WITH_CONTEXT_V1
from fuzzy_context.llm.scorer import SCORER_VERSION, exact_match, is_refusal, normalize_answer


_REVISION = "0123456789abcdef0123456789abcdef01234567"


def identity(template: str = ANSWER_WITH_CONTEXT_V1) -> RunIdentity:
    return RunIdentity(
        snapshot=ModelSnapshot(repository="research/tiny-model", revision=_REVISION),
        prompt_template=template,
        decoding=DecodingConfig(),
        scorer_version=SCORER_VERSION,
    )


def test_call_budget_refuses_a_zero_limit_at_construction() -> None:
    with pytest.raises(ValueError, match="at least one call"):
        CallBudget(limit=0)


def test_call_budget_raises_on_the_call_that_would_exceed_the_limit() -> None:
    budget = CallBudget(limit=2)
    executor = RecordingExecutor(identity(), budget=budget, answers=("first", "second"))

    executor.generate("q1", "first question", "first context")
    executor.generate("q2", "second question", "second context")
    with pytest.raises(CallBudgetExceeded, match="would exceed"):
        executor.generate("q3", "third question", "third context")

    assert budget.used == 2
    assert budget.remaining == 0
    assert len(executor.prompts) == 2


def test_call_budget_is_spent_before_a_generation_failure() -> None:
    budget = CallBudget(limit=2)
    # RunIdentity permits named formatting fields in addition to its two
    # mandatory inputs. The missing value therefore produces a real render
    # failure inside generate(), after the budget debit and before an answer.
    template = "Context: {context}\nQuestion: {question}\nRun: {missing_run_id}"
    executor = RecordingExecutor(identity(template), budget=budget, answers=("unused",))

    with pytest.raises(KeyError, match="missing_run_id"):
        executor.generate("q1", "question", "context")

    assert budget.used == 1
    assert budget.remaining == 1


def test_remaining_tracks_successful_spends_and_refused_overspend() -> None:
    budget = CallBudget(limit=4)
    assert budget.remaining == 4
    budget.spend(3)
    assert budget.used == 3
    assert budget.remaining == 1
    with pytest.raises(CallBudgetExceeded):
        budget.spend(2)
    assert budget.used == 3
    assert budget.remaining == 1


def test_recording_executor_renders_the_identity_template_verbatim() -> None:
    template = "Evidence:\n{context}\nQuery:\n{question}\nAnswer:"
    executor = RecordingExecutor(identity(template), budget=CallBudget(1), answers=("Rutherford",))
    generation = executor.generate(
        "q-alpha",
        "Who named the alpha particle?",
        "The particle was named by Ernest Rutherford.",
    )

    assert generation.prompt == executor.prompts[0]
    assert "The particle was named by Ernest Rutherford." in generation.prompt
    assert "Who named the alpha particle?" in generation.prompt
    assert generation.question_id == "q-alpha"
    assert generation.text == "Rutherford"


@pytest.mark.parametrize(
    "raw, normalized",
    [
        ("  The   Alpha, Particle!  ", "alpha particle"),
        ("An answer -- with punctuation.", "answer with punctuation"),
        ("A   spaced\tanswer\n", "spaced answer"),
    ],
)
def test_answer_normalization_removes_articles_punctuation_and_extra_space(
    raw: str, normalized: str
) -> None:
    assert normalize_answer(raw) == normalized


def test_exact_match_accepts_any_gold_alias_after_normalization() -> None:
    aliases = ("2 January 2022", "January 2, 2022", "Jan. 2 2022")
    assert exact_match("The January 2 2022", aliases)
    assert not exact_match("January 3 2022", aliases)


def test_exact_match_refuses_an_empty_gold_alias_list() -> None:
    with pytest.raises(ValueError, match="at least one gold answer"):
        exact_match("anything", ())


@pytest.mark.parametrize("prediction", ["UNKNOWN", "unknown.", "  UnKnOwN  "])
def test_refusal_recognizes_the_versioned_literal_in_common_spellings(
    prediction: str,
) -> None:
    assert is_refusal(prediction)


@pytest.mark.parametrize(
    "prediction",
    ["Ernest Rutherford", "I think it was Rutherford", "I do not know", "unknown cause"],
)
def test_wrong_or_uncertain_answers_are_not_reclassified_as_refusals(
    prediction: str,
) -> None:
    # Refusal and hallucination have different owners in the experiment; only
    # the exact prompt literal is allowed to enter the refusal bucket.
    assert not is_refusal(prediction)
