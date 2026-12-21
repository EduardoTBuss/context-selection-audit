"""The tolerant scorers are tolerant of VERBOSITY, not of being wrong.

Covers the invariant that makes them publishable: exact match, token F1 and
containment are three readings of the same answer, reported side by side, and
none of them can be turned into a knob. The cases below are taken from a real
smoke run with Qwen2.5-0.5B on HotpotQA (artifacts/llm_smoke/smoke_results.json),
not invented, because the failure they exist to catch is a real one: the model
answers in full sentences and exact match collapses to 2/20.
"""

from __future__ import annotations

import pytest

from fuzzy_context.llm.scorer import (
    SCORER_VERSIONS,
    containment,
    exact_match,
    is_refusal,
    score_all,
    token_f1,
)


# --------------------------------------------------------------------------
# Tolerance: a verbose but correct answer must stop being scored as wrong
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prediction, gold",
    [
        ("1,400 people", "1,400"),
        ("Yes, Local H and For Against are both from the United States.", "yes"),
        ("The answer is Animorphs.", "Animorphs"),
    ],
)
def test_a_verbose_but_correct_answer_fails_exact_match_and_passes_containment(
    prediction: str, gold: str
) -> None:
    # This is the whole reason the tolerant scorers exist: all three of these
    # were counted as WRONG by exact match in the real smoke run.
    assert exact_match(prediction, [gold]) is False
    assert containment(prediction, [gold]) is True
    assert token_f1(prediction, [gold]) > 0.0


# --------------------------------------------------------------------------
# NOT generosity: this is the pair of tests that keeps the metric honest
# --------------------------------------------------------------------------


def test_a_long_wrong_answer_that_reuses_gold_words_does_not_score() -> None:
    # Shares "united" and "states" with the gold by accident. A metric that
    # scored this would be measuring vocabulary overlap, not correctness.
    prediction = "They are both from the United States, though the states differ."
    assert containment(prediction, ["Germany"]) is False
    assert token_f1(prediction, ["Germany"]) == 0.0


def test_containment_requires_a_contiguous_run_not_scattered_words() -> None:
    # Every gold token is present, but not in order and not adjacent. Allowing
    # this would make containment a bag-of-words check with a fancy name.
    assert containment("New City the York of", ["New York City"]) is False
    assert containment("He lived in New York City for years", ["New York City"]) is True


def test_containment_does_not_forgive_an_incomplete_answer() -> None:
    # Declared asymmetry (see the docstring of containment): it forgives saying
    # MORE, never saying LESS. token_f1 is what catches the partial credit, and
    # that disagreement is why both are reported.
    prediction, gold = "New York City", "Greenwich Village, New York City"
    assert containment(prediction, [gold]) is False
    assert token_f1(prediction, [gold]) > 0.5


# --------------------------------------------------------------------------
# Aliases, refusals and the joint contract
# --------------------------------------------------------------------------


def test_every_scorer_uses_the_best_gold_alias() -> None:
    aliases = ["January 2 2022", "Jan. 2, 2022", "2 January 2022"]
    assert exact_match("Jan 2 2022", aliases) is True  # punctuation normalised
    assert containment("It premiered on 2 January 2022.", aliases) is True
    assert token_f1("2 January 2022", aliases) == 1.0


@pytest.mark.parametrize("scorer", [exact_match, token_f1, containment])
def test_no_scorer_accepts_an_empty_gold_list(scorer) -> None:
    with pytest.raises(ValueError):
        scorer("anything", [])


def test_a_refusal_is_not_an_accuracy_and_is_reported_separately() -> None:
    # A refusal is a SELECTOR failure: the context did not carry the answer.
    # A confident wrong answer is a MODEL failure. Merging them would hide which
    # one the harness caused, and telling them apart is the point of the project.
    scores = score_all("UNKNOWN", ["Ernest Rutherford"])
    assert scores["refused"] is True
    assert scores["exact_match"] is False
    assert scores["containment"] is False
    assert scores["token_f1"] == 0.0

    wrong = score_all("Niels Bohr", ["Ernest Rutherford"])
    assert wrong["refused"] is False  # wrong, but it did answer


def test_score_all_emits_every_declared_scorer_and_nothing_else() -> None:
    # If a scorer is added without being declared, the identity recorded in a
    # manifest would understate what was applied.
    scores = score_all("Animorphs", ["Animorphs"])
    assert set(scores) == {"exact_match", "token_f1", "containment", "refused"}
    assert len(SCORER_VERSIONS) == 3
    assert all(version.endswith("_v1") for version in SCORER_VERSIONS)


def test_an_exact_answer_satisfies_all_three_scorers() -> None:
    scores = score_all("Ernest Rutherford", ["Ernest Rutherford"])
    assert scores["exact_match"] is True
    assert scores["containment"] is True
    assert scores["token_f1"] == 1.0
    assert scores["refused"] is False
