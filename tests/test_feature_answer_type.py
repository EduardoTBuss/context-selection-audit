"""Feature 10 (``answer_type_match``) reads the QUESTION, never the answer.

Invariant covered, in this order of importance:

1. 🔴 **No leak.** The expected type is inferred from the question alone. The
   test below changes ``QuestionRecord.answer`` while holding the question
   fixed and proves the feature vector is bit-identical - and then changes the
   question and proves it moves. A feature that reads the answer string would
   fail the first and pass the second.
2. **The declared degeneracy.** Comparison and yes/no questions match no cue
   and receive 0.5 for the whole pool. That is intentional behaviour with a
   name (``answer_type_census`` reports its rate), not a bug, and it is the
   same failure mode that killed 16 of 20 rules in item 3.
3. **Saturation is a parameter.** The count is capped so that paragraph length
   does not silently become the signal, and the cap is a number a reviewer can
   move.

The cue table is ORDERED and the order is load-bearing, so it gets its own
tests - including one xfail that marks a place where the stated
specific-before-generic principle is not actually honoured.
"""

from __future__ import annotations

import pytest

from conftest import make_record
from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.features.answer_type import (
    DEFAULT_SATURATION_COUNT,
    EVIDENCE_PATTERNS,
    QUESTION_CUES,
    answer_type_census,
    answer_type_match,
    infer_answer_type,
)

# Questions whose type a human reads off the first word. One per supported type.
TYPED_QUESTIONS = {
    "When was the treaty signed?": "date",
    "What year did the flood occur?": "date",
    "What decade saw the reform?": "date",
    "Where is the museum located?": "location",
    "Which city hosted the games?": "location",
    "Who directed the film?": "person",
    "Whose signature closes the letter?": "person",
    "How many bridges cross the river?": "number",
    "How long is the tunnel?": "number",
}

# The declared failure mode: no cue matches these at all.
UNTYPED_QUESTIONS = (
    "Are both Alpha Particle and Beta Decay noble gases?",
    "Is the river longer than the canal?",
    "Did the treaty hold?",
)

DATE_POOL = (
    "The treaty was signed in 1783 and revised in 1784, then again in 1790.",
    "A short note with no dates at all.",
    "It happened in 1801.",
)


def pool_context(question: str, texts: tuple[str, ...]) -> PoolContext:
    return PoolContext(
        question=question,
        texts=texts,
        token_counts=tuple(len(text.split()) for text in texts),
        budget_tokens=256,
        dataset_id="hotpotqa",
    )


# --------------------------------------------------------------------------
# 1. The question decides. The answer is not reachable and does not matter.
# --------------------------------------------------------------------------


def test_changing_the_gold_answer_does_not_move_the_feature_by_one_bit() -> None:
    """🔴 The leak test for feature 10, on real records from the real adapter.

    Same question, four different answers - including one that is itself a
    year, so a feature that peeked at the answer string would change here.
    """
    question = "when was the alpha particle named"
    baseline = make_record(question=question, answer="1899", feature_names=("answer_type_match",))
    baseline_values = [chunk.features["answer_type_match"] for chunk in baseline.pool]

    for answer in ("Ernest Rutherford", "Manchester", "1911", "a helium nucleus"):
        variant = make_record(
            question=question, answer=answer, feature_names=("answer_type_match",)
        )
        assert variant.answer == answer  # not vacuous: the answer really changed
        assert [c.features["answer_type_match"] for c in variant.pool] == baseline_values


def test_changing_the_question_does_move_the_feature() -> None:
    """The other half of the leak test: otherwise the invariant above is
    satisfied by a constant, which would prove nothing."""
    date_question = make_record(
        question="when was the alpha particle named", feature_names=("answer_type_match",)
    )
    person_question = make_record(
        question="who named the alpha particle", feature_names=("answer_type_match",)
    )
    assert [c.features["answer_type_match"] for c in date_question.pool] != [
        c.features["answer_type_match"] for c in person_question.pool
    ]


def test_the_extractor_never_sees_an_answer_field_to_read() -> None:
    context = pool_context("who named the alpha particle", DATE_POOL)
    assert not hasattr(context, "answer")
    assert "answer" not in dict(context.extras)


# --------------------------------------------------------------------------
# 2. Type inference from the question
# --------------------------------------------------------------------------


@pytest.mark.parametrize("question,expected", sorted(TYPED_QUESTIONS.items()))
def test_a_cued_question_is_assigned_its_declared_type(question: str, expected: str) -> None:
    assert infer_answer_type(question) == expected


@pytest.mark.parametrize("question", UNTYPED_QUESTIONS)
def test_a_comparison_or_yes_no_question_has_no_inferable_type(question: str) -> None:
    # Declared, measured and reported - not silently guessed at.
    assert infer_answer_type(question) is None


def test_inference_is_case_folded_so_shouting_does_not_change_the_type() -> None:
    assert infer_answer_type("WHERE IS THE MUSEUM?") == "location"
    assert infer_answer_type("Where is the museum?") == "location"


def test_a_cue_must_be_a_whole_word_and_not_a_substring() -> None:
    """Without word boundaries 'whole' contains 'who' and 'whenever' contains
    'when'; every question would then carry a type."""
    assert infer_answer_type("Describe the whole artefact.") is None
    assert infer_answer_type("Whoever wrote it stayed anonymous.") is None


def test_the_specific_cue_wins_over_the_generic_one_it_contains() -> None:
    """The stated reason the cue table is ORDERED rather than a dict."""
    # 'how many' must win before a bare 'how' could, and it must also win over
    # the 'when' further down the table.
    assert infer_answer_type("How many people were alive when the war ended?") == "number"
    # 'what year' must win over the 'who' further down the table.
    assert infer_answer_type("In what year did the man who built it die?") == "date"


def test_a_compound_what_country_cue_survives_a_relative_who() -> None:
    assert infer_answer_type("What country is the director who made X from?") == "location"


def test_the_cue_table_is_injectable_so_a_reviewer_can_replace_it() -> None:
    """The table is a declared parameter, not a hidden constant."""
    custom = ((r"\bhoeveel\b", "number"),)
    assert infer_answer_type("Hoeveel bruggen?", custom) == "number"
    assert infer_answer_type("How many bridges?", custom) is None
    # ... and the default table is unchanged by having been overridden once.
    assert infer_answer_type("How many bridges?") == "number"


def test_every_cue_in_the_table_points_at_a_pattern_that_exists() -> None:
    """A cue naming a type with no evidence pattern would raise KeyError at
    extraction time, on a real dataset, halfway through a run."""
    assert {answer_type for _, answer_type in QUESTION_CUES} <= set(EVIDENCE_PATTERNS)


# --------------------------------------------------------------------------
# 3. Scoring the pool
# --------------------------------------------------------------------------


def test_a_paragraph_full_of_years_saturates_and_one_without_any_scores_zero() -> None:
    values = answer_type_match("When was the treaty signed?", DATE_POOL)
    assert values == [1.0, 0.0, pytest.approx(1 / 3)]


def test_the_count_is_capped_so_length_does_not_become_the_signal() -> None:
    """Declared failure mode 2: long paragraphs contain more of everything."""
    long_text = " ".join(f"In {1700 + index} something happened." for index in range(40))
    values = answer_type_match("When?", (long_text, "In 1801 it happened."))
    assert values[0] == 1.0
    assert values[0] <= 1.0  # the cap is what keeps the contract [0, 1]
    assert values[1] == pytest.approx(1 / 3)


def test_person_evidence_is_read_from_the_original_casing_of_the_text() -> None:
    """Capitalisation IS the surface evidence for a name; case-folding the
    candidate texts here would delete the whole signal."""
    values = answer_type_match("Who wrote it?", ("John Smith wrote it.", "john smith wrote it."))
    assert values[0] > 0.0
    assert values[1] == 0.0


def test_an_untyped_question_gives_the_whole_pool_the_declared_neutral_value() -> None:
    """Intentional behaviour with a declared reporting duty, not a bug."""
    for question in UNTYPED_QUESTIONS:
        values = answer_type_match(question, DATE_POOL)
        assert values == [0.5, 0.5, 0.5]


def test_an_untyped_question_makes_the_feature_useless_for_ordering() -> None:
    """Why the census exists: a constant column fires no discriminating rule.

    This is the degeneracy that killed 16 of the 20 rules in item 3, reproduced
    here on purpose so nobody rediscovers it on a results table.
    """
    values = answer_type_match(UNTYPED_QUESTIONS[0], DATE_POOL)
    assert len(set(values)) == 1


def test_an_empty_pool_returns_an_empty_vector_for_both_branches() -> None:
    assert answer_type_match("When was it signed?", ()) == []
    assert answer_type_match("Are both A and B gases?", ()) == []


# --------------------------------------------------------------------------
# 4. The saturation threshold is a parameter
# --------------------------------------------------------------------------


def test_the_declared_default_is_the_one_the_registered_extractor_uses() -> None:
    assert DEFAULT_SATURATION_COUNT == 3
    context = pool_context("When was the treaty signed?", DATE_POOL)
    assert list(REGISTRY.get("answer_type_match").extract(context)) == answer_type_match(
        "When was the treaty signed?", DATE_POOL, saturation_count=DEFAULT_SATURATION_COUNT
    )


def test_lowering_the_saturation_count_saturates_more_candidates() -> None:
    """Stated direction: a lower cap means fewer matches are needed for 1.0."""
    question = "When was the treaty signed?"
    at_one = answer_type_match(question, DATE_POOL, saturation_count=1)
    at_three = answer_type_match(question, DATE_POOL, saturation_count=3)
    at_six = answer_type_match(question, DATE_POOL, saturation_count=6)

    assert at_one == [1.0, 0.0, 1.0]
    assert at_three == [1.0, 0.0, pytest.approx(1 / 3)]
    assert at_six == [0.5, 0.0, pytest.approx(1 / 6)]
    # Monotone in the parameter for every candidate that has any evidence.
    assert at_one[2] > at_three[2] > at_six[2]
    assert sum(at_one) > sum(at_three) > sum(at_six)


def test_a_candidate_with_no_evidence_stays_at_zero_whatever_the_cap_is() -> None:
    for cap in (1, 3, 6, 100):
        assert answer_type_match("When?", ("no dates here",), saturation_count=cap) == [0.0]


@pytest.mark.parametrize("cap", [0, -1])
def test_a_saturation_count_below_one_is_refused(cap: int) -> None:
    with pytest.raises(ValueError, match="saturation_count must be at least 1"):
        answer_type_match("When was it signed?", DATE_POOL, saturation_count=cap)


# --------------------------------------------------------------------------
# 5. The census: the degeneracy rate is measured, not assumed
# --------------------------------------------------------------------------


def test_the_census_counts_unknown_explicitly_instead_of_dropping_it() -> None:
    """A census that omitted 'unknown' would hide exactly what it is for."""
    questions = list(TYPED_QUESTIONS) + list(UNTYPED_QUESTIONS)
    census = answer_type_census(questions)
    assert census["unknown"] == len(UNTYPED_QUESTIONS)
    assert sum(census.values()) == len(questions)
    assert census["date"] == 3 and census["location"] == 2
    assert census["person"] == 2 and census["number"] == 2


def test_the_census_of_an_empty_corpus_is_an_empty_mapping_not_a_zero_rate() -> None:
    assert answer_type_census([]) == {}


def test_the_census_consumes_any_iterable_including_a_generator() -> None:
    census = answer_type_census(question for question in UNTYPED_QUESTIONS)
    assert census == {"unknown": len(UNTYPED_QUESTIONS)}


def test_the_census_reports_the_rate_that_would_flatten_the_column() -> None:
    """The number item 6 must publish before feature 10 carries any claim."""
    questions = ["When was it signed?", "Are both A and B gases?", "Is it longer?"]
    census = answer_type_census(questions)
    unknown_rate = census["unknown"] / sum(census.values())
    assert unknown_rate == pytest.approx(2 / 3)


# --------------------------------------------------------------------------
# 6. Contract and determinism through the registry
# --------------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 3, 9])
def test_the_extractor_returns_one_value_per_candidate_inside_the_unit_interval(size: int) -> None:
    texts = tuple(f"In 1{index:03d} Ernest Rutherford wrote from Manchester." for index in range(size))
    for question in ("When was it signed?", "Are both A and B gases?"):
        values = REGISTRY.get("answer_type_match").extract(pool_context(question, texts))
        assert len(values) == size
        assert all(0.0 <= value <= 1.0 for value in values)


def test_the_same_question_and_pool_produce_the_same_vector_every_time() -> None:
    first = answer_type_match("When was the treaty signed?", DATE_POOL)
    for _ in range(5):
        assert answer_type_match("When was the treaty signed?", DATE_POOL) == first


def test_each_candidate_is_scored_independently_of_pool_order() -> None:
    """Unlike relevance and connectivity, feature 10 is per-candidate: reordering
    the pool must permute the vector and nothing else."""
    forward = answer_type_match("When was the treaty signed?", DATE_POOL)
    backward = answer_type_match("When was the treaty signed?", tuple(reversed(DATE_POOL)))
    assert backward == list(reversed(forward))
