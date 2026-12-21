"""Feature 8 (``question_coverage``) is ABSOLUTE, and that is what distinguishes it.

Invariant covered: coverage is not relevance renamed. The structural difference
is that BM25 (feature 1) is min-max scaled WITHIN THE POOL and therefore purely
relative - in a pool where nothing answers the question, the least useless
candidate still scores 1.0 - while coverage is a proportion of the question's
discriminative terms and stays near zero for everybody there.

The pool named ``NOTHING_COVERS`` below is the evidence for that claim, and it
is the test a reviewer of the paper would ask for. If it ever starts passing
"by accident" (because the two columns became equal), feature 8 has to be
dropped, not defended.

Also pinned here: the document-frequency cut is a PARAMETER. Moving
``max_df_ratio`` moves the output in the stated direction, which is the concrete
meaning of "a threshold a reviewer can move".
"""

from __future__ import annotations

import pytest

from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.features.coverage import (
    DEFAULT_MAX_DF_RATIO,
    discriminative_question_terms,
    question_term_coverage,
)
from fuzzy_context.features.primitives import bm25_relevance

# A pool where NOTHING answers the question. Four unrelated paragraphs, none of
# them about sculpture, marble or Chaeronea.
NOTHING_COVERS_QUESTION = "which sculptor carved the marble lion of Chaeronea"
NOTHING_COVERS = (
    "Quantum chromodynamics describes the strong interaction between quarks.",
    "The migration patterns of arctic terns span both polar regions.",
    "Sourdough fermentation relies on wild yeast and lactic bacteria.",
    "A diesel locomotive converts chemical energy into traction.",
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
# The property that makes feature 8 different from feature 1
# --------------------------------------------------------------------------


def test_bm25_crowns_a_winner_in_a_pool_where_coverage_says_nobody_qualifies() -> None:
    """🔴 The evidence that coverage is NOT relevance renamed.

    Same pool, same question, two columns that disagree by construction:
    min-max scaling forces BM25 to hand out a 1.0 to whichever candidate is
    least useless, while coverage - an absolute proportion - keeps everybody
    low. Only coverage can support the rule "spend no budget when nothing
    covers the question".
    """
    relevance = bm25_relevance(NOTHING_COVERS_QUESTION, NOTHING_COVERS)
    coverage = question_term_coverage(NOTHING_COVERS_QUESTION, NOTHING_COVERS)

    assert max(relevance) == 1.0, "min-max always produces a 1.0 on a non-flat pool"
    assert max(coverage) <= 0.25, coverage
    assert relevance != coverage
    # The BM25 winner is not a good candidate at all: it merely shares a stopword.
    winner = relevance.index(1.0)
    assert coverage[winner] <= 0.25


def test_the_same_disagreement_holds_through_the_registry_columns() -> None:
    rows = REGISTRY.extract_pool(
        ("relevance", "question_coverage"),
        pool_context(NOTHING_COVERS_QUESTION, NOTHING_COVERS),
    )
    relevance = [row["relevance"] for row in rows]
    coverage = [row["question_coverage"] for row in rows]
    assert max(relevance) == 1.0
    assert max(coverage) <= 0.25


def test_coverage_is_invariant_to_a_pool_rescaling_that_moves_every_bm25_value() -> None:
    """Add one strong candidate: BM25 re-scales everybody, coverage does not.

    This is the cleanest statement of "relative versus absolute": the value a
    candidate gets from coverage depends on the QUESTION and on that candidate,
    while its BM25 value depends on who else happens to be in the pool.
    """
    question = "who carved the marble lion"
    base = (
        "A diesel locomotive converts chemical energy into traction.",
        "Sourdough fermentation relies on wild yeast and lactic bacteria.",
    )
    strong = ("The sculptor carved the marble lion from a single block.",)

    coverage_before = question_term_coverage(question, base)
    coverage_after = question_term_coverage(question, base + strong)
    relevance_before = bm25_relevance(question, base)
    relevance_after = bm25_relevance(question, base + strong)

    assert coverage_after[: len(base)] == coverage_before
    assert relevance_after[: len(base)] != relevance_before


# --------------------------------------------------------------------------
# The absolute scale really is absolute
# --------------------------------------------------------------------------


def test_a_candidate_holding_every_discriminative_term_scores_exactly_one() -> None:
    question = "alpha beta gamma"
    texts = ("alpha beta gamma delta", "alpha only here", "nothing relevant at all")
    values = question_term_coverage(question, texts)
    assert values[0] == 1.0
    assert values[1] == pytest.approx(1 / 3)
    assert values[2] == 0.0


def test_several_candidates_may_score_one_at_the_same_time() -> None:
    """Impossible for a min-max scaled feature, routine for an absolute one.

    BM25 would have to rank these two against each other; coverage says both
    cover the question completely, which is the truth.
    """
    texts = ("alpha beta x", "alpha beta y", "gamma delta", "epsilon zeta")
    values = question_term_coverage("alpha beta", texts)
    assert values == [1.0, 1.0, 0.0, 0.0]


def test_every_candidate_may_score_zero_at_the_same_time() -> None:
    values = question_term_coverage("zephyr quokka", ("alpha beta", "gamma delta"))
    assert values == [0.0, 0.0]


def test_repeating_a_term_inside_a_candidate_does_not_raise_its_coverage() -> None:
    """Coverage counts DISTINCT question terms; otherwise it would reward length."""
    once = question_term_coverage("alpha beta", ("alpha beta x", "gamma"))
    many = question_term_coverage("alpha beta", ("alpha alpha alpha beta x", "gamma"))
    assert once == many


# --------------------------------------------------------------------------
# The declared degenerate case: nothing discriminates
# --------------------------------------------------------------------------


def test_a_question_whose_terms_are_in_every_candidate_returns_the_undecided_half() -> None:
    """Intentional behaviour, not a bug: the feature cannot order these.

    0.5 is this project's standing convention for "undecided", the same one
    ``bm25_relevance``/``minmax_unit`` use on a flat pool.
    """
    texts = ("alpha beta one", "alpha beta two", "alpha beta three")
    assert discriminative_question_terms("alpha beta", texts) == frozenset()
    assert question_term_coverage("alpha beta", texts) == [0.5, 0.5, 0.5]


def test_a_question_with_no_lexical_tokens_is_undecided_rather_than_zero() -> None:
    values = question_term_coverage("???", ("alpha beta", "gamma delta"))
    assert values == [0.5, 0.5]


def test_a_single_candidate_pool_can_only_ever_be_undecided_or_zero() -> None:
    """Declared consequence of a POOL-relative document-frequency cut.

    With one candidate the cutoff is 0.9 < 1, so any term the candidate
    actually has is dropped as non-discriminative. Pinned so the degeneracy is
    a known property of tiny pools and not a surprise in a reviewer's hands.
    """
    assert question_term_coverage("alpha beta", ("alpha beta gamma",)) == [0.5]
    assert question_term_coverage("alpha zephyr", ("alpha beta",)) == [0.0]


def test_a_question_term_absent_from_the_whole_pool_still_counts_in_the_denominator() -> None:
    """This is what keeps coverage absolute rather than pool-relative.

    A term nobody has has document frequency 0, which is below any cutoff, so
    it stays in the denominator and drags everybody's coverage down - exactly
    the "nothing here answers the question" signal feature 8 is for.
    """
    terms = discriminative_question_terms("alpha zephyr quokka", ("alpha beta gamma",))
    assert terms == frozenset({"zephyr", "quokka"})
    assert question_term_coverage("alpha zephyr quokka", ("alpha beta gamma",)) == [0.0]


# --------------------------------------------------------------------------
# The threshold is a parameter a reviewer can move
# --------------------------------------------------------------------------


def test_the_declared_default_is_the_one_the_registered_extractor_uses() -> None:
    assert DEFAULT_MAX_DF_RATIO == 0.9
    context = pool_context(NOTHING_COVERS_QUESTION, NOTHING_COVERS)
    assert list(REGISTRY.get("question_coverage").extract(context)) == question_term_coverage(
        NOTHING_COVERS_QUESTION, NOTHING_COVERS, max_df_ratio=DEFAULT_MAX_DF_RATIO
    )


def test_raising_max_df_ratio_admits_function_words_and_lifts_the_stopword_only_candidate() -> None:
    """The direction the parameter moves the output, stated and checked.

    'the' is in every candidate. At the default cut it is dropped, so the
    candidate that shares ONLY 'the' scores 0.0. At 1.0 nothing is dropped, so
    that same candidate scores above zero purely on a function word - which is
    precisely the failure the cut exists to prevent.
    """
    question = "the lion of the marble monument"
    texts = (
        "the marble monument stands here",
        "the lion rests",
        "the monument of stone",
        "the quiet garden",
    )
    strict = question_term_coverage(question, texts, max_df_ratio=0.9)
    permissive = question_term_coverage(question, texts, max_df_ratio=1.0)
    assert strict[3] == 0.0
    assert permissive[3] > 0.0
    assert permissive[3] == pytest.approx(0.2)


def test_lowering_max_df_ratio_can_only_shrink_the_discriminative_term_set() -> None:
    """Monotonicity of the cut: a lower ratio never ADMITS a term."""
    question = "the lion of the marble monument"
    texts = (
        "the marble monument stands here",
        "the lion rests",
        "the monument of stone",
        "the quiet garden",
    )
    previous = discriminative_question_terms(question, texts, max_df_ratio=1.0)
    for ratio in (0.9, 0.75, 0.5, 0.25, 0.1):
        current = discriminative_question_terms(question, texts, max_df_ratio=ratio)
        assert current <= previous, (ratio, sorted(current), sorted(previous))
        previous = current


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.5, 2.0])
def test_a_max_df_ratio_outside_its_domain_is_refused(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"max_df_ratio must be in \(0, 1\]"):
        question_term_coverage("alpha beta", ("alpha beta",), max_df_ratio=ratio)


# --------------------------------------------------------------------------
# Contract and determinism through the registry
# --------------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 3, 9])
def test_the_extractor_returns_one_value_per_candidate_inside_the_unit_interval(size: int) -> None:
    texts = tuple(f"paragraph {index} about the marble lion" for index in range(size))
    values = REGISTRY.get("question_coverage").extract(
        pool_context(NOTHING_COVERS_QUESTION, texts)
    )
    assert len(values) == size
    assert all(0.0 <= value <= 1.0 for value in values)


def test_the_same_pool_produces_the_same_vector_every_time() -> None:
    first = question_term_coverage(NOTHING_COVERS_QUESTION, NOTHING_COVERS)
    for _ in range(5):
        assert question_term_coverage(NOTHING_COVERS_QUESTION, NOTHING_COVERS) == first


def test_coverage_is_case_folded_like_the_rest_of_the_lexical_pipeline() -> None:
    """One tokenizer for the whole project; a second one already moved a number."""
    lower = question_term_coverage("alpha zephyr", ("alpha beta",))
    upper = question_term_coverage("ALPHA ZEPHYR", ("Alpha Beta",))
    assert lower == upper


def test_accented_text_is_not_destroyed_by_the_tokenizer() -> None:
    # The ASCII-only tokenizer that this project already had to fix turned
    # "ação" into ["a", "o"]; coverage rides the unicode-aware one.
    values = question_term_coverage("qual ação gerou o resultado", ("a ação foi registrada", "nada"))
    assert values[0] > values[1]
