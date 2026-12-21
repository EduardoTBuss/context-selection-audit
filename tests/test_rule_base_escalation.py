"""§6.5: asking for a rule base nobody wrote must STOP AND REPORT.

Invariant F. ``NotImplementedError`` here is not a TODO and not a gap to be
patched later: it is the designed behaviour, the point where the dimensionality
experiment hands the decision (clustering, sparse partition, ANFIS) back to
Eduardo and Juliano. These tests exist so that a future agent cannot quietly
"fix" the escalation by inventing rules for 7, 10 or 15 features.
"""

from __future__ import annotations

import itertools

import pytest

from fuzzy_context.engine.fuzzy_rules import (
    APPROVED_RULE_BASES,
    CENTRAL_RULES,
    FEATURES,
    TERMS,
    grid_rule_count,
    rule_base_for,
)

EXTRA = ("position", "dense_score", "question_coverage", "connectivity", "answer_type_match",
         "cross_encoder", "length", "title_match", "numeric_density", "marginal_gain")


def feature_set(n: int) -> tuple[str, ...]:
    """A declared n-feature set: the five core ones plus inventory 6..15."""
    assert 5 <= n <= 15
    return (*FEATURES, *EXTRA[: n - 5])


# --------------------------------------------------------------------------
# F. The one approved rule base
# --------------------------------------------------------------------------


def test_the_five_feature_set_returns_the_twenty_hand_written_rules() -> None:
    rules = rule_base_for(FEATURES)
    assert rules is CENTRAL_RULES
    assert len(rules) == 20
    assert [rule.rule_id for rule in rules] == [f"R{i:02d}" for i in range(1, 21)]


@pytest.mark.parametrize("permutation", [tuple(p) for p in itertools.islice(itertools.permutations(FEATURES), 0, 5)])
def test_the_lookup_is_by_SET_not_by_order(permutation: tuple[str, ...]) -> None:
    assert rule_base_for(permutation) is CENTRAL_RULES
    assert rule_base_for(list(permutation)) is CENTRAL_RULES
    assert rule_base_for(set(permutation)) is CENTRAL_RULES
    assert rule_base_for(frozenset(permutation)) is CENTRAL_RULES


def test_exactly_one_feature_set_has_an_approved_rule_base() -> None:
    assert len(APPROVED_RULE_BASES) == 1
    assert set(APPROVED_RULE_BASES) == {frozenset(FEATURES)}


def test_the_approved_table_cannot_be_extended_at_run_time() -> None:
    with pytest.raises(TypeError):
        APPROVED_RULE_BASES[frozenset(feature_set(7))] = CENTRAL_RULES  # type: ignore[index]
    assert len(APPROVED_RULE_BASES) == 1


# --------------------------------------------------------------------------
# F. Everything else escalates, and the message carries the grid size
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [6, 7, 8, 10, 12, 15])
def test_any_larger_feature_set_escalates_with_the_grid_size(n: int) -> None:
    names = feature_set(n)
    with pytest.raises(NotImplementedError) as excinfo:
        rule_base_for(names)
    message = str(excinfo.value)
    assert f"{n}-feature set" in message
    assert str(grid_rule_count(n)) in message
    assert f"{len(TERMS)}**{n}" in message
    assert "STOP AND REPORT" in message
    assert "6.5" in message


@pytest.mark.parametrize(
    "names",
    [
        FEATURES[:4],
        FEATURES[:1],
        ("relevance", "reliability"),
        (*FEATURES, "position"),
        ("relevance", "reliability", "recency", "redundancy", "dense_score"),
    ],
    ids=["four", "one", "two", "six-superset", "five-but-swapped"],
)
def test_subsets_supersets_and_swaps_all_escalate(names: tuple[str, ...]) -> None:
    with pytest.raises(NotImplementedError, match="no approved hand-written rule base"):
        rule_base_for(names)


def test_a_five_feature_set_that_merely_has_the_right_SIZE_is_not_accepted() -> None:
    swapped = ("relevance", "reliability", "recency", "redundancy", "position")
    with pytest.raises(NotImplementedError) as excinfo:
        rule_base_for(swapped)
    message = str(excinfo.value)
    assert "5-feature set" in message
    assert "243" in message  # 3**5, the full grid for five features


def test_the_escalation_names_who_decides_and_what_the_20_rules_are() -> None:
    with pytest.raises(NotImplementedError) as excinfo:
        rule_base_for(feature_set(10))
    message = str(excinfo.value)
    assert "20 central" in message
    assert "never approved by the" in message and "coauthor" in message
    assert "Eduardo" in message and "Juliano" in message
    assert "not to an agent" in message


def test_an_empty_feature_set_escalates_instead_of_returning_something() -> None:
    with pytest.raises(NotImplementedError, match="0-feature set"):
        rule_base_for(())


def test_duplicates_collapse_to_the_same_set() -> None:
    assert rule_base_for((*FEATURES, "relevance")) is CENTRAL_RULES


# --------------------------------------------------------------------------
# F. The ceiling, stated in numbers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n, expected",
    [(1, 3), (5, 243), (7, 2187), (10, 59049), (15, 14348907)],
)
def test_grid_rule_count_is_terms_to_the_power_of_features(n: int, expected: int) -> None:
    assert grid_rule_count(n) == expected
    assert grid_rule_count(n) == len(TERMS) ** n


def test_grid_rule_count_accepts_another_partition_size() -> None:
    assert grid_rule_count(5, n_terms=2) == 32
    assert grid_rule_count(3, n_terms=5) == 125


@pytest.mark.parametrize("n", [0, -1, -10])
def test_grid_rule_count_refuses_a_non_positive_feature_count(n: int) -> None:
    with pytest.raises(ValueError, match="n_features must be positive"):
        grid_rule_count(n)


def test_the_hand_written_base_is_far_below_the_full_grid_even_at_five() -> None:
    # 20 rules against 243: the hand-designed arm is already a sparse partition,
    # which is exactly why it cannot simply be scaled up.
    assert len(CENTRAL_RULES) < grid_rule_count(len(FEATURES))
    assert grid_rule_count(15) > 10**7
