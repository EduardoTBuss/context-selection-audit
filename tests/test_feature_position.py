"""Feature 6 (``position``) measures, it does not interpret.

Invariant covered: inventory entry 6 is the RAW normalised pool index, and the
analysis helper that reports its declared risk lives OUTSIDE the extraction
path.

Two things are pinned here and both are design decisions, not implementation
details:

1. ``pool_position`` is a pure function of the pool SIZE. Its signature cannot
   see the texts, the question or anything else, which is why the feature can
   never become "position of the gold paragraph".
2. The value is linear in the index, not U-shaped. Encoding the
   Lost-in-the-Middle finding inside the feature would leave the rule base
   nothing to discover; a test that accepted a U shape would let that
   regression in silently.

``position_gold_correlation`` is EVALUATION-ONLY: it reads gold flags, so the
tests below also pin that it is not reachable from ``PoolContext``.
"""

from __future__ import annotations

import inspect
import math

import pytest

from conftest import make_record
from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.features.positional import pool_position, position_gold_correlation


def pool_context(size: int) -> PoolContext:
    """A real ``PoolContext``; the registry path is what production runs."""
    return PoolContext(
        question="who named the alpha particle",
        texts=tuple(f"paragraph {index} about particles" for index in range(size)),
        token_counts=tuple(4 + index for index in range(size)),
        budget_tokens=256,
        dataset_id="hotpotqa",
    )


# --------------------------------------------------------------------------
# The raw shape
# --------------------------------------------------------------------------


def test_a_pool_of_one_has_no_relative_position_and_reports_the_head() -> None:
    # Declared convention: the single candidate IS the head of the pool, so 0.0.
    # Returning 0.5 ("neutral") would claim a middle position that does not exist.
    assert pool_position(1) == [0.0]


def test_the_two_ends_of_any_pool_are_exactly_zero_and_one() -> None:
    for size in (2, 3, 10, 101):
        values = pool_position(size)
        assert values[0] == 0.0
        assert values[-1] == 1.0
        assert len(values) == size


def test_position_is_linear_in_the_index_and_not_a_u_shape() -> None:
    """The feature measures; the rule base interprets the Lost-in-the-Middle U.

    A U-shaped "positional prominence" would make the first differences change
    sign. Pinning constant first differences is what stops that from being
    slipped into the feature.
    """
    values = pool_position(9)
    steps = [b - a for a, b in zip(values, values[1:])]
    assert all(math.isclose(step, steps[0], rel_tol=1e-12) for step in steps)
    assert math.isclose(steps[0], 1 / 8, rel_tol=1e-12)
    # A U shape would put the middle candidate near an extreme; raw position
    # puts it at the middle.
    assert math.isclose(values[4], 0.5, rel_tol=1e-12)


def test_position_is_monotonically_increasing_with_pool_order() -> None:
    values = pool_position(7)
    assert values == sorted(values)
    assert len(set(values)) == 7  # no two candidates share a position


def test_an_empty_pool_is_refused_rather_than_returning_an_empty_vector() -> None:
    with pytest.raises(ValueError, match="at least one candidate"):
        pool_position(0)
    with pytest.raises(ValueError, match="at least one candidate"):
        pool_position(-3)


def test_pool_position_can_only_see_the_size_so_it_cannot_read_anything_else() -> None:
    """Structural, not a promise: there is no text argument to leak through."""
    parameters = list(inspect.signature(pool_position).parameters)
    assert parameters == ["size"]


# --------------------------------------------------------------------------
# Through the registry, which is the path production uses
# --------------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 3, 12])
def test_the_registered_extractor_returns_one_value_per_candidate_in_pool_order(size: int) -> None:
    values = REGISTRY.get("position").extract(pool_context(size))
    assert len(values) == size
    assert all(0.0 <= value <= 1.0 for value in values)
    assert list(values) == pool_position(size)


def test_position_ignores_the_content_of_the_candidates_entirely() -> None:
    """Same size, wildly different texts and question: identical vector.

    This is what makes ``position`` a control axis rather than a second
    relevance signal.
    """
    spec = REGISTRY.get("position")
    other = PoolContext(
        question="where is the marble lion of Chaeronea",
        texts=("zzz", "a much longer paragraph with many words in it", "!!"),
        token_counts=(1, 9, 1),
        budget_tokens=999,
        dataset_id="musique",
    )
    assert spec.extract(pool_context(3)) == spec.extract(other)


# --------------------------------------------------------------------------
# position_gold_correlation: evaluation-only, and it reports the declared risk
# --------------------------------------------------------------------------


def test_gold_bunched_at_the_head_of_the_pool_reports_a_negative_correlation() -> None:
    positions = pool_position(5)  # [0, .25, .5, .75, 1]
    # gold mean = 0.125, non-gold mean = 0.75 -> -0.625, computed by hand.
    value = position_gold_correlation(positions, [True, True, False, False, False])
    assert math.isclose(value, -0.625, rel_tol=1e-12)
    assert value < 0


def test_gold_bunched_at_the_tail_of_the_pool_reports_a_positive_correlation() -> None:
    positions = pool_position(5)
    value = position_gold_correlation(positions, [False, False, False, True, True])
    assert math.isclose(value, 0.625, rel_tol=1e-12)
    assert value > 0


def test_gold_spread_evenly_reports_no_correlation_at_all() -> None:
    positions = pool_position(5)
    # gold at 0, .5, 1 -> mean .5; non-gold at .25, .75 -> mean .5.
    value = position_gold_correlation(positions, [True, False, True, False, True])
    assert math.isclose(value, 0.0, abs_tol=1e-12)


def test_the_correlation_is_antisymmetric_when_the_gold_flags_are_inverted() -> None:
    """An invariant the arithmetic must satisfy, checked instead of assumed."""
    positions = pool_position(6)
    flags = [True, False, False, True, False, True]
    direct = position_gold_correlation(positions, flags)
    inverted = position_gold_correlation(positions, [not flag for flag in flags])
    assert math.isclose(direct, -inverted, rel_tol=1e-12)


def test_a_pool_with_no_non_gold_candidate_is_refused_not_reported_as_zero() -> None:
    # Reporting 0.0 here would be a fabricated "no correlation": with nothing to
    # contrast against, the quantity is undefined, and item 6 has to see that.
    with pytest.raises(ValueError, match="at least one gold and one non-gold"):
        position_gold_correlation([0.0, 0.5, 1.0], [True, True, True])


def test_a_pool_with_no_gold_candidate_is_refused_too() -> None:
    with pytest.raises(ValueError, match="at least one gold and one non-gold"):
        position_gold_correlation([0.0, 0.5, 1.0], [False, False, False])


def test_mismatched_lengths_are_refused_instead_of_silently_zipping_short() -> None:
    """``zip`` truncates; that would compute a correlation over half a pool."""
    with pytest.raises(ValueError, match="same length"):
        position_gold_correlation([0.0, 0.5, 1.0], [True, False])


def test_the_correlation_runs_on_a_real_record_built_by_the_real_adapter() -> None:
    """The declared risk of feature 6, measured on the synthetic fixture.

    Gold sits at indices 0 and 2 of the five-paragraph fixture, so pool order
    and goldness ARE correlated there. That is exactly the artefact the helper
    exists to report, and having it visible in the suite keeps the fixture
    honest about it.
    """
    record = make_record(gold_titles=("Alpha Particle", "Ernest Rutherford"))
    positions = pool_position(len(record.pool))
    flags = [record.is_gold(chunk.chunk_id) for chunk in record.pool]
    assert flags == [True, False, True, False, False]
    value = position_gold_correlation(positions, flags)
    # gold mean = (0 + .5)/2 = .25 ; rest mean = (.25 + .75 + 1)/3 = 2/3
    assert math.isclose(value, 0.25 - 2 / 3, rel_tol=1e-12)


def test_the_analysis_helper_is_not_reachable_from_an_extractor() -> None:
    """It needs gold flags as an argument, and a PoolContext has none to give."""
    parameters = list(inspect.signature(position_gold_correlation).parameters)
    assert parameters == ["positions", "is_gold"]
    context = pool_context(3)
    assert not hasattr(context, "is_gold")
    assert "is_gold" not in dict(context.extras)
