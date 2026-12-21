"""The ENTRY ORDER of features, which section 6.3 forbids choosing by convenience.

Invariant E. Adding a feature changes two things at once (more information AND
more rules), so the order in which features enter decides what the dimensionality
curve means. Only two orders are admissible: a criterion declared on the TRAINING
split, or seeded randomisation over several orders. The inventory table order
documents; it does not measure.

The ladder tests pin NESTING: the 7-feature rung must start with the 5-feature
rung. Without nesting, going from 5 to 7 swaps the set instead of adding to it,
and the curve stops being interpretable.
"""

from __future__ import annotations

import pytest

from fuzzy_context.features.subsets import (
    CORE5,
    DIMENSION_LADDER,
    FeatureSubset,
    declared_ranking_order,
    inventory_order,
    ladder,
    randomized_orders,
)

# Fifteen declared names, so the full ladder (5, 7, 10, 15) can be exercised
# without inventing registry entries.
FIFTEEN = tuple(f"feature_{i:02d}" for i in range(1, 16))
TRAIN_PROVENANCE = "individual AUC measured on the train split of HotpotQA, 2026-09-19"


def ranking(names=FIFTEEN) -> dict[str, float]:
    """Higher score enters first; strictly decreasing, so the order is unique."""
    return {name: 1.0 - index / 100.0 for index, name in enumerate(names)}


# --------------------------------------------------------------------------
# E. Inventory order is documentation, never the entry order of an experiment
# --------------------------------------------------------------------------


def test_core5_is_documentation_only_and_refuses_to_run_an_experiment() -> None:
    assert CORE5.ordering_criterion == "inventory"
    assert CORE5.admissible_for_experiment is False
    with pytest.raises(ValueError) as excinfo:
        CORE5.require_admissible()
    message = str(excinfo.value)
    assert "documentation only" in message
    assert "6.3" in message
    assert "chosen, not measured" in message


def test_inventory_order_helper_is_equally_inadmissible() -> None:
    subset = inventory_order(FIFTEEN[:5])
    assert subset.admissible_for_experiment is False
    with pytest.raises(ValueError, match="documentation only"):
        subset.require_admissible()
    with pytest.raises(ValueError, match="documentation only"):
        ladder(subset)


def test_core5_still_names_the_five_historical_signals_in_order() -> None:
    assert CORE5.names == ("relevance", "reliability", "recency", "redundancy", "token_cost")
    assert len(CORE5) == 5


# --------------------------------------------------------------------------
# E. The two admissible orders
# --------------------------------------------------------------------------


def test_declared_ranking_order_is_admissible_and_sorted_by_score() -> None:
    subset = declared_ranking_order(
        FIFTEEN[:5], ranking(FIFTEEN[:5]), provenance=TRAIN_PROVENANCE
    )
    assert subset.ordering_criterion == "declared_ranking"
    assert subset.admissible_for_experiment is True
    subset.require_admissible()  # must not raise
    assert subset.names == FIFTEEN[:5]


def test_declared_ranking_breaks_ties_by_name_so_the_order_is_deterministic() -> None:
    flat = {name: 0.5 for name in ("delta", "alpha", "charlie", "bravo")}
    first = declared_ranking_order(list(flat), flat, provenance=TRAIN_PROVENANCE)
    second = declared_ranking_order(
        list(reversed(list(flat))), flat, provenance=TRAIN_PROVENANCE
    )
    assert first.names == ("alpha", "bravo", "charlie", "delta")
    assert first.names == second.names


@pytest.mark.parametrize(
    "provenance",
    [
        "ranked by discriminative power on the dev split",
        "ranked on the test split of HotpotQA",
        "computed by the first author on 2026-09-19",
        "",
    ],
    ids=["dev", "test", "no-split", "empty"],
)
def test_ranking_provenance_that_does_not_name_the_training_split_is_refused(
    provenance: str,
) -> None:
    with pytest.raises(ValueError, match="training split|WHERE its order came from"):
        declared_ranking_order(FIFTEEN[:5], ranking(FIFTEEN[:5]), provenance=provenance)


def test_ranking_must_score_every_feature_it_orders() -> None:
    partial = ranking(FIFTEEN[:4])
    with pytest.raises(ValueError, match="no ranking score for"):
        declared_ranking_order(FIFTEEN[:5], partial, provenance=TRAIN_PROVENANCE)


def test_train_guard_is_not_fooled_by_a_word_that_merely_contains_train() -> None:
    with pytest.raises(ValueError, match="training split"):
        declared_ranking_order(
            FIFTEEN[:5],
            ranking(FIFTEEN[:5]),
            provenance="ranked on the constrained TEST split of HotpotQA",
        )


def test_randomized_orders_are_deterministic_for_the_same_seed() -> None:
    first = randomized_orders(FIFTEEN, n_orders=6, seed=20260919)
    second = randomized_orders(FIFTEEN, n_orders=6, seed=20260919)
    assert [s.names for s in first] == [s.names for s in second]
    assert [s.name for s in first] == [f"randomized_{i:02d}" for i in range(6)]


def test_randomized_orders_differ_between_indices_and_between_seeds() -> None:
    same_seed = randomized_orders(FIFTEEN, n_orders=6, seed=20260919)
    distinct = {s.names for s in same_seed}
    # Six draws from 15! permutations: distinct, and seeded, so never flaky.
    assert len(distinct) == 6
    other_seed = randomized_orders(FIFTEEN, n_orders=6, seed=7)
    assert [s.names for s in other_seed] != [s.names for s in same_seed]


def test_every_randomized_order_is_a_permutation_that_records_its_seed() -> None:
    for subset in randomized_orders(FIFTEEN, n_orders=4, seed=20260919):
        assert set(subset.names) == set(FIFTEEN)
        assert len(subset.names) == len(FIFTEEN)
        assert subset.seed == 20260919
        assert subset.admissible_for_experiment is True
        subset.require_admissible()


def test_randomized_order_without_a_seed_cannot_be_built() -> None:
    with pytest.raises(ValueError, match="record its seed"):
        FeatureSubset(
            name="unseeded",
            names=FIFTEEN[:5],
            ordering_criterion="randomized",
            provenance="a shuffle nobody can reproduce",
        )


def test_randomized_orders_needs_at_least_one_order() -> None:
    for bad in (0, -1):
        with pytest.raises(ValueError, match="n_orders must be positive"):
            randomized_orders(FIFTEEN, n_orders=bad, seed=1)


# --------------------------------------------------------------------------
# E. The ladder: nested prefixes
# --------------------------------------------------------------------------


def test_ladder_rungs_are_nested_prefixes_of_one_another() -> None:
    base = declared_ranking_order(FIFTEEN, ranking(), provenance=TRAIN_PROVENANCE)
    rungs = ladder(base)
    assert [len(rung) for rung in rungs] == list(DIMENSION_LADDER) == [5, 7, 10, 15]
    for smaller, larger in zip(rungs, rungs[1:]):
        # Going from 5 to 7 ADDS two features; it does not swap the set.
        assert larger.names[: len(smaller)] == smaller.names
        assert set(smaller.names) < set(larger.names)
    assert rungs[-1].names == base.names


def test_every_ladder_rung_keeps_the_provenance_of_its_order() -> None:
    base = randomized_orders(FIFTEEN, n_orders=1, seed=3)[0]
    for rung in ladder(base):
        assert rung.ordering_criterion == "randomized"
        assert rung.seed == 3
        assert rung.provenance == base.provenance
        rung.require_admissible()
        assert rung.name.startswith("randomized_00[:")


def test_ladder_skips_rungs_the_order_cannot_reach() -> None:
    base = declared_ranking_order(
        FIFTEEN[:7], ranking(FIFTEEN[:7]), provenance=TRAIN_PROVENANCE
    )
    assert [len(rung) for rung in ladder(base)] == [5, 7]
    assert [len(rung) for rung in ladder(base, sizes=(1, 3))] == [1, 3]


@pytest.mark.parametrize("size", [0, -1, 6])
def test_prefix_outside_the_available_range_is_refused(size: int) -> None:
    base = declared_ranking_order(
        FIFTEEN[:5], ranking(FIFTEEN[:5]), provenance=TRAIN_PROVENANCE
    )
    with pytest.raises(ValueError, match="outside 1..5"):
        base.prefix(size)


def test_dimension_ladder_is_the_declared_one() -> None:
    assert DIMENSION_LADDER == (5, 7, 10, 15)


# --------------------------------------------------------------------------
# E. A subset that cannot be trusted is not built at all
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"names": ()}, "must not be empty"),
        ({"names": ("a", "b", "a")}, "duplicate features"),
        ({"ordering_criterion": "whatever"}, "ordering_criterion must be one of"),
        ({"ordering_criterion": "by_hand"}, "ordering_criterion must be one of"),
        ({"provenance": ""}, "WHERE its order came from"),
        ({"provenance": "because"}, "WHERE its order came from"),
    ],
    ids=["empty", "duplicate", "unknown-criterion", "handmade", "no-provenance", "short"],
)
def test_untrustworthy_subsets_are_refused(kwargs: dict, match: str) -> None:
    fields = {
        "name": "probe",
        "names": ("a", "b", "c"),
        "ordering_criterion": "declared_ranking",
        "provenance": TRAIN_PROVENANCE,
    }
    fields.update(kwargs)
    with pytest.raises(ValueError, match=match):
        FeatureSubset(**fields)  # type: ignore[arg-type]


def test_describe_exposes_the_order_and_its_admissibility() -> None:
    subset = randomized_orders(FIFTEEN[:5], n_orders=1, seed=11)[0]
    described = subset.describe()
    assert described["size"] == 5
    assert described["features"] == list(subset.names)
    assert described["ordering_criterion"] == "randomized"
    assert described["seed"] == 11
    assert described["admissible_for_experiment"] is True
    assert CORE5.describe()["admissible_for_experiment"] is False
