"""End to end: the feature set is DATA now, and the ladder walks it.

This is the point of commit 269d467 - one adapter, one export path and one
schema serving the 5-, 7-, 10- and 15-feature runs - so the pieces are tested
together and not only one by one. It also pins where the chain STOPS: a feature
set with no approved rule base escalates instead of being scored.

Only the five registered features exist today, so the ladder can physically
reach one rung. That limit is asserted rather than worked around: when features
6..15 are implemented, these tests say exactly what must follow.
"""

from __future__ import annotations

import pytest

from conftest import make_record
from fuzzy_context.data.tabular import to_rows
from fuzzy_context.engine.fuzzy_rules import FuzzyInferenceEngine, rule_base_for
from fuzzy_context.features import (
    CORE5,
    CROSS_ENCODER_SCORE_EXTRA,
    DENSE_SCORE_EXTRA,
    DIMENSION_LADDER,
    REGISTRY,
    randomized_orders,
)
from fuzzy_context.features.subsets import ladder
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector
from fuzzy_context.schemas import ContextBudget

SUBSETS = [
    ("relevance",),
    ("relevance", "token_cost"),
    ("relevance", "redundancy", "token_cost"),
    ("relevance", "reliability", "recency", "redundancy", "token_cost"),
]


@pytest.mark.parametrize("subset", SUBSETS)
def test_the_adapter_carries_exactly_the_declared_subset(subset: tuple[str, ...]) -> None:
    record = make_record(feature_names=subset)
    for chunk in record.pool:
        assert set(chunk.features) == set(subset)
    assert record.n_gold == 2


def test_a_narrow_subset_leaves_the_historical_properties_failing_loudly() -> None:
    record = make_record(feature_names=("relevance", "token_cost"))
    chunk = record.pool[0]
    assert chunk.relevance >= 0.0
    for missing in ("reliability", "recency", "redundancy"):
        with pytest.raises(KeyError, match=f"carries no feature '{missing}'"):
            getattr(chunk, missing)


def test_an_unregistered_feature_never_produces_a_record() -> None:
    with pytest.raises(KeyError, match="unknown feature 'not_registered'"):
        make_record(feature_names=("relevance", "not_registered"))


def test_the_default_subset_is_still_the_five_historical_signals() -> None:
    record = make_record()
    assert set(record.pool[0].features) == set(CORE5.names)
    rows = list(to_rows([record], budgets=(256,)))
    assert all(set(CORE5.names) <= set(row) for row in rows)


def test_the_construction_budget_reaches_the_features() -> None:
    tight = make_record(budget_tokens=16)
    loose = make_record(budget_tokens=4096)
    tight_costs = [chunk.token_cost for chunk in tight.pool]
    loose_costs = [chunk.token_cost for chunk in loose.pool]
    assert tight_costs != loose_costs
    assert all(t >= l for t, l in zip(tight_costs, loose_costs))
    # Everything else is budget-independent and must not have moved.
    for a, b in zip(tight.pool, loose.pool):
        for name in ("relevance", "redundancy", "reliability", "recency"):
            assert a.feature(name) == b.feature(name)


# --------------------------------------------------------------------------
# The ladder, against what the registry can actually deliver today
# --------------------------------------------------------------------------


def test_the_registry_reaches_the_first_three_rungs_and_not_the_fourth() -> None:
    # Item 12 registers entry 11, but the next declared rung remains 15.
    assert len(REGISTRY) == 11
    assert DIMENSION_LADDER == (5, 7, 10, 15)
    order = randomized_orders(REGISTRY.names(), n_orders=1, seed=20260919)[0]
    rungs = ladder(order)
    assert [len(rung) for rung in rungs] == [5, 7, 10]


def test_each_rung_either_scores_or_escalates_but_never_invents_rules() -> None:
    order = randomized_orders(REGISTRY.names(), n_orders=3, seed=20260919)
    engine = FuzzyInferenceEngine()
    for subset in order:
        for size in (1, 2, 3, 4, 5):
            rung = subset.prefix(size)
            record = make_record(
                feature_names=rung.names,
                extras={
                    CROSS_ENCODER_SCORE_EXTRA: [0.5] * 5,
                    DENSE_SCORE_EXTRA: [0.5] * 5,
                },
            )
            values = dict(record.pool[0].features)
            if set(rung.names) == set(CORE5.names):
                assert len(rule_base_for(rung.names)) == 20
                assert 0.0 <= engine.score(values).score <= 1.0
            else:
                with pytest.raises(NotImplementedError, match="STOP AND REPORT"):
                    rule_base_for(rung.names)
                with pytest.raises(ValueError, match="features must be exactly"):
                    engine.score(values)


def test_the_export_path_follows_the_same_subset_as_the_adapter() -> None:
    subset = ("relevance", "token_cost")
    record = make_record(feature_names=subset)
    rows = list(to_rows([record], feature_names=subset, budgets=(256, 512)))
    assert len(rows) == len(record.pool) * 2
    assert all(set(row) == {"dataset_id", "split", "question_id", "chunk_id",
                            "budget_tokens", "relevance", "token_cost",
                            "token_count", "is_gold"} for row in rows)


def test_exporting_a_feature_the_record_does_not_carry_fails_loudly() -> None:
    record = make_record(feature_names=("relevance", "token_cost"))
    with pytest.raises(KeyError, match="carries no feature 'redundancy'"):
        list(to_rows([record], feature_names=("relevance", "redundancy"), budgets=(256,)))


def test_the_baseline_still_works_on_the_full_five_feature_pool() -> None:
    record = make_record()
    trace = BaselineTopKSelector().select(record.pool, ContextBudget(40))
    assert trace.total_tokens <= 40
    assert set(trace.selected_chunk_ids) | set(trace.skipped_chunk_ids) == {
        chunk.chunk_id for chunk in record.pool
    }


def test_a_lexical_baseline_runs_on_a_relevance_only_pool() -> None:
    record = make_record(feature_names=("relevance", "token_cost"))
    trace = BaselineTopKSelector().select(record.pool, ContextBudget(40))
    assert trace.total_tokens <= 40
