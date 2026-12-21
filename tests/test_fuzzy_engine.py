from __future__ import annotations

from itertools import product
from random import Random

import pytest

from fuzzy_context.engine.fuzzy_rules import (
    CENTRAL_RULES,
    FuzzyInferenceEngine,
    trapezoidal_membership,
    triangular_membership,
)
from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector, lexical_redundancy
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector


def chunk(
    chunk_id: str,
    *,
    text: str | None = None,
    tokens: int = 10,
    relevance: float = .5,
    reliability: float = .5,
    recency: float = .5,
    redundancy: float = .5,
    token_cost: float = .2,
    question_id: str = "q1",
    dataset_id: str = "fixture",
) -> CandidateChunk:
    return CandidateChunk(
        chunk_id=chunk_id,
        text=text or f"text for {chunk_id}",
        token_count=tokens,
        features={
            "relevance": relevance,
            "reliability": reliability,
            "recency": recency,
            "redundancy": redundancy,
            "token_cost": token_cost,
        },
        question_id=question_id,
        dataset_id=dataset_id,
    )


def features(**overrides: float) -> dict[str, float]:
    values = dict(relevance=.5, reliability=.5, recency=.5, redundancy=.5, token_cost=.5)
    values.update(overrides)
    return values


def test_rule_base_has_exactly_twenty_traceable_rules() -> None:
    assert len(CENTRAL_RULES) == 20
    assert [rule.rule_id for rule in CENTRAL_RULES] == [f"R{i:02d}" for i in range(1, 21)]
    assert all(rule.description and "relevance" in rule.antecedents for rule in CENTRAL_RULES)


@pytest.mark.parametrize("t_norm", ["product", "minimum"])
def test_scoring_is_strictly_deterministic_and_traceable(t_norm: str) -> None:
    engine = FuzzyInferenceEngine(t_norm=t_norm)
    vector = features(relevance=.83, reliability=.79, recency=.31, redundancy=.64, token_cost=.27)
    results = [engine.score(vector) for _ in range(20)]
    assert all(result == results[0] for result in results)
    assert 0.0 <= results[0].score <= 1.0
    assert results[0].activations
    assert all(activation.strength > 0.0 for activation in results[0].activations)


def test_complete_adaptive_selection_trace_is_deterministic() -> None:
    candidates = [
        chunk("a", text="alpha beta", tokens=13, relevance=.87, reliability=.92),
        chunk("b", text="alpha gamma", tokens=7, relevance=.81, reliability=.74),
        chunk("c", text="delta epsilon", tokens=11, relevance=.69, reliability=.88),
    ]
    selector = AdaptiveFuzzySelector()
    expected = selector.select(candidates, ContextBudget(24))
    assert all(selector.select(candidates, ContextBudget(24)) == expected for _ in range(20))


@pytest.mark.parametrize("t_norm", ["product", "minimum"])
def test_high_relevance_and_reliability_strictly_dominate_low_relevance_extremes(t_norm: str) -> None:
    """Exhaust adversarial auxiliary-feature corners for the promised domains."""

    engine = FuzzyInferenceEngine(t_norm=t_norm)
    corners = tuple(product((0.0, 1.0), repeat=3))
    high_scores = [
        engine.score(features(relevance=relevance, reliability=reliability, recency=r, redundancy=d, token_cost=c)).score
        for relevance, reliability in product((.75, 1.0), repeat=2)
        for r, d, c in corners
    ]
    low_scores = [
        engine.score(features(relevance=relevance, reliability=reliability, recency=r, redundancy=d, token_cost=c)).score
        for relevance in (0.0, .25)
        for reliability in (0.0, .25, .5, .75, 1.0)
        for r, d, c in corners
    ]
    assert min(high_scores) >= .74
    assert max(low_scores) <= .30
    assert min(high_scores) > max(low_scores)


@pytest.mark.parametrize("t_norm", ["product", "minimum"])
def test_counterfactual_high_relevance_low_reliability_is_demoted(t_norm: str) -> None:
    engine = FuzzyInferenceEngine(t_norm=t_norm)
    common = dict(relevance=.95, recency=.8, redundancy=.9, token_cost=.8)
    trustworthy = engine.score(features(**common, reliability=.95))
    counterfactual = engine.score(features(**common, reliability=.05))
    assert trustworthy.score > counterfactual.score
    assert counterfactual.score <= .30
    assert {a.rule_id for a in counterfactual.activations} >= {"R07", "R16", "R17"}


def test_membership_functions_and_score_are_continuous_at_breakpoints() -> None:
    assert triangular_membership(.5, .25, .5, .75) == 1.0
    assert trapezoidal_membership(0, 0, 0, .25, .45) == 1.0
    engine = FuzzyInferenceEngine()
    epsilon = 1e-9
    for field in ("relevance", "reliability", "recency", "redundancy", "token_cost"):
        for boundary in (.25, .45, .5, .55, .75):
            below = engine.score(features(**{field: boundary - epsilon})).score
            above = engine.score(features(**{field: boundary + epsilon})).score
            assert abs(above - below) < 1e-6


@pytest.mark.parametrize("bad", [-.01, 1.01, float("nan"), float("inf")])
def test_invalid_normalized_features_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        FuzzyInferenceEngine().score(features(relevance=bad))
    with pytest.raises(ValueError):
        chunk("bad", reliability=bad)


def test_missing_and_extra_features_are_rejected() -> None:
    engine = FuzzyInferenceEngine()
    incomplete = features()
    incomplete.pop("recency")
    with pytest.raises(ValueError):
        engine.score(incomplete)
    with pytest.raises(ValueError):
        engine.score({**features(), "gold_label": 1.0})


@pytest.mark.parametrize("selector", [BaselineTopKSelector(), AdaptiveFuzzySelector()])
def test_hard_token_budget_is_never_exceeded_and_smaller_chunks_can_fill(selector: object) -> None:
    candidates = [
        chunk("oversized", tokens=101, relevance=1, reliability=1),
        chunk("a", tokens=40, relevance=.9, reliability=.9),
        chunk("b", tokens=60, relevance=.8, reliability=.8),
        chunk("c", tokens=1, relevance=.7, reliability=.7),
    ]
    trace = selector.select(candidates, ContextBudget(100))  # type: ignore[attr-defined]
    assert trace.total_tokens == 100
    assert trace.total_tokens <= trace.budget.max_tokens
    assert trace.selected_chunk_ids == ("a", "b")
    assert tuple(scored.candidate.chunk_id for scored in trace.scored_chunks) == tuple(c.chunk_id for c in candidates)


def test_ties_are_stable_and_output_returns_to_canonical_pool_order() -> None:
    candidates = [
        chunk("first", relevance=.8, reliability=.8, recency=.1),
        chunk("second", relevance=.8, reliability=.8, recency=.1),
        chunk("third", relevance=.9, reliability=.9, recency=.9),
    ]
    baseline = BaselineTopKSelector(k=2).select(candidates, ContextBudget(20))
    adaptive = AdaptiveFuzzySelector(redundancy_callback=lambda _candidate, _selected: 0.0).select(
        candidates, ContextBudget(20)
    )
    assert baseline.selected_chunk_ids == ("first", "third")
    assert [item.admission_rank for item in baseline.selected_chunks] == [2, 1]
    assert adaptive.selected_chunk_ids == ("first", "third")
    assert [item.admission_rank for item in adaptive.selected_chunks] == [2, 1]


def test_selection_time_token_cost_is_derived_from_original_hard_budget() -> None:
    candidates = [
        chunk("half", tokens=50, token_cost=0.0),
        chunk("oversized", tokens=150, token_cost=0.0),
    ]
    for selector in (BaselineTopKSelector(), AdaptiveFuzzySelector()):
        trace = selector.select(candidates, ContextBudget(100))
        by_id = {item.candidate.chunk_id: item for item in trace.scored_chunks}
        assert by_id["half"].effective_token_cost == .5
        assert by_id["oversized"].effective_token_cost == 1.0
        assert "oversized" not in trace.selected_chunk_ids

    zero = AdaptiveFuzzySelector().select([chunk("zero", tokens=0, token_cost=1.0)], ContextBudget(0))
    assert zero.scored_chunks[0].effective_token_cost == 0.0


def test_adaptive_redundancy_is_recomputed_after_every_admission() -> None:
    calls: list[tuple[str, tuple[str, ...]]] = []

    def callback(candidate: CandidateChunk, selected: tuple[CandidateChunk, ...]) -> float:
        calls.append((candidate.chunk_id, tuple(item.chunk_id for item in selected)))
        return 1.0 if selected and candidate.chunk_id == "duplicate" else 0.0

    candidates = [
        chunk("primary", relevance=.95, reliability=.95),
        chunk("duplicate", relevance=.9, reliability=.95),
        chunk("novel", relevance=.85, reliability=.95),
    ]
    trace = AdaptiveFuzzySelector(redundancy_callback=callback).select(candidates, ContextBudget(20))
    assert any(name == "duplicate" and selected == ("primary",) for name, selected in calls)
    assert trace.selected_chunk_ids == ("primary", "novel")
    assert next(item for item in trace.scored_chunks if item.candidate.chunk_id == "duplicate").effective_redundancy == 1.0


def test_default_lexical_redundancy_is_dynamic_and_deterministic() -> None:
    candidate = chunk("candidate", text="Alpha beta beta")
    selected = (chunk("selected", text="alpha gamma"),)
    assert lexical_redundancy(candidate, selected) == pytest.approx(1 / 3)
    assert lexical_redundancy(candidate, ()) == 0.0


@pytest.mark.parametrize("value, exception", [(-.1, ValueError), (1.1, ValueError), ("bad", TypeError)])
def test_invalid_dynamic_redundancy_is_rejected(value: object, exception: type[Exception]) -> None:
    selector = AdaptiveFuzzySelector(redundancy_callback=lambda _candidate, _selected: value)  # type: ignore[return-value]
    with pytest.raises(exception):
        selector.select([chunk("a")], ContextBudget(10))


@pytest.mark.parametrize("selector", [BaselineTopKSelector(), AdaptiveFuzzySelector()])
def test_mixed_question_or_dataset_pool_is_rejected(selector: object) -> None:
    with pytest.raises(ValueError, match="one dataset_id and one question_id"):
        selector.select([chunk("a"), chunk("b", question_id="q2")], ContextBudget(100))  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="one dataset_id and one question_id"):
        selector.select([chunk("a"), chunk("b", dataset_id="other")], ContextBudget(100))  # type: ignore[attr-defined]


def test_empty_pool_and_zero_budget_are_valid() -> None:
    for selector in (BaselineTopKSelector(), AdaptiveFuzzySelector()):
        empty = selector.select([], ContextBudget(0))
        assert empty.scored_chunks == ()
        assert empty.selected_chunk_ids == ()
        trace = selector.select([chunk("zero", tokens=0)], ContextBudget(0))
        assert trace.selected_chunk_ids == ("zero",)


def test_schema_rejects_invalid_token_counts_and_budget() -> None:
    with pytest.raises(ValueError):
        chunk("negative", tokens=-1)
    with pytest.raises(TypeError):
        chunk("boolean", tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ContextBudget(-1)


def test_seeded_budget_sweep_never_overflows() -> None:
    random = Random(20260903)
    selectors = (BaselineTopKSelector(), AdaptiveFuzzySelector())
    for case in range(50):
        budget = ContextBudget(random.randrange(0, 150))
        candidates = [
            chunk(
                f"case-{case}-chunk-{index}",
                tokens=random.randrange(0, 201),
                relevance=random.random(),
                reliability=random.random(),
                recency=random.random(),
                redundancy=random.random(),
                token_cost=random.random(),
            )
            for index in range(random.randrange(0, 15))
        ]
        for selector in selectors:
            trace = selector.select(candidates, budget)
            assert trace.total_tokens <= budget.max_tokens
            assert trace.total_tokens == sum(item.candidate.token_count for item in trace.selected_chunks)
