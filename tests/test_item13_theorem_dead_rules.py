"""Item 13, T6 / gate 8: the dead-rule set S is a theorem, checked three ways.

(a) S is DERIVED from the rule base and the partition (no engine, no census);
(b) every rule of S has strength exactly 0 on synthetic pools with
    reliability = recency = 0.5 and every other input random, under product AND
    minimum, measured through the production ``CountingEngine``;
(c) S equals the 16 rules measured dead on HotpotQA
    (``artifacts/ablation/rule_activation_census.json``, all four budgets).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from fuzzy_context.analysis import CountingEngine
from fuzzy_context.analysis.theorem_dead_rules import (
    CONSTANT_INPUTS,
    theorem_dead_rules,
    theorem_witnesses,
)
from fuzzy_context.engine.fuzzy_rules import (
    CENTRAL_RULES,
    MEMBERSHIP_FUNCTIONS,
    FuzzyInferenceEngine,
)
from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector

REPOSITORY = Path(__file__).resolve().parents[1]
CENSUS = REPOSITORY / "artifacts" / "ablation" / "rule_activation_census.json"

# Verified by the maestro on 2026-09-23 against the HotpotQA census.
EXPECTED_S = frozenset(
    {
        "R01", "R03", "R04", "R06", "R07", "R09", "R10", "R11",
        "R12", "R13", "R14", "R16", "R17", "R18", "R19", "R20",
    }
)
N_SAMPLES = 200
# Breakpoints of the partition: shoulders and peaks are where an off-by-one in
# a membership function would show up first.
EDGE_VALUES = (0.0, 0.25, 0.45, 0.5, 0.55, 0.75, 1.0)


def test_s_is_the_sixteen_rules_the_maestro_verified() -> None:
    assert theorem_dead_rules() == EXPECTED_S
    assert len(EXPECTED_S) == 16


def test_s_is_derived_from_the_partition_not_copied() -> None:
    """(a) The derivation rests on mu_low(0.5) = mu_high(0.5) = 0 exactly."""
    assert MEMBERSHIP_FUNCTIONS["low"](0.5) == 0.0
    assert MEMBERSHIP_FUNCTIONS["high"](0.5) == 0.0
    assert MEMBERSHIP_FUNCTIONS["medium"](0.5) == 1.0
    by_hand = frozenset(
        rule.rule_id
        for rule in CENTRAL_RULES
        if rule.antecedents.get("reliability") in {"low", "high"}
        or rule.antecedents.get("recency") in {"low", "high"}
    )
    assert theorem_dead_rules() == by_hand
    witnesses = theorem_witnesses()
    assert set(witnesses) == EXPECTED_S
    for rule_id, zeros in witnesses.items():
        for feature, term, value in zeros:
            assert feature in CONSTANT_INPUTS and term in {"low", "high"} and value == 0.5
            assert MEMBERSHIP_FUNCTIONS[term](value) == 0.0, rule_id


def test_the_derivation_follows_the_constant() -> None:
    """Not a hard-coded list: a different constant yields a different S."""
    at_high = theorem_dead_rules(constant_inputs={"reliability": 1.0, "recency": 1.0})
    # mu_high(1) = 1, mu_low(1) = mu_medium(1) = 0: rules asking low/medium die.
    assert "R09" not in at_high and "R10" not in at_high
    assert {"R01", "R02", "R05", "R11"} <= at_high
    assert theorem_dead_rules(constant_inputs={}) == frozenset()
    with pytest.raises(ValueError, match="unknown features"):
        theorem_dead_rules(constant_inputs={"answer": 0.5})


def test_s_matches_the_hotpotqa_census_at_every_budget() -> None:
    """(c) Consistency of the derivation with what was measured."""
    census = json.loads(CENSUS.read_text(encoding="utf-8"))
    assert set(census) == {"256", "512", "1024", "2048"}
    for budget, entry in census.items():
        assert frozenset(entry["rules_that_never_fired"]) == theorem_dead_rules(), budget


def _chunk(rng: random.Random, index: int) -> CandidateChunk:
    relevance = rng.choice(EDGE_VALUES) if index % 5 == 0 else rng.random()
    return CandidateChunk(
        chunk_id=f"synthetic#{index:03d}",
        text=" ".join(f"w{rng.randrange(40)}" for _ in range(rng.randrange(3, 30))),
        token_count=rng.randrange(1, 400),
        features={
            "relevance": relevance,
            "reliability": 0.5,
            "recency": 0.5,
            "redundancy": rng.random(),
            "token_cost": rng.random(),
        },
        question_id="synthetic:q",
        dataset_id="synthetic",
    )


@pytest.mark.parametrize("t_norm", ["product", "minimum"])
def test_every_rule_of_s_has_zero_strength_on_random_pools(t_norm: str) -> None:
    """(b) Through the production engine, under both t-norms, 200 seeded samples."""
    rng = random.Random(f"item13-theorem-{t_norm}")
    chunks = [_chunk(rng, index) for index in range(N_SAMPLES)]

    direct = CountingEngine(base=FuzzyInferenceEngine(t_norm=t_norm))
    for chunk in chunks:
        # Static path, with redundancy and token cost overridden at random too.
        direct.score_chunk(
            chunk,
            redundancy=rng.choice(EDGE_VALUES),
            token_cost=rng.choice(EDGE_VALUES),
        )
        score = direct.score_chunk(chunk)
        assert all(a.rule_id not in EXPECTED_S for a in score.activations)

    dynamic = CountingEngine(base=FuzzyInferenceEngine(t_norm=t_norm))
    selector = AdaptiveFuzzySelector(engine=dynamic)  # type: ignore[arg-type]
    for start in range(0, N_SAMPLES, 10):
        for budget in (256, 2048):
            selector.select(tuple(chunks[start : start + 10]), ContextBudget(max_tokens=budget))

    for engine in (direct, dynamic):
        assert engine.events > 0
        fired = {rule_id for rule_id, count in engine.rule_firings.items() if count > 0}
        assert not fired & EXPECTED_S, sorted(fired & EXPECTED_S)
        # Not vacuous: the rules outside S that ask reliability = medium do fire.
        assert fired, "no rule fired at all - the probe measured nothing"
        assert fired <= {"R02", "R05", "R08", "R15"}
