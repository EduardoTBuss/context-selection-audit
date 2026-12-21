"""Golden regression: the refactor did not touch inference.

Invariant H. The registry, the subsets and the per-budget export all moved; the
20-rule Sugeno engine did not, and the numbers published before the refactor
must stay valid. So this file hard-codes scores instead of re-deriving them:

  * an explicit table of feature vectors -> score, both t-norms;
  * a SHA-256 over a 500-vector seeded sweep, which catches a change no hand
    written table would (the digest is the cheap fuzz oracle of
    craft/numerical-validation.md section 2);
  * the exact monotonicity counterexample verified independently in
    docs/reviews/mathematical_review.md: relevance .9, redundancy .35,
    reliability .45 -> .50 LOWERS the minimum-t-norm score, and leaves the
    product score unchanged;
  * a digest of the rule base itself, because the 20 rules are an
    implementation proposal never approved by the coauthor and must not drift.

If a number here changes, the engine changed. That is a decision for a human,
not a test to be updated.
"""

from __future__ import annotations

import hashlib
import json
import random

import pytest

from fuzzy_context.engine.fuzzy_rules import (
    CENTRAL_RULES,
    FEATURES,
    FuzzyInferenceEngine,
)
from fuzzy_context.schemas import CandidateChunk

T_NORMS = ("product", "minimum")

# (relevance, reliability, recency, redundancy, token_cost) -> (product, minimum, n_fired)
GOLDEN: dict[tuple[float, ...], tuple[float, float, int]] = {
    (0.9, 0.9, 0.5, 0.5, 0.5): (0.92, 0.92, 1),
    (0.1, 0.1, 0.1, 0.9, 0.9): (0.045, 0.045, 2),
    (0.95, 0.9, 0.85, 0.05, 0.05): (0.9633333333333333, 0.9633333333333333, 3),
    (0.83, 0.79, 0.31, 0.64, 0.27): (0.8432558139534883, 0.8432558139534883, 3),
    (0.5, 0.5, 0.5, 0.5, 0.5): (0.5, 0.5, 1),
    (0.0, 0.0, 0.0, 0.0, 0.0): (0.06, 0.06, 1),
    (1.0, 1.0, 1.0, 1.0, 1.0): (0.8499999999999999, 0.8499999999999999, 4),
    (0.9, 0.45, 0.5, 0.35, 0.5): (0.7066666666666667, 0.7076923076923075, 2),
    (0.9, 0.5, 0.5, 0.35, 0.5): (0.7066666666666667, 0.7066666666666667, 2),
    (0.6, 0.2, 0.4, 0.8, 0.7): (0.2557281553398058, 0.25407407407407406, 4),
    (0.45, 0.55, 0.25, 0.75, 0.35): (0.5, 0.5, 1),
}

SWEEP_DIGEST = {
    "product": "5732f376f8a79afaffe16bc8523f7858d3649cc242330b990fa45c279ea4b2d8",
    "minimum": "96af30c9d0b136b247d1d903fabfac52f16c7dbffb0dc32cb993fff20563c126",
}

RULE_BASE_DIGEST = "a9f3e0ae9091becd6618cbd296a12a38fcaf3ef72e0cc5a62900a772739754af"


def vector(values: tuple[float, ...]) -> dict[str, float]:
    return dict(zip(FEATURES, values))


# --------------------------------------------------------------------------
# H. Fixed vectors, fixed scores
# --------------------------------------------------------------------------


@pytest.mark.parametrize("values", sorted(GOLDEN))
@pytest.mark.parametrize("t_norm", T_NORMS)
def test_golden_scores_are_unchanged(values: tuple[float, ...], t_norm: str) -> None:
    expected_product, expected_minimum, fired = GOLDEN[values]
    expected = expected_product if t_norm == "product" else expected_minimum
    result = FuzzyInferenceEngine(t_norm=t_norm).score(vector(values))
    assert result.score == pytest.approx(expected, rel=0.0, abs=1e-15)
    assert len(result.activations) == fired
    assert all(activation.strength > 0.0 for activation in result.activations)


@pytest.mark.parametrize("t_norm", T_NORMS)
def test_seeded_sweep_digest_is_unchanged(t_norm: str) -> None:
    engine = FuzzyInferenceEngine(t_norm=t_norm)
    rng = random.Random(20260919)
    digest = hashlib.sha256()
    for _ in range(500):
        values = {name: round(rng.random(), 6) for name in FEATURES}
        digest.update(f"{engine.score(values).score:.17g}|".encode())
    assert digest.hexdigest() == SWEEP_DIGEST[t_norm]


def test_the_twenty_rules_themselves_have_not_drifted() -> None:
    payload = json.dumps(
        [
            {
                "id": rule.rule_id,
                "antecedents": dict(sorted(rule.antecedents.items())),
                "consequent": rule.consequent,
            }
            for rule in CENTRAL_RULES
        ],
        sort_keys=True,
    )
    assert hashlib.sha256(payload.encode()).hexdigest() == RULE_BASE_DIGEST


# --------------------------------------------------------------------------
# H. The independently verified counterexample
# --------------------------------------------------------------------------


def test_minimum_t_norm_reproduces_the_documented_non_monotonicity() -> None:
    low = vector((0.9, 0.45, 0.5, 0.35, 0.5))
    high = vector((0.9, 0.50, 0.5, 0.35, 0.5))
    engine = FuzzyInferenceEngine(t_norm="minimum")

    at_45 = engine.score(low).score
    at_50 = engine.score(high).score
    # docs/reviews/mathematical_review.md, verified by hand:
    #   S(.45) = (.8*.70 + .5*.72)/1.3 ; S(.50) = (1*.70 + .5*.72)/1.5
    assert at_45 == pytest.approx((0.8 * 0.70 + 0.5 * 0.72) / 1.3, abs=1e-15)
    assert at_50 == pytest.approx((1.0 * 0.70 + 0.5 * 0.72) / 1.5, abs=1e-15)
    assert at_45 == pytest.approx(0.7076923076923077, abs=1e-12)
    assert at_50 == pytest.approx(0.7066666666666667, abs=1e-15)
    # Raising reliability LOWERS the score here: the system is not globally
    # monotone and must never be documented as such.
    assert at_50 < at_45
    assert at_50 - at_45 == pytest.approx(-1 / 975, abs=1e-12)


def test_product_t_norm_is_flat_across_the_same_two_points() -> None:
    engine = FuzzyInferenceEngine(t_norm="product")
    at_45 = engine.score(vector((0.9, 0.45, 0.5, 0.35, 0.5))).score
    at_50 = engine.score(vector((0.9, 0.50, 0.5, 0.35, 0.5))).score
    assert at_45 == pytest.approx(at_50, abs=1e-15)
    assert at_45 == pytest.approx(0.7066666666666667, abs=1e-15)


def test_only_the_two_documented_rules_fire_at_the_counterexample() -> None:
    engine = FuzzyInferenceEngine(t_norm="minimum")
    fired = engine.score(vector((0.9, 0.45, 0.5, 0.35, 0.5))).activations
    assert {activation.rule_id for activation in fired} == {"R08", "R15"}
    by_id = {activation.rule_id: activation for activation in fired}
    assert by_id["R08"].strength == pytest.approx(0.8, abs=1e-15)
    assert by_id["R08"].consequent == 0.70
    assert by_id["R15"].strength == pytest.approx(0.5, abs=1e-15)
    assert by_id["R15"].consequent == 0.72


# --------------------------------------------------------------------------
# H. The same numbers through the chunk-level entry point
# --------------------------------------------------------------------------


@pytest.mark.parametrize("t_norm", T_NORMS)
def test_score_chunk_agrees_with_score_on_the_same_vector(t_norm: str) -> None:
    values = (0.83, 0.79, 0.31, 0.64, 0.27)
    candidate = CandidateChunk(
        chunk_id="c01",
        text="alpha particles",
        token_count=27,
        features=vector(values),
        question_id="hotpotqa:q1",
        dataset_id="hotpotqa",
    )
    engine = FuzzyInferenceEngine(t_norm=t_norm)
    assert engine.score_chunk(candidate).score == engine.score(vector(values)).score
    assert engine.score_chunk(candidate).score == pytest.approx(
        GOLDEN[values][0 if t_norm == "product" else 1], abs=1e-15
    )


@pytest.mark.parametrize("t_norm", T_NORMS)
def test_selection_time_overrides_reach_the_score(t_norm: str) -> None:
    candidate = CandidateChunk(
        chunk_id="c01",
        text="alpha particles",
        token_count=27,
        features=vector((0.9, 0.9, 0.5, 0.5, 0.5)),
        question_id="hotpotqa:q1",
        dataset_id="hotpotqa",
    )
    engine = FuzzyInferenceEngine(t_norm=t_norm)
    overridden = engine.score_chunk(candidate, redundancy=0.9, token_cost=0.9)
    assert overridden.score == pytest.approx(
        engine.score(vector((0.9, 0.9, 0.5, 0.9, 0.9))).score, abs=1e-15
    )
    assert overridden.score != engine.score_chunk(candidate).score


def test_an_unknown_t_norm_is_refused() -> None:
    with pytest.raises(ValueError, match="t_norm must be"):
        FuzzyInferenceEngine(t_norm="lukasiewicz")


def test_the_engine_still_takes_exactly_the_five_historical_features() -> None:
    engine = FuzzyInferenceEngine()
    assert FEATURES == ("relevance", "reliability", "recency", "redundancy", "token_cost")
    with pytest.raises(ValueError, match="missing="):
        engine.score({name: 0.5 for name in FEATURES[:4]})
    with pytest.raises(ValueError, match="extra="):
        engine.score({**vector((0.5,) * 5), "dense_score": 0.5})
