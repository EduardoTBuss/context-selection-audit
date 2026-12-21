"""Engine probes for feature ablation and rule-activation census.

Both classes duck-type ``FuzzyInferenceEngine.score_chunk`` so they can be
handed to ``AdaptiveFuzzySelector(engine=...)`` without touching the selector.

Neither probe may see a gold label: they receive only ``CandidateChunk``, which
by contract has no gold field. That ordering is the same one the test suite pins.
"""

from __future__ import annotations

from collections import Counter

from ..engine.fuzzy_rules import FEATURES, FuzzyInferenceEngine, FuzzyScore
from ..schemas import CandidateChunk

# The neutral point of every membership partition: low(.5)=0, medium(.5)=1,
# high(.5)=0. Ablating to this value removes a feature's ability to discriminate
# without pushing the rule base off its coverage guarantee (D >= .64).
NEUTRAL_VALUE = 0.5

ABLATABLE_FEATURES = FEATURES


def _feature_mapping(
    candidate: CandidateChunk,
    redundancy: float | None,
    token_cost: float | None,
) -> dict[str, float]:
    """Reproduce exactly what ``score_chunk`` would assemble."""
    return {
        "relevance": candidate.relevance,
        "reliability": candidate.reliability,
        "recency": candidate.recency,
        "redundancy": candidate.redundancy if redundancy is None else float(redundancy),
        "token_cost": candidate.token_cost if token_cost is None else float(token_cost),
    }


class AblatedEngine:
    """Score with one feature pinned to a constant, so it cannot discriminate.

    This answers "does this input change any decision?" directly, instead of
    inferring influence from the rule text. A feature whose ablation changes no
    selection is doing no work in this dataset, whatever the rule base says.
    """

    def __init__(
        self,
        ablated_feature: str | None,
        *,
        base: FuzzyInferenceEngine | None = None,
        constant: float = NEUTRAL_VALUE,
    ) -> None:
        if ablated_feature is not None and ablated_feature not in ABLATABLE_FEATURES:
            raise ValueError(f"ablated_feature must be None or one of {ABLATABLE_FEATURES}")
        if not 0.0 <= constant <= 1.0:
            raise ValueError("constant must be in [0, 1]")
        self.ablated_feature = ablated_feature
        self.constant = float(constant)
        self.base = base or FuzzyInferenceEngine()

    def score_chunk(
        self,
        candidate: CandidateChunk,
        *,
        redundancy: float | None = None,
        token_cost: float | None = None,
    ) -> FuzzyScore:
        features = _feature_mapping(candidate, redundancy, token_cost)
        if self.ablated_feature is not None:
            features[self.ablated_feature] = self.constant
        return self.base.score(features)


class CountingEngine:
    """Pass-through engine that tallies which rules actually fire.

    ``rule_firings`` counts scoring events in which a rule had strength > 0.
    ``events`` counts scoring calls, so a rule that never appears has a firing
    rate of exactly zero over a known denominator - the number that makes
    "this rule is dead in this dataset" a measurement rather than a claim.
    """

    def __init__(self, *, base: FuzzyInferenceEngine | None = None) -> None:
        self.base = base or FuzzyInferenceEngine()
        self.rule_firings: Counter[str] = Counter()
        self.events = 0

    def score_chunk(
        self,
        candidate: CandidateChunk,
        *,
        redundancy: float | None = None,
        token_cost: float | None = None,
    ) -> FuzzyScore:
        score = self.base.score_chunk(candidate, redundancy=redundancy, token_cost=token_cost)
        self.events += 1
        for activation in score.activations:
            self.rule_firings[activation.rule_id] += 1
        return score
