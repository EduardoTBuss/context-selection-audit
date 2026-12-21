"""A rule-free aggregator: the "more information" arm of the confounding grid.

Item 6 has to tell two explanations apart (section 6.3). Adding a feature adds
information AND adds rules, and a curve that only goes up cannot say which one
did it. So the grid needs an arm where the RULE COMPLEXITY IS HELD CONSTANT
while the feature set grows. This is that arm, and its rule complexity is
constant at zero: it has no rules at all, only a declared direction per feature
and an unweighted mean.

Why unweighted, and why that is a feature of the design rather than laziness:

* weights would have to be fitted, fitting needs labels, and labels spend the
  supervision budget that section 44.3 says must be counted;
* an unweighted mean has no free parameter, so nothing about it can be tuned
  to the test set, which is what a control arm needs;
* it is expected to be WEAK. Pre-registration P7 says outright that it should
  not beat top-k. It is a control, not a contender, and reporting it as a
  contender would be the dishonest reading.

The admission procedure is imported, not re-implemented: it is the same
``greedy_admit`` the fuzzy selector uses, so a difference between the two arms
is a difference of scoring and of nothing else.

🔴 The polarity table is deliberately INCOMPLETE
------------------------------------------------
``position`` and ``connectivity`` have no entry. "Lost in the Middle" predicts a
U shape for position, not a monotone direction, and a highly connected paragraph
can be a multi-hop bridge or can be generic filler. Declaring a direction for
either would be choosing the result instead of measuring it. The constructor
therefore REFUSES them unless the caller states a polarity explicitly, which is
how the pre-registered both-polarities sensitivity run stays visible in the code
instead of hiding inside a default.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from fuzzy_context.schemas import CandidateChunk, ContextBudget, ScoredChunk, SelectionTrace
from fuzzy_context.selectors._common import greedy_admit, normalized_token_cost
from fuzzy_context.selectors.adaptive_fuzzy_selector import (
    RedundancyCallback,
    lexical_redundancy,
)

# +1: a higher raw value is better. -1: a lower raw value is better.
DECLARED_POLARITY: Mapping[str, int] = {
    "relevance": +1,
    "dense_score": +1,
    "question_coverage": +1,
    "answer_type_match": +1,
    "reliability": +1,
    "recency": +1,
    "redundancy": -1,
    "token_cost": -1,
}

UNDECLARED_POLARITY: frozenset[str] = frozenset({"position", "connectivity"})


class AggregateSelector:
    """Greedy admission driven by the mean of sign-corrected features."""

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        polarity: Mapping[str, int] | None = None,
        redundancy_callback: RedundancyCallback = lexical_redundancy,
        name: str = "aggregate_mean",
    ) -> None:
        names = tuple(feature_names)
        if not names:
            raise ValueError("an aggregator must read at least one feature")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate features in aggregator: {names}")

        resolved: dict[str, int] = {}
        supplied = dict(polarity or {})
        for feature in names:
            sign = supplied.get(feature, DECLARED_POLARITY.get(feature))
            if sign is None:
                raise ValueError(
                    f"feature {feature!r} has no declared polarity. Declaring one here "
                    "would choose the result instead of measuring it; pass an explicit "
                    "polarity and run BOTH, as the item 6 pre-registration requires."
                )
            if sign not in (-1, +1):
                raise ValueError(f"polarity of {feature!r} must be -1 or +1, got {sign!r}")
            resolved[feature] = sign

        self.feature_names = names
        self.polarity: Mapping[str, int] = resolved
        self.redundancy_callback = redundancy_callback
        self.name = name

    @property
    def describes(self) -> dict[str, object]:
        """What has to travel into the manifest for this arm to be reproducible."""
        return {
            "selector": self.name,
            "features": list(self.feature_names),
            "polarity": {name: self.polarity[name] for name in self.feature_names},
            "aggregation": "unweighted mean of sign-corrected features",
            "free_parameters": 0,
        }

    def _oriented(self, name: str, value: float) -> float:
        return value if self.polarity[name] > 0 else 1.0 - value

    def _score(
        self,
        candidate: CandidateChunk,
        selected: tuple[CandidateChunk, ...],
        budget: ContextBudget,
    ) -> ScoredChunk:
        # Redundancy and cost are overridden with their SELECTION-TIME values,
        # exactly as the fuzzy arm does, or the two arms would be reading
        # different vectors and the comparison would measure that instead.
        redundancy = float(self.redundancy_callback(candidate, selected))
        if not 0.0 <= redundancy <= 1.0:
            raise ValueError("redundancy callback must return a value in [0, 1]")
        token_cost = normalized_token_cost(candidate, budget)
        overrides = {"redundancy": redundancy, "token_cost": token_cost}

        total = 0.0
        for name in self.feature_names:
            value = overrides.get(name)
            if value is None:
                value = candidate.feature(name)
            total += self._oriented(name, float(value))

        return ScoredChunk(
            candidate=candidate,
            score=total / len(self.feature_names),
            effective_redundancy=redundancy,
            effective_token_cost=token_cost,
        )

    def select(
        self, candidates: Sequence[CandidateChunk], budget: ContextBudget
    ) -> SelectionTrace:
        return greedy_admit(
            selector=self.name,
            candidates=candidates,
            budget=budget,
            score_fn=self._score,
        )
