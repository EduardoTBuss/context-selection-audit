"""Adaptive fuzzy selector with redundancy recomputed after each admission."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from fuzzy_context.engine.fuzzy_rules import FuzzyInferenceEngine
from fuzzy_context.features.primitives import jaccard_terms, tokenize_lexical
from fuzzy_context.schemas import CandidateChunk, ContextBudget, ScoredChunk, SelectionTrace
from fuzzy_context.selectors._common import greedy_admit, normalized_token_cost

RedundancyCallback = Callable[[CandidateChunk, tuple[CandidateChunk, ...]], float]


def lexical_redundancy(candidate: CandidateChunk, selected: tuple[CandidateChunk, ...]) -> float:
    """Maximum case-folded token-set Jaccard similarity to selected chunks.

    This deterministic fallback is intentionally simple and language-agnostic.
    Experiments may inject a preregistered semantic redundancy callback.
    """

    if not selected:
        return 0.0
    # Same tokenizer and same empty-set convention as the static redundancy that
    # is exported to the ANFIS table. The two differ in DEFINITION by design
    # (static pool-wise vs dynamic against admitted chunks, sections 38.5 and 43);
    # they must not also differ in how they split words.
    candidate_terms = set(tokenize_lexical(candidate.text))
    return max(
        (jaccard_terms(candidate_terms, set(tokenize_lexical(admitted.text)))
         for admitted in selected),
        default=0.0,
    )


class AdaptiveFuzzySelector:
    """Repeatedly score remaining candidates and greedily admit the best fit."""

    def __init__(
        self,
        *,
        engine: FuzzyInferenceEngine | None = None,
        redundancy_callback: RedundancyCallback = lexical_redundancy,
    ) -> None:
        if not callable(redundancy_callback):
            raise TypeError("redundancy_callback must be callable")
        self.engine = engine or FuzzyInferenceEngine()
        self.redundancy_callback = redundancy_callback

    def _score(
        self,
        candidate: CandidateChunk,
        selected: tuple[CandidateChunk, ...],
        budget: ContextBudget,
    ) -> ScoredChunk:
        redundancy = self.redundancy_callback(candidate, selected)
        if isinstance(redundancy, bool) or not isinstance(redundancy, (int, float)):
            raise TypeError("redundancy callback must return a real number")
        redundancy = float(redundancy)
        if not 0.0 <= redundancy <= 1.0:
            raise ValueError("redundancy callback must return a value in [0, 1]")
        token_cost = normalized_token_cost(candidate, budget)
        fuzzy_score = self.engine.score_chunk(candidate, redundancy=redundancy, token_cost=token_cost)
        return ScoredChunk(
            candidate=candidate,
            score=fuzzy_score.score,
            effective_redundancy=redundancy,
            effective_token_cost=token_cost,
            fired_rules=fuzzy_score.activations,
        )

    def select(self, candidates: Sequence[CandidateChunk], budget: ContextBudget) -> SelectionTrace:
        # The admission procedure lives in _common.greedy_admit and is shared
        # with every other greedy selector, so a comparison between them
        # isolates the scoring function and nothing else.
        return greedy_admit(
            selector="adaptive_fuzzy",
            candidates=candidates,
            budget=budget,
            score_fn=self._score,
        )
