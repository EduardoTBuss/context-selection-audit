"""Deterministic relevance-only Top-K baseline with a hard token cap."""

from __future__ import annotations

from collections.abc import Sequence

from fuzzy_context.schemas import CandidateChunk, ContextBudget, ScoredChunk, SelectionTrace
from fuzzy_context.selectors._common import build_trace, normalized_token_cost, validate_pool


class BaselineTopKSelector:
    """Admit up to ``k`` candidates in descending relevance order.

    Equal scores preserve pool order. Candidates that do not fit are skipped;
    later, smaller candidates may still be admitted. Returned chunks always use
    the original pool order, the canonical order for downstream prompt assembly.
    """

    def __init__(self, k: int | None = None) -> None:
        if k is not None and (isinstance(k, bool) or not isinstance(k, int)):
            raise TypeError("k must be an integer or None")
        if k is not None and k < 0:
            raise ValueError("k must be non-negative")
        self.k = k

    def select(self, candidates: Sequence[CandidateChunk], budget: ContextBudget) -> SelectionTrace:
        pool = validate_pool(candidates, budget)
        limit = len(pool) if self.k is None else self.k
        ranked = sorted(enumerate(pool), key=lambda item: (-item[1].relevance, item[0]))
        admitted: dict[str, int] = {}
        used = 0
        for _, candidate in ranked:
            if len(admitted) >= limit:
                break
            if used + candidate.token_count <= budget.max_tokens:
                admitted[candidate.chunk_id] = len(admitted) + 1
                used += candidate.token_count

        scored = {
            candidate.chunk_id: ScoredChunk(
                candidate=candidate,
                score=candidate.relevance,
                # The lexical baseline ranks by relevance ALONE. Redundancy is
                # recorded for the trace only, so a pool that does not carry it -
                # the narrow rungs of the dimensionality ladder - must not crash a
                # selector that never used it to decide anything.
                effective_redundancy=candidate.features.get("redundancy", 0.0),
                effective_token_cost=normalized_token_cost(candidate, budget),
                selected=candidate.chunk_id in admitted,
                admission_rank=admitted.get(candidate.chunk_id),
            )
            for candidate in pool
        }
        return build_trace(selector="baseline_topk", pool=pool, budget=budget, scored_by_id=scored)
