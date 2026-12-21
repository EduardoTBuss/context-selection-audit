"""Static scores enter exactly the same greedy admission loop as fuzzy (D6)."""

from collections.abc import Mapping, Sequence

from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.schemas import CandidateChunk, ContextBudget, ScoredChunk
from fuzzy_context.selectors._common import ScoreFunction, normalized_token_cost


def lookup_score_fn(scores_by_chunk_id: Mapping[str, float], budget: ContextBudget) -> ScoreFunction:
    # Snapshot the mapping: external mutation must not turn a static arm dynamic.
    scores = dict(scores_by_chunk_id)

    def score(candidate, selected, current_budget):
        if current_budget != budget:
            raise ValueError("precomputed scores belong to a different budget")
        return ScoredChunk(
            candidate=candidate, score=scores[candidate.chunk_id],
            effective_redundancy=candidate.features.get("redundancy", 0.0),
            effective_token_cost=normalized_token_cost(candidate, budget),
        )

    return score


def relevance_scores(pool: Sequence[CandidateChunk]) -> dict[str, float]:
    return {chunk.chunk_id: chunk.relevance for chunk in pool}


def oracle_scores_for_pool(
    pool: Sequence[CandidateChunk], gold_chunk_ids: frozenset[str], budget: ContextBudget
) -> dict[str, float]:
    """Evaluation-only ceiling: gold first, cheapest gold first (D5).

    THE formula, in one place. Equal value per gold paragraph makes
    cheapest-first optimal for gold COUNT under a token cap, and a pool-order
    oracle could spend the budget on the expensive gold, block the cheap one and
    report a ceiling BELOW the real one. Clipping keeps the score in [0, 1] even
    for a gold paragraph that cannot fit at all.

    It takes the pool and the gold set rather than a record because the runner
    holds those two separately - and because writing the formula a second time
    at the call site is exactly how this project once moved a published number.
    """
    if budget.max_tokens <= 0:
        raise ValueError("oracle scoring requires a positive budget")
    return {
        chunk.chunk_id: (
            1 - 0.5 * min(chunk.token_count / budget.max_tokens, 1)
            if chunk.chunk_id in gold_chunk_ids
            else 0.0
        )
        for chunk in pool
    }


def oracle_scores(record: QuestionRecord, budget: ContextBudget) -> dict[str, float]:
    """The same ceiling, addressed by record. One implementation, two doors."""
    return oracle_scores_for_pool(record.pool, record.gold_chunk_ids, budget)
