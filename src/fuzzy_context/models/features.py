"""The ten-column inference vector, with cost supplied by the registry (D7).

There is no evaluator record here. This same projection feeds fitting and
prediction, preventing budget-dependent cost from drifting between them.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.schemas import CandidateChunk, ContextBudget

FEATURE_NAMES = (
    "relevance", "redundancy", "token_cost", "reliability", "recency",
    "position", "dense_score", "question_coverage", "connectivity", "answer_type_match",
)
STATIC_FEATURE_NAMES = tuple(name for name in FEATURE_NAMES if name != "token_cost")


def pool_at_budget(
    pool: Sequence[CandidateChunk], budget: ContextBudget, *, question: str
) -> tuple[CandidateChunk, ...]:
    if budget.max_tokens <= 0:
        raise ValueError("item 11 requires a positive token budget")
    if not pool:
        return ()
    if {name for name in FEATURE_NAMES if REGISTRY.get(name).budget_dependent} != {"token_cost"}:
        raise ValueError("D7 requires token_cost to be the only budget-dependent feature")
    context = PoolContext(
        question=question, texts=tuple(c.text for c in pool),
        token_counts=tuple(c.token_count for c in pool),
        budget_tokens=budget.max_tokens, dataset_id=pool[0].dataset_id,
    )
    costs = REGISTRY.get("token_cost").extract(context)
    return tuple(
        replace(chunk, features={
            **{name: chunk.feature(name) for name in STATIC_FEATURE_NAMES},
            "token_cost": cost,
        })
        for chunk, cost in zip(pool, costs)
    )


def feature_matrix(
    pool: Sequence[CandidateChunk], budget: ContextBudget, *, question: str
) -> np.ndarray:
    projected = pool_at_budget(pool, budget, question=question)
    return np.asarray(
        [[c.feature(name) for name in FEATURE_NAMES] for c in projected], dtype=float
    ).reshape((-1, len(FEATURE_NAMES)))
