"""Shared selector validation, greedy admission and trace construction."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from fuzzy_context.schemas import CandidateChunk, ContextBudget, ScoredChunk, SelectionTrace


def validate_pool(candidates: Sequence[CandidateChunk], budget: ContextBudget) -> tuple[CandidateChunk, ...]:
    if not isinstance(budget, ContextBudget):
        raise TypeError("budget must be a ContextBudget")
    pool = tuple(candidates)
    if not all(isinstance(candidate, CandidateChunk) for candidate in pool):
        raise TypeError("candidates must contain only CandidateChunk values")
    ids = [candidate.chunk_id for candidate in pool]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate chunk_id values must be unique")
    if pool:
        question_ids = {candidate.question_id for candidate in pool}
        dataset_ids = {candidate.dataset_id for candidate in pool}
        if len(question_ids) != 1 or len(dataset_ids) != 1:
            raise ValueError("a selector pool must contain exactly one dataset_id and one question_id")
    return pool


def normalized_token_cost(candidate: CandidateChunk, budget: ContextBudget) -> float:
    """Derive cost from external token count relative to the original hard cap."""

    if budget.max_tokens == 0:
        return 0.0 if candidate.token_count == 0 else 1.0
    return min(candidate.token_count / budget.max_tokens, 1.0)


def build_trace(
    *,
    selector: str,
    pool: tuple[CandidateChunk, ...],
    budget: ContextBudget,
    scored_by_id: dict[str, ScoredChunk],
) -> SelectionTrace:
    canonical = tuple(scored_by_id[candidate.chunk_id] for candidate in pool)
    selected_ids = tuple(item.candidate.chunk_id for item in canonical if item.selected)
    skipped_ids = tuple(item.candidate.chunk_id for item in canonical if not item.selected)
    total_tokens = sum(item.candidate.token_count for item in canonical if item.selected)
    return SelectionTrace(
        selector=selector,
        question_id=pool[0].question_id if pool else None,
        dataset_id=pool[0].dataset_id if pool else None,
        budget=budget,
        scored_chunks=canonical,
        selected_chunk_ids=selected_ids,
        skipped_chunk_ids=skipped_ids,
        total_tokens=total_tokens,
    )


# The score of one candidate given what has already been admitted. Everything a
# greedy selector needs to differ from another greedy selector fits in here.
ScoreFunction = Callable[
    [CandidateChunk, tuple[CandidateChunk, ...], ContextBudget], ScoredChunk
]


def greedy_admit(
    *,
    selector: str,
    candidates: Sequence[CandidateChunk],
    budget: ContextBudget,
    score_fn: ScoreFunction,
) -> SelectionTrace:
    """Rescore every remaining candidate after each admission, take the best fit.

    SINGLE SOURCE for the admission procedure. The confounding grid of item 6
    compares a fuzzy controller against a rule-free aggregator, and that
    comparison only isolates the scoring function if the procedure AROUND the
    scoring function is literally the same code. A duplicated helper already
    moved a published number in this project once (the tokenizer divergence of
    2026-09-19); an entire duplicated admission loop would move far more.

    Tie-breaks fall back to pool order, which is deterministic but arbitrary -
    item 3 measured that 36.4% of HotpotQA questions were decided this way. That
    is a property of the procedure, so every selector using it inherits the same
    weakness, which is exactly what makes them comparable.
    """
    pool = validate_pool(candidates, budget)
    indices = {candidate.chunk_id: index for index, candidate in enumerate(pool)}
    remaining = list(pool)
    selected: list[CandidateChunk] = []
    snapshots: dict[str, ScoredChunk] = {}
    used = 0

    while remaining:
        current = {
            candidate.chunk_id: score_fn(candidate, tuple(selected), budget)
            for candidate in remaining
        }
        fitting = [c for c in remaining if used + c.token_count <= budget.max_tokens]
        if not fitting:
            snapshots.update(current)
            remaining.clear()
            break
        winner = min(
            fitting,
            key=lambda candidate: (
                -current[candidate.chunk_id].score,
                indices[candidate.chunk_id],
            ),
        )
        rank = len(selected) + 1
        scored = current[winner.chunk_id]
        snapshots[winner.chunk_id] = ScoredChunk(
            candidate=winner,
            score=scored.score,
            effective_redundancy=scored.effective_redundancy,
            effective_token_cost=scored.effective_token_cost,
            fired_rules=scored.fired_rules,
            selected=True,
            admission_rank=rank,
        )
        selected.append(winner)
        used += winner.token_count
        remaining.remove(winner)

    return build_trace(selector=selector, pool=pool, budget=budget, scored_by_id=snapshots)
