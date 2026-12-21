"""D6: the item-11 top-k arm must be bit-identical to ``BaselineTopKSelector``.

Item 11 does NOT call ``BaselineTopKSelector``. Its top-k arm is
``greedy_admit`` with ``score = relevance``, because every arm of the curve has
to go through the SAME admission loop or the comparison measures the procedure
instead of the scorer (decision D6).

That choice only costs nothing if the two really are the same function. If they
ever diverge, the item-11 top-k number stops being comparable with the top-k
numbers already published for items 2, 3 and 6 - and nothing else in the suite
would notice, because each one is internally consistent. Hence this file.

Everything here is synthetic and offline.
"""

from __future__ import annotations

import random

import pytest

from fuzzy_context.experiments.scoring import lookup_score_fn, relevance_scores
from fuzzy_context.schemas import CandidateChunk, ContextBudget, SelectionTrace
from fuzzy_context.selectors._common import greedy_admit
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector

QUESTION_ID = "hotpotqa:q0001"
FUZZ_SEED = 20260919
RELEVANCES = (0.0, 0.25, 0.5, 0.5, 0.75, 1.0, 1.0)
TOKEN_COUNTS = (0, 1, 7, 50, 120, 300)
BUDGETS = (0, 1, 10, 64, 256)


def chunk(index: int, relevance: float, token_count: int) -> CandidateChunk:
    return CandidateChunk(
        chunk_id=f"{QUESTION_ID}#{index}",
        text=f"paragraph {index}",
        token_count=token_count,
        # redundancy rides along because both code paths record it in the trace;
        # neither may use it to decide anything in this arm.
        features={"relevance": relevance, "redundancy": 0.25},
        question_id=QUESTION_ID,
        dataset_id="hotpotqa",
    )


def pool_from(pairs: tuple[tuple[float, int], ...]) -> tuple[CandidateChunk, ...]:
    return tuple(chunk(i, rel, tokens) for i, (rel, tokens) in enumerate(pairs))


def admit_by_relevance(
    pool: tuple[CandidateChunk, ...], budget: ContextBudget
) -> SelectionTrace:
    """Exactly what ``run_data_efficiency`` does for the ``topk_relevance`` arm."""
    return greedy_admit(
        selector="topk_relevance",
        candidates=pool,
        budget=budget,
        score_fn=lookup_score_fn(relevance_scores(pool), budget),
    )


def fingerprint(trace: SelectionTrace) -> dict[str, object]:
    """Everything about a trace that a downstream number can depend on."""
    return {
        "selected": trace.selected_chunk_ids,
        "skipped": trace.skipped_chunk_ids,
        "total_tokens": trace.total_tokens,
        "ranks": tuple(
            (item.candidate.chunk_id, item.admission_rank) for item in trace.scored_chunks
        ),
        "scores": tuple((item.candidate.chunk_id, item.score) for item in trace.scored_chunks),
    }


# Each case names the way it could break the equivalence, not the shape it has.
CASES: dict[str, tuple[tuple[tuple[float, int], ...], int]] = {
    "plain_descending_relevance": (((0.9, 10), (0.6, 10), (0.3, 10)), 64),
    "everything_fits": (((0.1, 1), (0.9, 1), (0.5, 1)), 256),
    "a_big_high_relevance_chunk_is_skipped_and_smaller_ones_admitted": (
        ((1.0, 300), (0.4, 10), (0.2, 5)),
        64,
    ),
    "the_budget_is_exhausted_mid_scan": (((0.9, 40), (0.8, 40), (0.7, 1)), 64),
    "all_relevances_tie_so_pool_order_decides": (
        ((0.5, 10), (0.5, 10), (0.5, 10), (0.5, 10)),
        25,
    ),
    "ties_only_among_the_top_scorers": (((1.0, 30), (1.0, 30), (0.2, 30)), 64),
    "nothing_fits_at_all": (((0.9, 300), (0.8, 400)), 64),
    "a_single_chunk_that_fits": (((0.4, 10),), 64),
    "a_single_chunk_that_does_not_fit": (((0.4, 900),), 64),
    "zero_token_chunks_are_free": (((0.1, 0), (0.9, 0), (0.5, 900)), 1),
    "a_zero_budget_admits_only_free_chunks": (((0.9, 0), (0.8, 3)), 0),
    "relevance_zero_everywhere": (((0.0, 10), (0.0, 10)), 15),
    "exact_fit_to_the_last_token": (((0.9, 32), (0.8, 32), (0.7, 1)), 64),
}


@pytest.mark.parametrize("case", sorted(CASES), ids=sorted(CASES))
def test_greedy_admit_on_relevance_equals_the_published_topk_baseline(case: str) -> None:
    """D6: the two admission paths must agree on every hand-built edge pool."""
    pairs, budget_tokens = CASES[case]
    pool = pool_from(pairs)
    budget = ContextBudget(max_tokens=budget_tokens)

    assert fingerprint(admit_by_relevance(pool, budget)) == fingerprint(
        BaselineTopKSelector().select(pool, budget)
    )


def test_both_paths_accept_an_empty_pool_and_agree_on_nothing() -> None:
    """D6: the degenerate pool must not be the one shape where they differ."""
    budget = ContextBudget(max_tokens=64)
    mine = admit_by_relevance((), budget)
    theirs = BaselineTopKSelector().select((), budget)
    assert fingerprint(mine) == fingerprint(theirs)
    assert mine.selected_chunk_ids == () and mine.total_tokens == 0


def test_the_hand_built_cases_are_not_all_trivially_empty_or_trivially_full() -> None:
    """Guards the parametrised suite above from passing for a vacuous reason."""
    outcomes = set()
    for pairs, budget_tokens in CASES.values():
        pool = pool_from(pairs)
        trace = admit_by_relevance(pool, ContextBudget(max_tokens=budget_tokens))
        outcomes.add(
            "none" if not trace.selected_chunk_ids
            else "all" if len(trace.selected_chunk_ids) == len(pool)
            else "partial"
        )
    assert outcomes == {"none", "all", "partial"}


def test_the_two_paths_agree_on_hundreds_of_random_pools() -> None:
    """D6 as a property, not as a handful of cases: fixed seed, no network."""
    rng = random.Random(FUZZ_SEED)
    partial_selections = 0

    for _ in range(400):
        size = rng.randint(0, 8)
        pool = pool_from(
            tuple(
                (rng.choice(RELEVANCES), rng.choice(TOKEN_COUNTS)) for _ in range(size)
            )
        )
        budget = ContextBudget(max_tokens=rng.choice(BUDGETS))
        mine = admit_by_relevance(pool, budget)
        assert fingerprint(mine) == fingerprint(BaselineTopKSelector().select(pool, budget))
        if pool and 0 < len(mine.selected_chunk_ids) < len(pool):
            partial_selections += 1

    # The corpus must contain real decisions, not 400 empty or 400 full pools.
    assert partial_selections > 50, partial_selections


def test_the_lookup_score_fn_snapshots_its_mapping() -> None:
    """D6: a static arm must stay static - a later mutation cannot reach the loop."""
    pool = pool_from(((0.2, 10), (0.9, 10)))
    budget = ContextBudget(max_tokens=64)
    scores = relevance_scores(pool)
    score_fn = lookup_score_fn(scores, budget)

    scores[pool[0].chunk_id] = 1.0  # the caller mutates AFTER handing it over
    scored = score_fn(pool[0], (), budget)
    assert scored.score == pytest.approx(0.2)


def test_precomputed_scores_refuse_a_different_budget() -> None:
    """D7/D9: a score table belongs to ONE budget; reuse must fail loudly."""
    pool = pool_from(((0.2, 10),))
    score_fn = lookup_score_fn(relevance_scores(pool), ContextBudget(max_tokens=256))
    with pytest.raises(ValueError, match="different budget"):
        score_fn(pool[0], (), ContextBudget(max_tokens=512))


def test_the_runner_reaches_topk_through_the_shared_loop_and_not_the_baseline_class() -> None:
    """D6: item 11 must import the admission loop, never a second selector."""
    from pathlib import Path

    source = Path("scripts/run_data_efficiency.py").read_text(encoding="utf-8")
    assert "from fuzzy_context.selectors._common import greedy_admit" in source
    assert "baseline_topk" not in source and "BaselineTopKSelector" not in source
