"""D5: the ceiling is gold-first AND cheapest-gold-first, and it is optimal.

The oracle is reported as a CEILING and never as a method, which means the only
way it can be wrong is by being too LOW: a ceiling that a real selector could
beat is not a ceiling, it is a bug that makes every gap in the paper look
smaller than it is.

Two properties carry that, and this file separates them on purpose:

1. every gold paragraph outranks every non-gold one;
2. among gold, the CHEAPEST goes first - the optimal rule for maximising the
   COUNT of admitted items under a token cap.

Property 2 is the one that is easy to lose, because a pool-order oracle looks
right on most questions. The adversarial pools below are built so that a
pool-order oracle reports a strictly LOWER ceiling, and the brute-force check
compares the admitted gold count against the true optimum of the underlying
knapsack (unit values, token weights).
"""

from __future__ import annotations

import itertools
import random

import pytest

from conftest import make_record
from fuzzy_context.experiments.scoring import (
    lookup_score_fn,
    oracle_scores,
    oracle_scores_for_pool,
    relevance_scores,
)
from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors._common import greedy_admit

QUESTION_ID = "hotpotqa:q0001"
FUZZ_SEED = 20260919


def chunk(index: int, token_count: int, *, relevance: float) -> CandidateChunk:
    return CandidateChunk(
        chunk_id=f"c{index}",
        text=f"paragraph {index}",
        token_count=token_count,
        features={"relevance": relevance, "redundancy": 0.1},
        question_id=QUESTION_ID,
        dataset_id="hotpotqa",
    )


def adversarial_pool(
    token_counts: tuple[int, ...], gold_positions: tuple[int, ...]
) -> tuple[tuple[CandidateChunk, ...], frozenset[str]]:
    """Gold paragraphs are given the WORST relevance, non-gold the best.

    A ceiling that quietly followed relevance instead of the label would pick
    the distractors here, so these fixtures cannot pass by accident.
    """
    pool = tuple(
        chunk(i, tokens, relevance=0.0 if i in gold_positions else 1.0)
        for i, tokens in enumerate(token_counts)
    )
    gold = frozenset(pool[i].chunk_id for i in gold_positions)
    return pool, gold


def admit(pool, scores, budget):
    return greedy_admit(
        selector="oracle_ceiling",
        candidates=pool,
        budget=budget,
        score_fn=lookup_score_fn(scores, budget),
    )


def pool_order_oracle(pool, gold: frozenset[str]) -> dict[str, float]:
    """The naive ceiling D5 rejects: gold first, but ties broken by pool order."""
    return {c.chunk_id: (1.0 if c.chunk_id in gold else 0.0) for c in pool}


def admitted_gold(trace, gold: frozenset[str]) -> tuple[str, ...]:
    return tuple(cid for cid in trace.selected_chunk_ids if cid in gold)


# ---------------------------------------------------------------------------
# The formula itself
# ---------------------------------------------------------------------------


def test_every_gold_paragraph_outranks_every_non_gold_one() -> None:
    """D5 property 1: no distractor may ever be admitted ahead of a gold."""
    pool, gold = adversarial_pool((10, 2048, 1, 500), gold_positions=(1, 2))
    scores = oracle_scores_for_pool(pool, gold, ContextBudget(max_tokens=512))

    gold_scores = [scores[cid] for cid in scores if cid in gold]
    other_scores = [scores[cid] for cid in scores if cid not in gold]
    assert min(gold_scores) > max(other_scores)
    assert other_scores == [0.0, 0.0]


def test_the_cheapest_gold_scores_highest_and_the_order_is_strict() -> None:
    """D5 property 2: among gold, the score must decrease with token count."""
    pool, gold = adversarial_pool((10, 40, 90, 200), gold_positions=(0, 1, 2, 3))
    budget = ContextBudget(max_tokens=512)
    scores = oracle_scores_for_pool(pool, gold, budget)

    by_cost = sorted(pool, key=lambda c: c.token_count)
    ranked = [scores[c.chunk_id] for c in by_cost]
    assert ranked == sorted(ranked, reverse=True)
    assert len(set(ranked)) == len(ranked)
    assert scores[pool[0].chunk_id] == pytest.approx(1 - 0.5 * 10 / 512)


def test_a_gold_paragraph_larger_than_the_budget_still_outranks_a_distractor() -> None:
    """Clipping keeps the score in [0, 1] without inverting the gold barrier."""
    pool, gold = adversarial_pool((5000, 10), gold_positions=(0,))
    scores = oracle_scores_for_pool(pool, gold, ContextBudget(max_tokens=256))
    assert scores[pool[0].chunk_id] == pytest.approx(0.5)
    assert scores[pool[1].chunk_id] == 0.0


def test_the_ceiling_refuses_a_non_positive_budget() -> None:
    """A zero budget would divide by zero and publish a silent NaN ceiling."""
    pool, gold = adversarial_pool((10,), gold_positions=(0,))
    with pytest.raises(ValueError, match="positive budget"):
        oracle_scores_for_pool(pool, gold, ContextBudget(max_tokens=0))


def test_the_record_door_and_the_pool_door_are_the_same_formula() -> None:
    """D5: two entry points, one implementation - never a second formula."""
    record = make_record()
    budget = ContextBudget(max_tokens=256)
    assert oracle_scores(record, budget) == oracle_scores_for_pool(
        record.pool, record.gold_chunk_ids, budget
    )


# ---------------------------------------------------------------------------
# The adversarial pools: where pool order reports a LOWER ceiling
# ---------------------------------------------------------------------------


def test_when_only_one_gold_fits_the_ceiling_takes_the_cheap_one() -> None:
    """D5: the expensive gold comes FIRST in the pool, so order must not win."""
    pool, gold = adversarial_pool((90, 20, 5), gold_positions=(0, 1))
    budget = ContextBudget(max_tokens=100)  # 90 + 20 does not fit

    trace = admit(pool, oracle_scores_for_pool(pool, gold, budget), budget)
    assert admitted_gold(trace, gold) == ("c1",)

    # Sensitivity: a pool-order oracle really does pick the other one here.
    naive = admit(pool, pool_order_oracle(pool, gold), budget)
    assert admitted_gold(naive, gold) == ("c0",)


def test_cheapest_first_admits_two_gold_where_pool_order_admits_one() -> None:
    """D5: the case that makes a pool-order ceiling report BELOW the real one."""
    pool, gold = adversarial_pool((70, 50, 50, 5), gold_positions=(0, 1, 2))
    budget = ContextBudget(max_tokens=100)

    trace = admit(pool, oracle_scores_for_pool(pool, gold, budget), budget)
    naive = admit(pool, pool_order_oracle(pool, gold), budget)

    assert len(admitted_gold(trace, gold)) == 2
    assert len(admitted_gold(naive, gold)) == 1
    assert admitted_gold(trace, gold) == ("c1", "c2")


def test_gold_is_admitted_before_any_distractor_even_a_free_one() -> None:
    """D5 property 1 under admission, not only under scoring."""
    pool, gold = adversarial_pool((0, 0, 30), gold_positions=(2,))
    budget = ContextBudget(max_tokens=64)
    trace = admit(pool, oracle_scores_for_pool(pool, gold, budget), budget)
    # selected_chunk_ids is canonical POOL order; admission order is the rank.
    ranks = {item.candidate.chunk_id: item.admission_rank for item in trace.scored_chunks}
    assert ranks["c2"] == 1
    assert set(trace.selected_chunk_ids) == {"c0", "c1", "c2"}


# ---------------------------------------------------------------------------
# Brute force: the ceiling equals the true optimum
# ---------------------------------------------------------------------------


def best_possible_gold_count(pool, gold: frozenset[str], budget: ContextBudget) -> int:
    """Reference model: exhaustive search over subsets of the gold paragraphs."""
    golds = [c for c in pool if c.chunk_id in gold]
    best = 0
    for size in range(len(golds), 0, -1):
        for combination in itertools.combinations(golds, size):
            if sum(c.token_count for c in combination) <= budget.max_tokens:
                return size
    return best


def test_the_ceiling_matches_exhaustive_search_on_random_pools() -> None:
    """D5: greedy cheapest-first must equal the optimum, not approximate it."""
    rng = random.Random(FUZZ_SEED)
    saw_a_partial_ceiling = 0

    for _ in range(300):
        size = rng.randint(1, 7)
        token_counts = tuple(rng.choice((0, 3, 17, 40, 90, 260)) for _ in range(size))
        n_gold = rng.randint(1, size)
        gold_positions = tuple(rng.sample(range(size), n_gold))
        pool, gold = adversarial_pool(token_counts, gold_positions)
        budget = ContextBudget(max_tokens=rng.choice((16, 64, 128, 256)))

        trace = admit(pool, oracle_scores_for_pool(pool, gold, budget), budget)
        optimum = best_possible_gold_count(pool, gold, budget)
        assert len(admitted_gold(trace, gold)) == optimum
        if 0 < optimum < len(gold):
            saw_a_partial_ceiling += 1

    # Not vacuous: the corpus contains pools where the ceiling is below 1.0.
    assert saw_a_partial_ceiling > 30, saw_a_partial_ceiling


def test_the_ceiling_is_never_below_the_topk_arm_on_random_pools() -> None:
    """A ceiling a real arm can beat is not a ceiling: the whole gap collapses."""
    rng = random.Random(FUZZ_SEED + 1)
    strictly_above = 0

    for _ in range(300):
        size = rng.randint(1, 8)
        token_counts = tuple(rng.choice((2, 11, 45, 80, 210)) for _ in range(size))
        gold_positions = tuple(rng.sample(range(size), rng.randint(1, size)))
        pool, gold = adversarial_pool(token_counts, gold_positions)
        # Relevance must vary here, otherwise top-k is the pool-order floor.
        pool = tuple(
            CandidateChunk(
                chunk_id=c.chunk_id,
                text=c.text,
                token_count=c.token_count,
                features={"relevance": rng.choice((0.0, 0.3, 0.6, 1.0)), "redundancy": 0.1},
                question_id=c.question_id,
                dataset_id=c.dataset_id,
            )
            for c in pool
        )
        budget = ContextBudget(max_tokens=rng.choice((16, 64, 256)))

        ceiling = admit(pool, oracle_scores_for_pool(pool, gold, budget), budget)
        topk = greedy_admit(
            selector="topk_relevance",
            candidates=pool,
            budget=budget,
            score_fn=lookup_score_fn(relevance_scores(pool), budget),
        )
        ceiling_recall = len(admitted_gold(ceiling, gold)) / len(gold)
        topk_recall = len(admitted_gold(topk, gold)) / len(gold)
        assert ceiling_recall >= topk_recall
        strictly_above += ceiling_recall > topk_recall

    assert strictly_above > 30, strictly_above
