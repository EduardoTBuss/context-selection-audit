"""Read the feature cache back into records, keeping the label barrier intact.

The writer is ``scripts/build_feature_cache.py``; this is the only reader. Two
properties matter more than anything else here, and both are structural rather
than a matter of the caller behaving well:

1. ``is_gold`` travels in its own column and lands ONLY in
   ``QuestionRecord.gold_chunk_ids``. It never reaches ``CandidateChunk`` -
   ``schemas.py`` would refuse the name anyway, which is the point: the barrier
   holds even if this module were written carelessly.
2. ``token_cost`` is absent from the cache on purpose (decision D7) and is
   recomputed for the requested budget by the registry itself. There is no
   second formula for it anywhere in the project.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.models.features import STATIC_FEATURE_NAMES
from fuzzy_context.schemas import CandidateChunk, ContextBudget

VALID_SPLITS = ("train", "dev", "test")


@dataclass(frozen=True, slots=True)
class CachedPool:
    """One question as the cache stores it: pool, gold set, and nothing else.

    Kept separate from ``QuestionRecord`` for one reason - a record demands a
    ``split``, and the reader must be able to hand a caller the pool for a
    budget it did not know about when the split was read. The conversion is one
    call away and the gold set rides along, evaluator-side.
    """

    question_id: str
    split: str
    question: str
    answer: str
    chunk_ids: tuple[str, ...]
    texts: tuple[str, ...]
    token_counts: tuple[int, ...]
    static_features: tuple[dict[str, float], ...]
    gold_chunk_ids: frozenset[str]

    @property
    def dataset_id(self) -> str:
        prefix, separator, _ = self.question_id.partition(":")
        if not separator or prefix not in {"hotpotqa", "musique"}:
            raise ValueError(f"unknown dataset prefix in question_id {self.question_id!r}")
        return prefix

    def pool_at(self, budget: ContextBudget) -> tuple[CandidateChunk, ...]:
        """Rebuild the pool with ``token_cost`` computed for THIS budget (D7)."""
        if budget.max_tokens <= 0:
            raise ValueError("a pool must be materialised at a positive budget")
        context = PoolContext(
            question=self.question,
            texts=self.texts,
            token_counts=self.token_counts,
            budget_tokens=budget.max_tokens,
            dataset_id=self.dataset_id,
        )
        costs = REGISTRY.get("token_cost").extract(context)
        return tuple(
            CandidateChunk(
                chunk_id=chunk_id,
                text=text,
                token_count=token_count,
                features={**static, "token_cost": cost},
                question_id=self.question_id,
                dataset_id=self.dataset_id,
            )
            for chunk_id, text, token_count, static, cost in zip(
                self.chunk_ids, self.texts, self.token_counts, self.static_features, costs
            )
        )

    def record_at(self, budget: ContextBudget) -> QuestionRecord:
        """The evaluator's view: the same pool plus the gold set."""
        return QuestionRecord(
            question_id=self.question_id,
            dataset_id=self.dataset_id,
            question=self.question,
            answer=self.answer,
            pool=self.pool_at(budget),
            gold_chunk_ids=self.gold_chunk_ids,
            split=self.split,
        )


def _finish(rows: list[dict[str, str]]) -> CachedPool:
    ordered = sorted(rows, key=lambda row: int(row["pool_index"]))
    if [int(row["pool_index"]) for row in ordered] != list(range(len(ordered))):
        raise ValueError(
            f"question {ordered[0]['question_id']!r} has a gap in its pool_index; "
            "a partially written cache must fail loudly, not select from half a pool"
        )
    return CachedPool(
        question_id=ordered[0]["question_id"],
        split=ordered[0]["split"],
        question=ordered[0]["question"],
        # The cache stores no answer: nothing in items 11 or 12 calls a model, and
        # an unused answer column is one more place a label could leak from.
        answer="",
        chunk_ids=tuple(row["chunk_id"] for row in ordered),
        texts=tuple(row["text"] for row in ordered),
        token_counts=tuple(int(row["token_count"]) for row in ordered),
        static_features=tuple(
            {name: float(row[name]) for name in STATIC_FEATURE_NAMES} for row in ordered
        ),
        gold_chunk_ids=frozenset(
            row["chunk_id"] for row in ordered if int(row["is_gold"]) == 1
        ),
    )


def iter_cached_pools(
    path: str | Path, *, splits: Sequence[str] | None = None
) -> Iterator[CachedPool]:
    """Stream the cache one question at a time, optionally filtered by split.

    Streaming rather than loading: the full HotpotQA cache carries paragraph
    text for 74k chunks, and the runner only ever needs one split at a time.
    """
    if splits is not None:
        unknown = set(splits) - set(VALID_SPLITS)
        if unknown:
            raise ValueError(f"unknown split(s): {sorted(unknown)}")
        wanted = set(splits)
    else:
        wanted = None

    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        current: list[dict[str, str]] = []
        for row in csv.DictReader(handle):
            if wanted is not None and row["split"] not in wanted:
                continue
            if current and row["question_id"] != current[0]["question_id"]:
                yield _finish(current)
                current = []
            current.append(row)
        if current:
            yield _finish(current)


def load_pools(
    path: str | Path, *, splits: Sequence[str] | None = None, limit: int | None = None
) -> tuple[CachedPool, ...]:
    pools: list[CachedPool] = []
    for pool in iter_cached_pools(path, splits=splits):
        if limit is not None and len(pools) >= limit:
            break
        pools.append(pool)
    return tuple(pools)


def answer_free(pool: CachedPool) -> bool:
    """Assertion helper for tests: the cache carries no answer text."""
    return pool.answer == ""


__all__ = [
    "CachedPool",
    "VALID_SPLITS",
    "answer_free",
    "iter_cached_pools",
    "load_pools",
]
