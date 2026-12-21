"""One split of cached pools, realised at ONE budget, as a stacked feature matrix.

Moved verbatim from ``scripts/run_data_efficiency.py`` (Item 11) so that the
Item-11 runner and the Item-13 transfer pipeline share a single ``BudgetView``.
Behaviour is frozen: the Item-11 curve was produced by exactly this code, and
the Item-13 golden refit gate (``scripts/verify_transfer_refit.py``) checks
that it still reproduces that curve.

The gold set lives HERE, beside the evaluator, and never inside a
``CandidateChunk``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fuzzy_context.experiments.feature_cache import CachedPool
from fuzzy_context.models.features import FEATURE_NAMES
from fuzzy_context.schemas import CandidateChunk, ContextBudget


class BudgetView:
    """Every pool of one split, realised at ONE budget, plus its feature matrix.

    Built once per budget and reused by all 77 cells. The stacked matrix exists
    so a supervised arm predicts for 37k chunks in one call instead of 3.7k
    calls; the per-question slices point back into it, so there is exactly one
    copy of the numbers.
    """

    def __init__(self, pools: Sequence[CachedPool], budget: ContextBudget) -> None:
        self.budget = budget
        self.question_ids: list[str] = []
        self.pools: list[tuple[CandidateChunk, ...]] = []
        self.gold: list[frozenset[str]] = []
        rows: list[list[float]] = []
        self.slices: list[tuple[int, int]] = []
        for cached in pools:
            pool = cached.pool_at(budget)
            start = len(rows)
            rows.extend([chunk.feature(name) for name in FEATURE_NAMES] for chunk in pool)
            self.slices.append((start, len(rows)))
            self.question_ids.append(cached.question_id)
            self.pools.append(pool)
            # Gold stays HERE, beside the evaluator, never inside a chunk.
            self.gold.append(cached.gold_chunk_ids)
        self.matrix = np.asarray(rows, dtype=float).reshape((-1, len(FEATURE_NAMES)))

    def __len__(self) -> int:
        return len(self.pools)

    def labels(self) -> np.ndarray:
        """Per-chunk binary gold labels, in the same order as ``matrix``."""
        out = np.zeros(len(self.matrix), dtype=int)
        for (start, stop), pool, gold in zip(self.slices, self.pools, self.gold):
            for offset, chunk in enumerate(pool):
                out[start + offset] = int(chunk.chunk_id in gold)
        return out

    def subset(self, question_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The (X, y) of a named subset of questions - the annotation budget."""
        wanted = set(question_ids)
        labels = self.labels()
        keep: list[int] = []
        for (start, stop), question_id in zip(self.slices, self.question_ids):
            if question_id in wanted:
                keep.extend(range(start, stop))
        index = np.asarray(keep, dtype=int)
        return self.matrix[index], labels[index]


__all__ = ["BudgetView"]
