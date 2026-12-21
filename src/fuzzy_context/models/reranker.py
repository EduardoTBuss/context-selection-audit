"""Eleven-column supervised arm for the preregistered Item 12 experiment.

The historical Item 11 feature vector remains untouched.  This module extends
it explicitly with the cross-encoder probability and freezes the selected
Item 11 winner: a depth-three histogram GBM, one fit per token budget, seed 11.
No fuzzy controller imports or consumes this vector.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from fuzzy_context.schemas import CandidateChunk, ContextBudget

from .features import FEATURE_NAMES, pool_at_budget as item11_pool_at_budget
from .supervised import GBM_MAX_DEPTH

ITEM12_FEATURE_NAMES = FEATURE_NAMES + ("cross_encoder",)
ITEM12_SEED = 11


def item12_pool_at_budget(
    pool: Sequence[CandidateChunk], budget: ContextBudget, *, question: str
) -> tuple[CandidateChunk, ...]:
    """Recompute only token cost and preserve all eleven declared columns."""
    projected_item11 = item11_pool_at_budget(pool, budget, question=question)
    return tuple(
        replace(
            projected,
            features={
                **dict(projected.features),
                "cross_encoder": original.feature("cross_encoder"),
            },
        )
        for original, projected in zip(pool, projected_item11, strict=True)
    )


def item12_feature_matrix(
    pool: Sequence[CandidateChunk], budget: ContextBudget, *, question: str
) -> np.ndarray:
    """Build the fixed eleven-column matrix in preregistered column order."""
    projected = item12_pool_at_budget(pool, budget, question=question)
    return np.asarray(
        [[chunk.feature(name) for name in ITEM12_FEATURE_NAMES] for chunk in projected],
        dtype=float,
    ).reshape((-1, len(ITEM12_FEATURE_NAMES)))


class Item12GbmChunkScorer:
    """Frozen ``reranker_plus_supervised`` scorer."""

    name = "reranker_plus_supervised"

    def __init__(self, seed: int = ITEM12_SEED) -> None:
        if seed != ITEM12_SEED:
            raise ValueError("Item 12 preregisters random_state=11")
        self.estimator = HistGradientBoostingClassifier(
            max_depth=GBM_MAX_DEPTH, random_state=ITEM12_SEED
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Item12GbmChunkScorer":
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or X.shape[1] != len(ITEM12_FEATURE_NAMES) or len(X) == 0:
            raise ValueError("training requires a non-empty eleven-feature matrix")
        if not np.isfinite(X).all() or np.any((X < 0) | (X > 1)):
            raise ValueError("training features must be finite and in [0, 1]")
        if y.shape != (len(X),) or set(np.unique(y)) != {0, 1}:
            raise ValueError("training requires aligned binary labels with both classes")
        self.estimator.fit(X, y)
        return self

    def score_chunks(
        self,
        pool: Sequence[CandidateChunk],
        budget: ContextBudget,
        *,
        question: str,
    ) -> dict[str, float]:
        if not pool:
            return {}
        X = item12_feature_matrix(pool, budget, question=question)
        positive = list(self.estimator.classes_).index(1)
        probabilities = self.estimator.predict_proba(X)[:, positive]
        return {
            chunk.chunk_id: float(score)
            for chunk, score in zip(pool, probabilities, strict=True)
        }

    def identity(self) -> dict[str, object]:
        return {
            "name": self.name,
            "estimator": type(self.estimator).__name__,
            "hyperparameters": self.estimator.get_params(deep=False),
            "sklearn_version": sklearn.__version__,
            "features": list(ITEM12_FEATURE_NAMES),
        }


# Short aliases keep the separate Item 12 module pleasant to consume while the
# item-prefixed names make accidental substitution into Item 11 difficult.
feature_matrix = item12_feature_matrix
pool_at_budget = item12_pool_at_budget

__all__ = [
    "ITEM12_FEATURE_NAMES",
    "ITEM12_SEED",
    "Item12GbmChunkScorer",
    "feature_matrix",
    "item12_feature_matrix",
    "item12_pool_at_budget",
    "pool_at_budget",
]
