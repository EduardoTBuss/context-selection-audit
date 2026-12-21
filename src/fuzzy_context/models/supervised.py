"""D1/D4 implementations. Estimator defaults are recorded, never tuned.

No scaler or class balancing is inserted: all ten inputs already lie in [0, 1]
and the preregistration fixes the original class distribution.
"""

from collections.abc import Sequence

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from fuzzy_context.schemas import CandidateChunk, ContextBudget
from .features import FEATURE_NAMES, feature_matrix

# D4: raise only the convergence cap, leaving every other sklearn default alone.
LOGISTIC_MAX_ITER = 1000
# D4: the preregistered meaning of shallow boosting.
GBM_MAX_DEPTH = 3
# D1: any equal score yields the pool-order floor; 0.5 is neutral, not a prior fit.
UNTRAINED_SCORE = 0.5


class _SupervisedScorer:
    def fit(self, X: np.ndarray, y: np.ndarray):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES) or len(X) == 0:
            raise ValueError("training requires a non-empty ten-feature matrix")
        if not np.isfinite(X).all() or np.any((X < 0) | (X > 1)):
            raise ValueError("training features must be finite and in [0, 1]")
        if y.shape != (len(X),) or set(np.unique(y)) != {0, 1}:
            raise ValueError("training requires aligned binary labels with both classes")
        self.estimator.fit(X, y)
        return self

    def score_chunks(
        self, pool: Sequence[CandidateChunk], budget: ContextBudget, *, question: str
    ) -> dict[str, float]:
        if not pool:
            return {}
        X = feature_matrix(pool, budget, question=question)
        scores = self.estimator.predict_proba(X)[:, list(self.estimator.classes_).index(1)]
        return {c.chunk_id: float(s) for c, s in zip(pool, scores)}

    def identity(self) -> dict[str, object]:
        return {
            "name": self.name, "estimator": type(self.estimator).__name__,
            "hyperparameters": self.estimator.get_params(deep=False),
            "sklearn_version": sklearn.__version__, "features": list(FEATURE_NAMES),
        }


class LogisticChunkScorer(_SupervisedScorer):
    name = "logistic_n"

    def __init__(self, seed: int):
        self.estimator = LogisticRegression(max_iter=LOGISTIC_MAX_ITER, random_state=seed)


class GbmChunkScorer(_SupervisedScorer):
    name = "gbm_n"

    def __init__(self, seed: int):
        self.estimator = HistGradientBoostingClassifier(max_depth=GBM_MAX_DEPTH, random_state=seed)


class UntrainedConstantScorer:
    """Pool-order floor, explicitly not a fitted model with zero examples."""

    def fit(self, X: np.ndarray, y: np.ndarray):
        raise ValueError("the pool-order floor must never be fitted")

    def score_chunks(
        self, pool: Sequence[CandidateChunk], budget: ContextBudget, *, question: str
    ) -> dict[str, float]:
        return {chunk.chunk_id: UNTRAINED_SCORE for chunk in pool}

    def identity(self) -> dict[str, object]:
        return {
            "name": "pool_order_floor", "hyperparameters": {"score": UNTRAINED_SCORE},
            "sklearn_version": sklearn.__version__, "fitted": False,
        }
