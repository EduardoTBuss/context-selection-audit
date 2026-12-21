"""Inference accepts candidates only; labels enter exclusively through fit."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from fuzzy_context.schemas import CandidateChunk, ContextBudget


class ChunkScorer(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "ChunkScorer": ...

    def score_chunks(
        self, pool: Sequence[CandidateChunk], budget: ContextBudget, *, question: str
    ) -> dict[str, float]: ...

    def identity(self) -> dict[str, object]: ...
