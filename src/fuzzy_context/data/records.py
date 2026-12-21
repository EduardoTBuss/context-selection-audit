"""Dataset-side records.

The gold label lives HERE, never inside ``CandidateChunk``. ``schemas.py``
deliberately has no gold field so that a selector cannot read the answer key
through its input. Everything a selector may see is a ``CandidateChunk``;
everything only the evaluator may see is a ``QuestionRecord`` field.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..schemas import CandidateChunk


@dataclass(frozen=True, slots=True)
class QuestionRecord:
    """One question, its candidate pool and its evaluation-only ground truth."""

    question_id: str
    dataset_id: str
    question: str
    answer: str
    pool: tuple[CandidateChunk, ...]
    gold_chunk_ids: frozenset[str]
    split: str
    # Sentence-level supporting facts, kept even when chunks are paragraphs, so
    # the granularity decision (section 42.1) stays reversible without redownload.
    supporting_sentences: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.pool:
            raise ValueError("pool must not be empty")
        ids = tuple(chunk.chunk_id for chunk in self.pool)
        if len(ids) != len(set(ids)):
            raise ValueError("pool chunk ids must be unique")
        if any(chunk.question_id != self.question_id for chunk in self.pool):
            raise ValueError("every chunk must belong to this question")
        if any(chunk.dataset_id != self.dataset_id for chunk in self.pool):
            raise ValueError("every chunk must belong to this dataset")
        unknown = set(self.gold_chunk_ids) - set(ids)
        if unknown:
            raise ValueError(f"gold ids not present in the pool: {sorted(unknown)}")
        if self.split not in {"train", "dev", "test"}:
            raise ValueError("split must be train, dev or test")

    @property
    def n_gold(self) -> int:
        return len(self.gold_chunk_ids)

    @property
    def total_tokens(self) -> int:
        """Cost of feeding the whole pool — the ``full context`` upper bound."""
        return sum(chunk.token_count for chunk in self.pool)

    @property
    def gold_tokens(self) -> int:
        """Cost of the oracle context — the lower bound a selector can reach."""
        return sum(c.token_count for c in self.pool if c.chunk_id in self.gold_chunk_ids)

    def is_gold(self, chunk_id: str) -> bool:
        return chunk_id in self.gold_chunk_ids
