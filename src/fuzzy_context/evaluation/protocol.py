"""Fail-closed checks for frozen query splits and closed-book evaluation.

Gold-derived correctness belongs here, outside the selector's input schemas.
These checks validate supplied identities; dataset adapters must resolve aliases
and duplicates before constructing a QueryKey.
"""

from dataclasses import dataclass
from typing import Iterable, Literal


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True, order=True)
class QueryKey:
    dataset_id: str
    dataset_revision: str
    question_id: str

    def __post_init__(self) -> None:
        for name in ("dataset_id", "dataset_revision", "question_id"):
            _nonempty(getattr(self, name), name)


@dataclass(frozen=True)
class QuerySplitRecord:
    query: QueryKey
    split: Literal["train", "validation", "test"]

    def __post_init__(self) -> None:
        if not isinstance(self.query, QueryKey):
            raise ValueError("query must be a QueryKey")
        if self.split not in ("train", "validation", "test"):
            raise ValueError("invalid split")


def validate_query_splits(records: Iterable[QuerySplitRecord]) -> dict[QueryKey, str]:
    """Accept repeated chunk rows only within one split per canonical query.

    A revision change must not let the same dataset/question cross splits.
    Cross-dataset copies require adapter-provided canonical alias resolution.
    """
    assignments: dict[QueryKey, str] = {}
    canonical: dict[tuple[str, str], str] = {}
    for record in records:
        if not isinstance(record, QuerySplitRecord):
            raise ValueError("records must contain QuerySplitRecord values")
        identity = (record.query.dataset_id, record.query.question_id)
        if identity in canonical and canonical[identity] != record.split:
            raise ValueError(f"query crosses splits: {identity}")
        canonical[identity] = record.split
        assignments[record.query] = record.split
    if not assignments:
        raise ValueError("split manifest is empty")
    return assignments


@dataclass(frozen=True)
class EvaluationIdentity:
    """Hashes identify frozen artifacts; prompt hash covers the template."""

    model_snapshot: str
    prompt_sha256: str
    decoding_sha256: str
    scorer_version: str

    def __post_init__(self) -> None:
        for name in ("model_snapshot", "scorer_version"):
            _nonempty(getattr(self, name), name)
        for name in ("prompt_sha256", "decoding_sha256"):
            value = getattr(self, name)
            if (not isinstance(value, str) or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")


@dataclass(frozen=True)
class ClosedBookRecord:
    query: QueryKey
    identity: EvaluationIdentity
    status: Literal["ok", "error"]
    correct: bool | None
    context_tokens: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.query, QueryKey) or not isinstance(self.identity, EvaluationIdentity):
            raise ValueError("invalid closed-book identity")
        if type(self.context_tokens) is not int or self.context_tokens != 0:
            raise ValueError("closed-book requires exactly zero context tokens")
        if self.status == "ok":
            if type(self.correct) is not bool:
                raise ValueError("successful record requires boolean correctness")
        elif self.status == "error":
            if self.correct is not None:
                raise ValueError("execution failure cannot count as an incorrect answer")
        else:
            raise ValueError("invalid execution status")


def closed_book_error_queries(
    expected_queries: Iterable[QueryKey],
    records: Iterable[ClosedBookRecord],
    identity: EvaluationIdentity,
) -> frozenset[QueryKey]:
    """Return the primary cohort only with complete, unique, successful B-null.

    Call separately for each frozen model configuration. This cohort is a
    conditional evaluation population, not proof that memorization is absent.
    Provider failures must be resolved or handled by a separately preregistered
    missingness policy; this helper will not silently drop them.
    """
    expected = list(expected_queries)
    if not isinstance(identity, EvaluationIdentity):
        raise ValueError("identity must be an EvaluationIdentity")
    if any(not isinstance(query, QueryKey) for query in expected):
        raise ValueError("expected queries must be QueryKey values")
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("expected queries must be nonempty and unique")
    observed: dict[QueryKey, ClosedBookRecord] = {}
    for record in records:
        if not isinstance(record, ClosedBookRecord):
            raise ValueError("records must contain ClosedBookRecord values")
        if record.query in observed:
            raise ValueError("duplicate closed-book query")
        if record.identity != identity:
            raise ValueError("closed-book model/prompt/decoding/scorer mismatch")
        if record.status != "ok":
            raise ValueError("unresolved closed-book execution failure")
        observed[record.query] = record
    if set(observed) != set(expected):
        raise ValueError("closed-book coverage does not match evaluation queries")
    return frozenset(query for query, record in observed.items() if record.correct is False)
