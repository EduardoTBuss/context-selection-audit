"""HotpotQA (distractor) adapter.

Granularity: PARAGRAPH. HotpotQA annotates ``supporting_facts`` per sentence,
but MuSiQue annotates per paragraph, and section 32 requires transfer without
retuning, so the paragraph is the common denominator. The sentence-level facts
are not thrown away - they ride along in ``QuestionRecord.supporting_sentences``
so the decision in section 42.1 can be revisited without redownloading.

A paragraph is gold when at least one of its sentences is a supporting fact.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence

from ..features import CORE5, PoolContext, REGISTRY
from ..schemas import CandidateChunk
from .records import QuestionRecord

DATASET_ID = "hotpotqa"


class GoldNotInPool(ValueError):
    """The row's supporting paragraphs are not among its candidates.

    A real and expected condition in HotpotQA, and the only one this adapter may
    skip. It is a named exception precisely so that skipping it cannot also skip
    a genuine bug: a broken feature vector must reach the caller.
    """
_TITLE_SEPARATOR = ": "


def _paragraph_text(title: str, sentences: list[str]) -> str:
    return f"{title}{_TITLE_SEPARATOR}{''.join(sentences).strip()}"


def question_id(row: Mapping[str, object]) -> str:
    """The project-wide identity of one source row. Reads ``id`` and nothing else."""
    return f"{DATASET_ID}:{row['id']}"


def paragraph_texts(row: Mapping[str, object]) -> list[str]:
    """The candidate strings of one row, in pool order.

    Public so that the feature-cache builder feeds the dense encoder the SAME
    string the pool carries, by import rather than by a mirrored copy. Reads
    ``context`` only: titles and sentences, never ``supporting_facts``.
    """
    context = row["context"]
    titles: list[str] = list(context["title"])  # type: ignore[index]
    sentence_lists: list[list[str]] = [list(item) for item in context["sentences"]]  # type: ignore[index]
    return [_paragraph_text(t, s) for t, s in zip(titles, sentence_lists)]


def build_record(
    row: dict,
    *,
    split: str,
    count_tokens: Callable[[str], int],
    budget_tokens: int,
    feature_names: Sequence[str] = CORE5.names,
    extras: Mapping[str, object] | None = None,
) -> QuestionRecord:
    """Convert one HuggingFace ``hotpotqa/hotpot_qa`` distractor row.

    ``feature_names`` selects WHICH declared features the pool carries. The
    adapter no longer hard-codes five signals, so the same adapter serves the
    5-, 7-, 10- and 15-feature runs of the dimensionality axis.

    ``extras`` carries the precomputed signals a feature cannot derive from the
    text alone - today only the dense retrieval scores of feature 7. It is a
    per-question mapping in POOL ORDER and it is passed straight through to
    ``PoolContext``, which is the only place an extractor can read it. A feature
    that needs an extra the caller did not supply raises by name instead of
    degrading silently.
    """
    titles: list[str] = list(row["context"]["title"])

    supporting = row["supporting_facts"]
    gold_titles = set(supporting["title"])
    supporting_sentences = tuple(
        (title, int(index))
        for title, index in zip(supporting["title"], supporting["sent_id"])
    )

    texts = paragraph_texts(row)
    token_counts = [count_tokens(text) for text in texts]

    # Features first, gold set afterwards: nothing below may consult gold_titles.
    # PoolContext structurally has no gold field, so an extractor cannot read it.
    context = PoolContext(
        question=row["question"],
        texts=tuple(texts),
        token_counts=tuple(token_counts),
        budget_tokens=budget_tokens,
        dataset_id=DATASET_ID,
        extras=dict(extras or {}),
    )
    feature_rows = REGISTRY.extract_pool(tuple(feature_names), context)

    qid = question_id(row)
    pool = tuple(
        CandidateChunk(
            chunk_id=f"{qid}#{index:02d}",
            text=text,
            token_count=token_counts[index],
            features=feature_rows[index],
            question_id=qid,
            dataset_id=DATASET_ID,
        )
        for index, text in enumerate(texts)
    )

    gold_ids = frozenset(
        chunk.chunk_id for chunk, title in zip(pool, titles) if title in gold_titles
    )

    return QuestionRecord(
        question_id=qid,
        dataset_id=DATASET_ID,
        question=row["question"],
        answer=row["answer"],
        pool=pool,
        gold_chunk_ids=gold_ids,
        split=split,
        supporting_sentences=supporting_sentences,
    )


def build_records(
    rows,
    *,
    split: str,
    count_tokens: Callable[[str], int],
    budget_tokens: int,
    limit: int | None = None,
    feature_names: Sequence[str] = CORE5.names,
    extras_for: Callable[[dict], Mapping[str, object]] | None = None,
) -> Iterator[QuestionRecord]:
    """Stream records, skipping rows whose gold paragraphs are not in the pool.

    Such rows exist in HotpotQA and a silent drop would bias the pool
    statistics, so the caller is expected to count what it consumed.
    """
    produced = 0
    for row in rows:
        if limit is not None and produced >= limit:
            return
        try:
            record = build_record(
                row,
                split=split,
                count_tokens=count_tokens,
                budget_tokens=budget_tokens,
                feature_names=feature_names,
                extras=None if extras_for is None else extras_for(row),
            )
        except GoldNotInPool:
            # The ONLY reason to skip a row. A bare `except ValueError` also
            # swallowed the error a malformed extras vector raises, so a bad
            # dense input made this generator yield ZERO records in silence -
            # exactly the silent degradation feature 7 exists to prevent, moved
            # one layer up. Every other ValueError now propagates.
            continue
        if not record.gold_chunk_ids:
            continue
        produced += 1
        yield record
