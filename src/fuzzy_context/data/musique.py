"""MuSiQue-Ans adapter for transfer evaluation without retuning.

Granularity: PARAGRAPH. MuSiQue supplies the support label at paragraph level,
which is the common denominator chosen for transfer from HotpotQA. This adapter
only converts the source rows into ``QuestionRecord`` values: it does not fit,
calibrate or otherwise change any project parameter on MuSiQue.

The gold support label is attached to ``QuestionRecord.gold_chunk_ids`` only,
after feature extraction and chunk construction. ``CandidateChunk`` and
``PoolContext`` therefore remain inference-only objects.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence

from ..features import CORE5, PoolContext, REGISTRY
from ..schemas import CandidateChunk
from .records import QuestionRecord

DATASET_ID = "musique"
_TITLE_SEPARATOR = ": "
_SPLIT_NAMES = {"validation": "dev"}


def paragraph_text(title: str, paragraph_text: str) -> str:
    """The candidate string of one paragraph. THE single formula (item 13, F4a).

    Public because the item-13 loader (``data.musique_source``) and the
    feature-cache builder must produce the exact string the pool carries; they
    import it, they do not mirror it.
    """
    return f"{title}{_TITLE_SEPARATOR}{paragraph_text.strip()}"


def question_id(row: Mapping[str, object]) -> str:
    """The project-wide identity of one source row. Reads ``id`` and nothing else."""
    return f"{DATASET_ID}:{row['id']}"


def paragraph_texts(row: Mapping[str, object]) -> list[str]:
    """The candidate strings of one row, in pool order.

    Reads ``title`` and ``paragraph_text`` only - never ``is_supporting``.
    """
    return [
        paragraph_text(str(paragraph["title"]), str(paragraph["paragraph_text"]))
        for paragraph in row["paragraphs"]  # type: ignore[union-attr]
    ]


def _record_split(source_split: str) -> str:
    """Map HuggingFace split names to the closed ``QuestionRecord`` vocabulary."""
    return _SPLIT_NAMES.get(source_split, source_split)


def build_record(
    row: dict,
    *,
    split: str,
    count_tokens: Callable[[str], int],
    budget_tokens: int,
    feature_names: Sequence[str] = CORE5.names,
    extras: Mapping[str, object] | None = None,
) -> QuestionRecord:
    """Convert one ``dgslibisey/MuSiQue`` MuSiQue-Ans row.

    The source schema used here is paragraph-oriented: every item in
    ``row["paragraphs"]`` carries ``title``, ``paragraph_text`` and
    ``is_supporting``. ``extras`` has the same inference-only role as in the
    HotpotQA adapter, including the optional dense-score vector for feature 7.
    """
    paragraphs = list(row["paragraphs"])
    texts = paragraph_texts(row)
    token_counts = [count_tokens(text) for text in texts]

    # Features first, gold set afterwards: nothing below may consult
    # is_supporting. PoolContext structurally has no gold field, so an extractor
    # cannot read the paragraph support label or the answer.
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
        chunk.chunk_id
        for chunk, paragraph in zip(pool, paragraphs)
        if bool(paragraph["is_supporting"])
    )

    return QuestionRecord(
        question_id=qid,
        dataset_id=DATASET_ID,
        question=row["question"],
        answer=row["answer"],
        pool=pool,
        gold_chunk_ids=gold_ids,
        split=_record_split(split),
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
    """Stream records and skip questions with no supporting paragraph."""
    produced = 0
    for row in rows:
        if limit is not None and produced >= limit:
            return
        record = build_record(
            row,
            split=split,
            count_tokens=count_tokens,
            budget_tokens=budget_tokens,
            feature_names=feature_names,
            extras=None if extras_for is None else extras_for(row),
        )
        if not record.gold_chunk_ids:
            continue
        produced += 1
        yield record
