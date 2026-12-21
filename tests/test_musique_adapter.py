"""Offline contract tests for the MuSiQue-Ans paragraph adapter."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

import pytest

from fuzzy_context.data.musique import DATASET_ID, build_record, build_records
from fuzzy_context.features import REGISTRY
from fuzzy_context.schemas import CandidateChunk


def word_tokens(text: str) -> int:
    return len(text.split())


def musique_row(
    *,
    row_id: str = "2hop__synthetic_0001",
    supporting_indices: Sequence[int] = (2, 13),
    n_paragraphs: int = 20,
) -> dict:
    """A synthetic row with the declared ``dgslibisey/MuSiQue`` field shape."""
    return {
        "id": row_id,
        "question": "Who named the particle described by the helium paragraph?",
        "answer": "Ernest Rutherford",
        "paragraphs": [
            {
                "idx": index,
                "title": f"Document {index:02d}",
                "paragraph_text": (
                    f"Document {index} discusses particle evidence and bridge topic "
                    f"number {index}."
                ),
                "is_supporting": index in supporting_indices,
            }
            for index in range(n_paragraphs)
        ],
    }


def build_synthetic(
    *,
    feature_names: Sequence[str] | None = None,
    extras: Mapping[str, object] | None = None,
    split: str = "train",
    **row_kwargs: object,
):
    kwargs: dict = {}
    if feature_names is not None:
        kwargs["feature_names"] = tuple(feature_names)
    if extras is not None:
        kwargs["extras"] = dict(extras)
    return build_record(
        musique_row(**row_kwargs),
        split=split,
        count_tokens=word_tokens,
        budget_tokens=2048,
        **kwargs,
    )


def test_builds_twenty_paragraph_pool_and_paragraph_gold() -> None:
    record = build_synthetic()

    assert record.question_id == "musique:2hop__synthetic_0001"
    assert record.dataset_id == DATASET_ID
    assert len(record.pool) == 20
    assert record.gold_chunk_ids == frozenset(
        {"musique:2hop__synthetic_0001#02", "musique:2hop__synthetic_0001#13"}
    )
    assert record.pool[0].text.startswith("Document 00: Document 0 discusses")


def test_gold_never_reaches_candidate_chunk() -> None:
    fields = {field.name for field in dataclasses.fields(CandidateChunk)}
    assert "is_supporting" not in fields
    assert "gold_chunk_ids" not in fields
    assert "answer" not in fields

    without_gold = build_synthetic(supporting_indices=())
    with_gold = build_synthetic(supporting_indices=(0, 19))
    assert without_gold.gold_chunk_ids == frozenset()
    assert with_gold.gold_chunk_ids
    assert [dict(chunk.features) for chunk in without_gold.pool] == [
        dict(chunk.features) for chunk in with_gold.pool
    ]


def test_reliability_and_recency_are_declared_constants_on_musique() -> None:
    record = build_synthetic()
    assert all(chunk.reliability == 0.5 for chunk in record.pool)
    assert all(chunk.recency == 0.5 for chunk in record.pool)


@pytest.mark.parametrize("width", [5, 7, 10])
def test_variable_width_feature_sets(width: int) -> None:
    feature_names = REGISTRY.names()[:width]
    extras = {"dense_score": [float(index) for index in range(20)]}
    record = build_synthetic(feature_names=feature_names, extras=extras)

    assert len(record.pool) == 20
    assert all(tuple(chunk.features) == feature_names for chunk in record.pool)


def test_row_without_supporting_paragraph_is_skipped() -> None:
    rows = [
        musique_row(row_id="drop", supporting_indices=()),
        musique_row(row_id="keep", supporting_indices=(4,)),
    ]
    records = list(
        build_records(
            rows,
            split="train",
            count_tokens=word_tokens,
            budget_tokens=2048,
        )
    )
    assert [record.question_id for record in records] == ["musique:keep"]


def test_huggingface_validation_split_maps_to_dev() -> None:
    record = build_synthetic(split="validation")
    assert record.split == "dev"


def test_limit_counts_produced_records_not_source_rows() -> None:
    rows = [
        musique_row(row_id="drop", supporting_indices=()),
        musique_row(row_id="first", supporting_indices=(1,)),
        musique_row(row_id="second", supporting_indices=(2,)),
    ]
    records = list(
        build_records(
            rows,
            split="validation",
            count_tokens=word_tokens,
            budget_tokens=2048,
            limit=1,
        )
    )
    assert [record.question_id for record in records] == ["musique:first"]
    assert records[0].split == "dev"
