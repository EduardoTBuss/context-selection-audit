"""Regression checks for query leakage and invalid B-null cohort formation."""

from dataclasses import replace

import pytest

from fuzzy_context.evaluation.protocol import (
    ClosedBookRecord, EvaluationIdentity, QueryKey, QuerySplitRecord,
    closed_book_error_queries, validate_query_splits,
)


Q1 = QueryKey("hotpotqa", "frozen-revision", "q1")
Q2 = QueryKey("hotpotqa", "frozen-revision", "q2")
IDENTITY = EvaluationIdentity("model-snapshot", "a" * 64, "b" * 64, "em-v1")


def test_chunks_group_together_and_revision_cannot_bypass_split():
    rows = [QuerySplitRecord(Q1, "train"), QuerySplitRecord(Q1, "train"),
            QuerySplitRecord(Q2, "test")]
    assert len(validate_query_splits(rows)) == 2
    for leaked in (Q1, replace(Q1, dataset_revision="new-revision")):
        with pytest.raises(ValueError, match="crosses splits"):
            validate_query_splits(rows + [QuerySplitRecord(leaked, "test")])


def test_bnull_cohort_contains_only_valid_incorrect_answers():
    records = [ClosedBookRecord(Q1, IDENTITY, "ok", False),
               ClosedBookRecord(Q2, IDENTITY, "ok", True)]
    assert closed_book_error_queries([Q1, Q2], records, IDENTITY) == frozenset({Q1})
    assert closed_book_error_queries([Q2, Q1], reversed(records), IDENTITY) == frozenset({Q1})
    assert closed_book_error_queries([Q2], [records[1]], IDENTITY) == frozenset()


@pytest.mark.parametrize("scenario", ["missing", "extra", "duplicate", "model", "prompt", "decoding", "scorer", "error"])
def test_bnull_fails_closed(scenario):
    records = [ClosedBookRecord(Q1, IDENTITY, "ok", False)]
    if scenario == "missing":
        records = []
    elif scenario == "extra":
        records.append(ClosedBookRecord(Q2, IDENTITY, "ok", True))
    elif scenario == "duplicate":
        records *= 2
    elif scenario == "error":
        records = [ClosedBookRecord(Q1, IDENTITY, "error", None)]
    else:
        changes = {"model": {"model_snapshot": "other"},
                   "prompt": {"prompt_sha256": "c" * 64},
                   "decoding": {"decoding_sha256": "d" * 64},
                   "scorer": {"scorer_version": "other"}}
        records = [replace(records[0], identity=replace(IDENTITY, **changes[scenario]))]
    with pytest.raises(ValueError):
        closed_book_error_queries([Q1], records, IDENTITY)


def test_execution_errors_and_context_cannot_be_disguised_as_bnull():
    with pytest.raises(ValueError):
        ClosedBookRecord(Q1, IDENTITY, "error", False)
    with pytest.raises(ValueError):
        ClosedBookRecord(Q1, IDENTITY, "ok", False, context_tokens=1)
    with pytest.raises(ValueError):
        closed_book_error_queries([Q1, Q1], [], IDENTITY)
    with pytest.raises(ValueError):
        validate_query_splits([])


@pytest.mark.parametrize("changes", [{"dataset_id": "musique"}, {"dataset_revision": "other"}])
def test_bnull_cannot_reuse_other_dataset_or_revision(changes):
    record = ClosedBookRecord(replace(Q1, **changes), IDENTITY, "ok", False)
    with pytest.raises(ValueError, match="coverage"):
        closed_book_error_queries([Q1], [record], IDENTITY)


@pytest.mark.parametrize("correct", [0, 1, "false", None])
def test_bnull_correctness_is_strict_boolean(correct):
    with pytest.raises(ValueError, match="boolean"):
        ClosedBookRecord(Q1, IDENTITY, "ok", correct)
