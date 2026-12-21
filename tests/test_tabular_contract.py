"""The ANFIS handoff table must hold the vector the selector really reads.

Invariant G - a regression test for the defect this refactor repaired. The old
export normalised ``token_cost`` by the CONSTRUCTION budget only (2048), while
the selector recomputes it from the RUNTIME budget. The measured damage on the
earlier 492-row export: agreement with budget 2048 in 492/492 rows and with
256/512/1024 in 0/492. An ANFIS trained on that table would have learned from a
vector the P1 rules never see.

The pin below is exact: every exported row's ``token_cost`` must equal
``selectors._common.normalized_token_cost(chunk, ContextBudget(row budget))``
to 1e-12. Reintroducing the bug turns this file red.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from conftest import make_record
from fuzzy_context.data import tabular
from fuzzy_context.data.tabular import (
    DEFAULT_BUDGETS,
    columns,
    describe_table,
    to_rows,
    write_csv,
)
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors._common import normalized_token_cost

# The record is built at 2048 on purpose: it is the budget the buggy export
# baked in, so a static token_cost would disagree with every other rung.
CONSTRUCTION_BUDGET = 2048
BUDGETS = (256, 512, 1024, 2048)


@pytest.fixture
def exported(record):
    return record, list(to_rows([record], budgets=BUDGETS))


# --------------------------------------------------------------------------
# G. The pin: table value == what the selector computes at that budget
# --------------------------------------------------------------------------


def test_every_row_token_cost_equals_what_the_selector_recomputes(exported) -> None:
    record, rows = exported
    by_id = {chunk.chunk_id: chunk for chunk in record.pool}
    assert rows

    mismatches = []
    for row in rows:
        chunk = by_id[row["chunk_id"]]
        expected = normalized_token_cost(chunk, ContextBudget(max_tokens=row["budget_tokens"]))
        if abs(row["token_cost"] - expected) > 1e-12:
            mismatches.append((row["chunk_id"], row["budget_tokens"], row["token_cost"], expected))
    assert not mismatches, f"{len(mismatches)}/{len(rows)} rows disagree with the selector"


def test_the_pin_is_not_vacuous_the_cost_really_moves_with_the_budget(exported) -> None:
    _, rows = exported
    first_chunk = rows[0]["chunk_id"]
    per_budget = {
        row["budget_tokens"]: row["token_cost"] for row in rows if row["chunk_id"] == first_chunk
    }
    assert sorted(per_budget) == sorted(BUDGETS)
    assert len(set(per_budget.values())) == len(BUDGETS)
    # Halving the budget doubles the share, until the clip at 1.0 bites.
    assert per_budget[256] == pytest.approx(2 * per_budget[512], rel=1e-12)
    assert per_budget[512] == pytest.approx(2 * per_budget[1024], rel=1e-12)


def test_a_static_export_at_the_construction_budget_would_fail_this_test(exported) -> None:
    """The shape of the old bug, stated so the regression cannot be argued away."""
    record, rows = exported
    static = {  # what the pre-refactor exporter wrote: one value per chunk
        chunk.chunk_id: normalized_token_cost(
            chunk, ContextBudget(max_tokens=CONSTRUCTION_BUDGET)
        )
        for chunk in record.pool
    }
    agree = sum(
        1
        for row in rows
        if abs(static[row["chunk_id"]] - row["token_cost"]) <= 1e-12
    )
    per_budget = len(record.pool)
    # It matches only the rung it was built for - 1 budget out of 4.
    assert agree == per_budget
    assert agree != len(rows)


def test_a_saturated_chunk_is_clipped_to_one_and_still_agrees() -> None:
    record = make_record(budget_tokens=CONSTRUCTION_BUDGET)
    rows = [row for row in to_rows([record], budgets=(4,)) if row["budget_tokens"] == 4]
    by_id = {chunk.chunk_id: chunk for chunk in record.pool}
    assert rows
    assert all(row["token_cost"] == 1.0 for row in rows)
    for row in rows:
        assert row["token_cost"] == normalized_token_cost(
            by_id[row["chunk_id"]], ContextBudget(max_tokens=4)
        )


# --------------------------------------------------------------------------
# G. Shape of the table
# --------------------------------------------------------------------------


def test_row_count_is_chunks_times_budgets(exported) -> None:
    record, rows = exported
    assert len(rows) == len(record.pool) * len(BUDGETS)
    assert len(set((row["chunk_id"], row["budget_tokens"]) for row in rows)) == len(rows)


@pytest.mark.parametrize("budgets", [(256,), (256, 512), DEFAULT_BUDGETS, (1, 2, 3, 4, 5)])
def test_row_count_holds_for_any_budget_grid(record, budgets) -> None:
    rows = list(to_rows([record], budgets=budgets))
    assert len(rows) == len(record.pool) * len(budgets)


def test_budget_independent_features_do_not_move_between_budgets(exported) -> None:
    _, rows = exported
    by_chunk: dict[str, list[dict]] = {}
    for row in rows:
        by_chunk.setdefault(row["chunk_id"], []).append(row)
    for chunk_rows in by_chunk.values():
        for name in ("relevance", "redundancy", "reliability", "recency"):
            assert len({row[name] for row in chunk_rows}) == 1
        assert len({row["token_count"] for row in chunk_rows}) == 1
        assert len({row["is_gold"] for row in chunk_rows}) == 1


@pytest.mark.parametrize(
    "subset",
    [
        ("relevance",),
        ("relevance", "token_cost"),
        ("token_cost", "relevance", "redundancy"),
        ("relevance", "redundancy", "token_cost", "reliability", "recency"),
    ],
)
def test_columns_reflect_exactly_the_requested_subset(record, subset) -> None:
    assert columns(subset) == (
        "dataset_id", "split", "question_id", "chunk_id", "budget_tokens",
        *subset,
        "token_count", "is_gold",
    )
    rows = list(to_rows([record], feature_names=subset, budgets=(256, 512)))
    assert rows
    for row in rows:
        assert tuple(row) == columns(subset)
        assert set(row) - set(columns(subset)) == set()


def test_a_subset_without_the_budget_dependent_feature_still_emits_one_row_per_budget(
    record,
) -> None:
    rows = list(to_rows([record], feature_names=("relevance",), budgets=(256, 512)))
    assert len(rows) == len(record.pool) * 2
    assert {row["budget_tokens"] for row in rows} == {256, 512}


def test_the_label_column_comes_from_the_record_and_is_binary(exported) -> None:
    record, rows = exported
    for row in rows:
        assert row["is_gold"] in (0, 1)
        assert row["is_gold"] == int(record.is_gold(row["chunk_id"]))
    assert sum(row["is_gold"] for row in rows) == record.n_gold * len(BUDGETS)


def test_identity_columns_group_by_question_so_a_split_filter_cannot_leak(exported) -> None:
    record, rows = exported
    assert {row["question_id"] for row in rows} == {record.question_id}
    assert {row["split"] for row in rows} == {"train"}
    assert {row["dataset_id"] for row in rows} == {"hotpotqa"}


# --------------------------------------------------------------------------
# G. Bad input is refused instead of producing a half-valid table
# --------------------------------------------------------------------------


def test_empty_feature_subset_and_empty_budget_grid_are_refused(record) -> None:
    with pytest.raises(ValueError, match="feature_names must not be empty"):
        list(to_rows([record], feature_names=()))
    with pytest.raises(ValueError, match="budgets must not be empty"):
        list(to_rows([record], budgets=()))


def test_unregistered_feature_is_refused_before_any_row_is_emitted(record) -> None:
    with pytest.raises(KeyError, match="unregistered features requested"):
        list(to_rows([record], feature_names=("relevance", "length")))


@pytest.mark.parametrize("budget", [0, -1])
def test_a_non_positive_budget_is_refused_by_the_extractor(record, budget: int) -> None:
    with pytest.raises(ValueError, match="budget_tokens must be positive"):
        list(to_rows([record], budgets=(budget,)))


def test_no_records_yields_no_rows() -> None:
    assert list(to_rows([], budgets=BUDGETS)) == []


def test_several_records_keep_their_own_pools_separate() -> None:
    first = make_record(row_id="a", gold_titles=("Alpha Particle",))
    second = make_record(row_id="b", gold_titles=("Beta Decay",), n_paragraphs=3)
    rows = list(to_rows([first, second], budgets=(256,)))
    assert len(rows) == len(first.pool) + len(second.pool)
    assert {row["question_id"] for row in rows} == {"hotpotqa:a", "hotpotqa:b"}


# --------------------------------------------------------------------------
# G. The CSV on disk and the manifest that describes it
# --------------------------------------------------------------------------


def test_written_csv_matches_the_in_memory_rows(tmp_path: Path, record) -> None:
    target = tmp_path / "nested" / "table.csv"
    written = write_csv([record], target, budgets=BUDGETS)
    assert written == len(record.pool) * len(BUDGETS)

    with target.open(encoding="utf-8", newline="") as handle:
        read_back = list(csv.DictReader(handle))
    assert len(read_back) == written
    assert tuple(read_back[0]) == columns()

    memory = list(to_rows([record], budgets=BUDGETS))
    by_id = {chunk.chunk_id: chunk for chunk in record.pool}
    for on_disk, in_memory in zip(read_back, memory):
        assert on_disk["chunk_id"] == in_memory["chunk_id"]
        budget = int(on_disk["budget_tokens"])
        assert float(on_disk["token_cost"]) == pytest.approx(
            normalized_token_cost(by_id[on_disk["chunk_id"]], ContextBudget(budget)),
            abs=1e-12,
        )


def test_manifest_declares_the_subset_the_budgets_and_the_divergence() -> None:
    manifest = describe_table(("relevance", "token_cost"), (256, 512))
    assert manifest["columns"] == list(columns(("relevance", "token_cost")))
    assert manifest["target"] == "is_gold"
    assert manifest["grouping_key"] == "question_id"
    assert manifest["budgets_tokens"] == [256, 512]
    assert manifest["rows_per_chunk"] == 2
    assert [entry["name"] for entry in manifest["features"]] == ["relevance", "token_cost"]
    assert any(entry["budget_dependent"] for entry in manifest["features"])
    assert manifest["declared_divergences"]
    # Evidence recall is not task accuracy, and the manifest has to say so.
    assert any("NOT task accuracy" in limit for limit in manifest["limits"])
    json.dumps(manifest)  # must stay serialisable for the P2 handoff


def test_default_budget_grid_is_the_declared_one() -> None:
    assert DEFAULT_BUDGETS == (256, 512, 1024, 2048)
    assert tabular.IDENTITY_COLUMNS[-1] == "budget_tokens"
    assert tabular.TRAILING_COLUMNS == ("token_count", "is_gold")
