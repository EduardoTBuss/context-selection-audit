"""Item-6 grid: bounded projection cache and torn-cell check on resume.

The grid was killed for lack of memory on 2026-09-23 (series B, cell 166/268):
the projection cache kept every feature subset alive. These tests pin the
bounded policy (never more than CORE5 + 1, projections identical to a direct
``project_pool``) and the torn-last-cell repair of ``CheckpointedCsv``. Synthetic
data only: no dataset, no network, no dense model.
"""

from __future__ import annotations

import csv
import importlib.util
import os
from pathlib import Path

import pytest

from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.schemas import CandidateChunk

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_confound_grid.py"
HEADER = [
    "cell_id", "question_id", "budget_tokens", "in_family",
    "gold_recall", "selected_tokens", "n_selected",
]
FEATURES = (
    "relevance", "redundancy", "token_cost", "reliability", "recency",
    "position", "question_coverage", "connectivity", "answer_type_match",
)


@pytest.fixture(scope="module")
def grid():
    """Import the script as a module, undoing its HF offline env defaults."""
    before = set(os.environ)
    try:
        spec = importlib.util.spec_from_file_location("run_confound_grid_resume", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    finally:
        for key in set(os.environ) - before:
            del os.environ[key]
    return module


# ---------------------------------------------------------------------------
# Projection cache
# ---------------------------------------------------------------------------


def _records(n_questions: int = 4, n_chunks: int = 5) -> list[QuestionRecord]:
    records = []
    for q in range(n_questions):
        qid = f"synthetic:q{q}"
        pool = tuple(
            CandidateChunk(
                chunk_id=f"{qid}:c{c}",
                text=f"text {q} {c}",
                token_count=10 + 3 * c + q,
                features={
                    name: ((q + 1) * (c + 2) * (i + 3) % 97) / 97.0
                    for i, name in enumerate(FEATURES)
                },
                question_id=qid,
                dataset_id="synthetic",
            )
            for c in range(n_chunks)
        )
        records.append(
            QuestionRecord(
                question_id=qid,
                dataset_id="synthetic",
                split="dev",
                question=f"question {q}?",
                answer="answer",
                pool=pool,
                gold_chunk_ids=frozenset({pool[0].chunk_id}),
            )
        )
    return records


def _signature(pools) -> dict[str, list[tuple[str, dict[str, float], int]]]:
    return {
        qid: [(ch.chunk_id, dict(ch.features), ch.token_count) for ch in pool]
        for qid, pool in pools.items()
    }


SEQUENCE = [
    ("relevance",),
    ("relevance",),
    ("relevance", "position"),
    ("relevance",),
    None,  # CORE5
    ("position", "connectivity", "recency"),
    ("position", "connectivity", "recency"),
    None,
    ("relevance", "position"),
    ("relevance",),
    ("relevance", "position"),
]


def test_cache_never_holds_more_than_core5_plus_one_and_matches_direct_projection(grid) -> None:
    records = _records()
    cache = grid.ProjectionCache(records, pinned=(grid.CORE5_NAMES,))
    for step in SEQUENCE:
        names = grid.CORE5_NAMES if step is None else step
        pools = cache.get(names)
        direct = {r.question_id: grid.project_pool(r, names) for r in records}
        assert _signature(pools) == _signature(direct)
        # Features really trimmed to the requested set (structural guarantee).
        assert all(set(ch.features) == set(names) for p in pools.values() for ch in p)
        assert len(cache) <= 2
        keys = cache.cached_keys()
        assert len([k for k in keys if k != grid.CORE5_NAMES]) <= 1


def test_core5_stays_pinned_and_current_subset_is_evicted(grid) -> None:
    records = _records()
    calls: list[tuple[str, ...]] = []

    def counting_project(record, names):
        calls.append(tuple(names))
        return grid.project_pool(record, names)

    cache = grid.ProjectionCache(records, pinned=(grid.CORE5_NAMES,), project=counting_project)
    core = cache.get(grid.CORE5_NAMES)
    first = cache.get(("relevance",))
    assert cache.get(("relevance",)) is first  # repeated key: reused, not rebuilt
    cache.get(("position",))
    assert cache.cached_keys() == [grid.CORE5_NAMES, ("position",)]
    assert cache.get(grid.CORE5_NAMES) is core  # pinned survives the eviction
    n = len(records)
    assert calls.count(grid.CORE5_NAMES) == n
    assert calls.count(("relevance",)) == n
    assert calls.count(("position",)) == n


def test_manifest_policy_string_is_declared(grid) -> None:
    assert "CORE5" in grid.ProjectionCache.POLICY


# ---------------------------------------------------------------------------
# CheckpointedCsv torn-cell check
# ---------------------------------------------------------------------------

ROWS_PER_CELL = 6


def _cell_rows(n: int = ROWS_PER_CELL) -> list[dict[str, object]]:
    return [
        {
            "question_id": f"synthetic:q{i // 2}",
            "budget_tokens": 256 * (1 + i % 2),
            "in_family": 1,
            "gold_recall": 0.5,
            "selected_tokens": 200 + i,
            "n_selected": 2,
        }
        for i in range(n)
    ]


def _write_grid_csv(grid, path: Path, cells: list[tuple[str, int]]) -> None:
    ck = grid.CheckpointedCsv(path, HEADER)
    for cell_id, n in cells:
        ck.append(cell_id, _cell_rows(n))


def _cell_ids(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row["cell_id"] for row in csv.DictReader(handle)]


def test_intact_file_is_untouched_and_done_unchanged(grid, tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    _write_grid_csv(grid, path, [("B:a", 6), ("B:b", 6), ("B:c", 6)])
    before = path.read_bytes()
    ck = grid.CheckpointedCsv(path, HEADER, expected_rows_per_cell=ROWS_PER_CELL)
    assert ck.done == {"B:a", "B:b", "B:c"}
    assert path.read_bytes() == before


def test_torn_last_cell_is_cut_atomically(grid, tmp_path: Path, capsys) -> None:
    path = tmp_path / "series.csv"
    _write_grid_csv(grid, path, [("B:a", 6), ("B:b", 6)])
    intact = path.read_bytes()
    _write_grid_csv(grid, path, [("B:c", 3)])
    ck = grid.CheckpointedCsv(path, HEADER, expected_rows_per_cell=ROWS_PER_CELL)
    assert ck.done == {"B:a", "B:b"}
    assert path.read_bytes() == intact  # header + complete cells, byte-identical
    assert not list(tmp_path.glob("*.tmp"))
    assert "B:c" in capsys.readouterr().out
    # Resuming appends the rerun cell after the kept ones.
    ck.append("B:c", _cell_rows())
    assert _cell_ids(path) == ["B:a"] * 6 + ["B:b"] * 6 + ["B:c"] * 6


def test_half_written_final_line_is_cut_with_its_cell(grid, tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    _write_grid_csv(grid, path, [("B:a", 6)])
    intact = path.read_bytes()
    _write_grid_csv(grid, path, [("B:long_cell_id", 2)])
    torn = path.read_bytes() + b"B:long_ce"  # killed mid-row, mid-cell_id
    path.write_bytes(torn)
    ck = grid.CheckpointedCsv(path, HEADER, expected_rows_per_cell=ROWS_PER_CELL)
    assert ck.done == {"B:a"}
    assert path.read_bytes() == intact


def test_half_written_first_line_of_new_cell_is_cut(grid, tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    _write_grid_csv(grid, path, [("B:a", 6), ("B:b", 6)])
    intact = path.read_bytes()
    path.write_bytes(intact + b"B:c,synthetic:q0,25")
    ck = grid.CheckpointedCsv(path, HEADER, expected_rows_per_cell=ROWS_PER_CELL)
    assert ck.done == {"B:a", "B:b"}
    assert path.read_bytes() == intact


def test_torn_middle_cell_raises_and_leaves_file_alone(grid, tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    _write_grid_csv(grid, path, [("B:a", 6), ("B:b", 4), ("B:c", 6)])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="B:b=4"):
        grid.CheckpointedCsv(path, HEADER, expected_rows_per_cell=ROWS_PER_CELL)
    assert path.read_bytes() == before


def test_oversized_last_cell_raises(grid, tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    _write_grid_csv(grid, path, [("B:a", 6), ("B:b", 7)])
    before = path.read_bytes()
    with pytest.raises(ValueError):
        grid.CheckpointedCsv(path, HEADER, expected_rows_per_cell=ROWS_PER_CELL)
    assert path.read_bytes() == before


def test_without_parameter_old_behaviour_is_kept(grid, tmp_path: Path) -> None:
    path = tmp_path / "series.csv"
    _write_grid_csv(grid, path, [("B:a", 6), ("B:b", 4), ("B:c", 3)])
    before = path.read_bytes()
    ck = grid.CheckpointedCsv(path, HEADER)
    assert ck.done == {"B:a", "B:b", "B:c"}
    assert path.read_bytes() == before


def test_new_file_gets_header_with_parameter(grid, tmp_path: Path) -> None:
    path = tmp_path / "fresh.csv"
    ck = grid.CheckpointedCsv(path, HEADER, expected_rows_per_cell=ROWS_PER_CELL)
    assert ck.done == set()
    assert path.read_text(encoding="utf-8").splitlines() == [",".join(HEADER)]
