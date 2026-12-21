"""Checkpoint contract of Item 12 (I2 and I6 of the pre-run decisions).

``ScoreCheckpoint`` commits one complete question at a time; ``CurveCheckpoint``
commits one complete ``(arm, budget)`` group at a time. A process may die at any
byte, so every test here asks the same question from a different angle: after a
crash and a resume, does the file hold ONLY complete, valid transactions, with
the surviving bytes untouched, and does finishing the run reproduce exactly the
file of a run that never crashed?

No model is loaded. Scores are ``stable_sigmoid`` of seeded synthetic logits.
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from fuzzy_context.data.cross_encoder_provider import stable_sigmoid
from fuzzy_context.experiments import FAMILY_BUDGETS
from fuzzy_context.experiments import reranker_cache
from fuzzy_context.experiments.feature_cache import CachedPool
from fuzzy_context.experiments.reranker import (
    CURVE_COLUMNS,
    SCORE_COLUMNS,
    RerankerGroup,
    groups,
)
from fuzzy_context.experiments.reranker_cache import CurveCheckpoint, ScoreCheckpoint

try:  # Hypothesis is optional; the exhaustive byte sweeps below do not need it.
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - exercised only without hypothesis
    HAS_HYPOTHESIS = False

SEED = 20260923
SCORE_HEADER = (",".join(SCORE_COLUMNS) + "\r\n").encode()
CURVE_HEADER = (",".join(CURVE_COLUMNS) + "\r\n").encode()


# ---------------------------------------------------------------------------
# Synthetic inputs
# ---------------------------------------------------------------------------


def make_pool(question_id: str, n: int, split: str = "train") -> CachedPool:
    """A CachedPool with ``n`` candidates; gold/answer present but never used."""
    return CachedPool(
        question_id=question_id,
        split=split,
        question=f"what links {question_id}?",
        answer="SECRET-ANSWER",
        chunk_ids=tuple(f"{question_id}#{i:02d}" for i in range(n)),
        texts=tuple(f"paragraph {i} of {question_id}" for i in range(n)),
        token_counts=tuple(10 + i for i in range(n)),
        static_features=tuple({} for _ in range(n)),
        gold_chunk_ids=frozenset({f"{question_id}#00"}),
    )


def score_rows(pool: CachedPool, seed: int = SEED) -> list[dict[str, object]]:
    """The rows the runner would append for one question, in pool order."""
    rng = np.random.default_rng([seed, sum(map(ord, pool.question_id))])
    logits = rng.uniform(-3.0, 3.0, size=len(pool.chunk_ids))
    return [
        {
            "question_id": pool.question_id,
            "split": pool.split,
            "chunk_id": chunk_id,
            "pool_index": index,
            "logit": float(logit),
            "cross_encoder_score": stable_sigmoid(float(logit)),
        }
        for index, (chunk_id, logit) in enumerate(zip(pool.chunk_ids, logits))
    ]


def curve_rows(
    group: RerankerGroup, question_ids: Sequence[str], seed: int = SEED
) -> list[dict[str, object]]:
    """Rows of one group. ``n_selected`` is two-digit on purpose (see torn tests)."""
    rng = np.random.default_rng([seed, group.budget_tokens, len(group.arm)])
    return [
        {
            "arm": group.arm,
            "budget_tokens": group.budget_tokens,
            "in_family": int(group.budget_tokens in FAMILY_BUDGETS),
            "question_id": question_id,
            "gold_recall": float(rng.choice([0.0, 0.5, 1.0, 1.0 / 3.0])),
            "selected_tokens": int(rng.integers(0, group.budget_tokens + 1)),
            "n_selected": int(rng.integers(10, 13)),
        }
        for question_id in question_ids
    ]


def csv_bytes(header: Sequence[str], rows: Sequence[Mapping[str, object]]) -> bytes:
    """Exactly what ``csv.DictWriter`` puts on disk (CRLF, minimal quoting)."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(header))
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def line_spans(raw: bytes, start: int) -> list[tuple[int, int, int]]:
    """``(line_start, last_field_start, line_end)`` for every physical line."""
    spans = []
    position = start
    while position < len(raw):
        end = raw.index(b"\r\n", position) + 2
        last_field_start = raw.rindex(b",", position, end) + 1
        spans.append((position, last_field_start, end))
        position = end
    return spans


# ---------------------------------------------------------------------------
# One abstraction for both checkpoints, so the crash properties are shared
# ---------------------------------------------------------------------------


@dataclass
class Scenario:
    """A full run as an ordered list of transactions of one checkpoint kind."""

    header: bytes
    open: Callable[[Path], object]
    keys: tuple[str, ...]
    rows: dict[str, list[dict[str, object]]]
    append: Callable[[object, str, list[dict[str, object]]], None]

    def full_bytes(self) -> bytes:
        return self.header + b"".join(
            csv_bytes(self.columns, self.rows[key]) for key in self.keys
        )

    @property
    def columns(self) -> tuple[str, ...]:
        return SCORE_COLUMNS if self.header == SCORE_HEADER else CURVE_COLUMNS

    def transaction_ends(self) -> list[tuple[str, int]]:
        """Byte offset at which each transaction becomes complete on disk."""
        ends, offset = [], len(self.header)
        for key in self.keys:
            offset += len(csv_bytes(self.columns, self.rows[key]))
            ends.append((key, offset))
        return ends


def score_scenario(sizes: Sequence[int] = (3, 1, 4)) -> Scenario:
    pools = [make_pool(f"q{i}", n) for i, n in enumerate(sizes)]
    return Scenario(
        header=SCORE_HEADER,
        open=lambda path: ScoreCheckpoint(path, pools),
        keys=tuple(pool.question_id for pool in pools),
        rows={pool.question_id: score_rows(pool) for pool in pools},
        append=lambda ck, key, rows: ck.append_question(key, rows),
    )


def curve_scenario(
    n_questions: int = 3, expected: Sequence[RerankerGroup] | None = None
) -> Scenario:
    question_ids = tuple(f"t{i}" for i in range(n_questions))
    expected = tuple(expected or groups(budgets=(256, 2048), arms=("topk_relevance", "reranker_topk")))
    by_key = {group.key: group for group in expected}
    return Scenario(
        header=CURVE_HEADER,
        open=lambda path: CurveCheckpoint(path, expected, question_ids),
        keys=tuple(by_key),
        rows={group.key: curve_rows(group, question_ids) for group in expected},
        append=lambda ck, key, rows: ck.append_group(by_key[key], rows),
    )


def run_all(scenario: Scenario, path: Path, skip: set[str] = frozenset()) -> object:
    checkpoint = scenario.open(path)
    for key in scenario.keys:
        if key not in checkpoint.done and key not in skip:
            scenario.append(checkpoint, key, scenario.rows[key])
    return checkpoint


SCENARIOS = {"score": score_scenario, "curve": curve_scenario}


# ---------------------------------------------------------------------------
# ScoreCheckpoint: creation and the append contract
# ---------------------------------------------------------------------------


def test_new_score_checkpoint_writes_only_the_header(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "dir" / "reranker_scores.csv"
    checkpoint = ScoreCheckpoint(path, [make_pool("q0", 2)])
    assert path.read_bytes() == SCORE_HEADER
    assert checkpoint.done == set() and checkpoint.repaired == set()
    assert sorted(p.name for p in path.parent.iterdir()) == ["reranker_scores.csv"]


def test_complete_question_is_appended_and_survives_reopen(tmp_path: Path) -> None:
    pools = [make_pool("q0", 3), make_pool("q1", 2)]
    path = tmp_path / "scores.csv"
    checkpoint = ScoreCheckpoint(path, pools)
    checkpoint.append_question("q0", score_rows(pools[0]))
    assert checkpoint.done == {"q0"}
    assert path.read_bytes() == SCORE_HEADER + csv_bytes(SCORE_COLUMNS, score_rows(pools[0]))
    reopened = ScoreCheckpoint(path, pools)
    assert reopened.done == {"q0"} and reopened.repaired == set()


def _mutate(rows, index, **changes):
    rows = [dict(row) for row in rows]
    rows[index].update(changes)
    return rows


def _bad_score_payloads(pool: CachedPool) -> dict[str, list[dict[str, object]]]:
    good = score_rows(pool)
    swapped = [dict(row) for row in good]
    swapped[0]["chunk_id"], swapped[1]["chunk_id"] = good[1]["chunk_id"], good[0]["chunk_id"]
    missing_key = [dict(row) for row in good]
    del missing_key[-1]["logit"]
    return {
        "empty": [],
        "one_row_short": good[:-1],
        "one_row_extra": good + [dict(good[-1])],
        "reversed_order": list(reversed(good)),
        "pool_index_off_by_one": _mutate(good, 1, pool_index=2),
        "pool_index_negative": _mutate(good, 0, pool_index=-1),
        "chunk_ids_swapped": swapped,
        "foreign_chunk_id": _mutate(good, 2, chunk_id="other#02"),
        "score_nan": _mutate(good, 1, cross_encoder_score=float("nan")),
        "score_inf": _mutate(good, 1, cross_encoder_score=float("inf")),
        "score_negative": _mutate(good, 0, cross_encoder_score=-1e-9),
        "score_above_one": _mutate(good, 2, cross_encoder_score=1.0000001),
        "score_text": _mutate(good, 2, cross_encoder_score="high"),
        "logit_nan": _mutate(good, 0, logit=float("nan")),
        "logit_inf": _mutate(good, 0, logit=float("-inf")),
        "wrong_split": _mutate(good, 0, split="test"),
        "dev_split": _mutate(good, 0, split="dev"),
        "wrong_question_in_row": _mutate(good, 1, question_id="q1"),
        "missing_logit_column": missing_key,
    }


@pytest.mark.parametrize("case", sorted(_bad_score_payloads(make_pool("q0", 3))))
def test_append_refuses_anything_but_the_exact_ordered_pool(
    tmp_path: Path, case: str
) -> None:
    pools = [make_pool("q0", 3), make_pool("q1", 2)]
    path = tmp_path / "scores.csv"
    checkpoint = ScoreCheckpoint(path, pools)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="exact ordered pool"):
        checkpoint.append_question("q0", _bad_score_payloads(pools[0])[case])
    assert path.read_bytes() == before, "a refused question must not touch the file"
    assert checkpoint.done == set()


def test_append_refuses_unknown_and_already_complete_questions(tmp_path: Path) -> None:
    pools = [make_pool("q0", 2)]
    path = tmp_path / "scores.csv"
    checkpoint = ScoreCheckpoint(path, pools)
    with pytest.raises(ValueError, match="unknown score question"):
        checkpoint.append_question("ghost", score_rows(make_pool("ghost", 2)))
    checkpoint.append_question("q0", score_rows(pools[0]))
    snapshot = path.read_bytes()
    with pytest.raises(ValueError, match="already complete"):
        checkpoint.append_question("q0", score_rows(pools[0]))
    # The same refusal must hold across a resume, where `done` comes from disk.
    with pytest.raises(ValueError, match="already complete"):
        ScoreCheckpoint(path, pools).append_question("q0", score_rows(pools[0]))
    assert path.read_bytes() == snapshot


def test_constructor_refuses_dev_and_duplicate_questions(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    with pytest.raises(ValueError, match="dev"):
        ScoreCheckpoint(path, [make_pool("q0", 2), make_pool("d0", 2, split="dev")])
    with pytest.raises(ValueError, match="unique"):
        ScoreCheckpoint(path, [make_pool("q0", 2), make_pool("q0", 3)])
    assert not path.exists(), "a refused construction must not create the artefact"


def test_train_and_test_pools_coexist_in_one_cache(tmp_path: Path) -> None:
    pools = [make_pool("tr0", 2, "train"), make_pool("te0", 3, "test")]
    checkpoint = ScoreCheckpoint(tmp_path / "scores.csv", pools)
    for pool in pools:
        checkpoint.append_question(pool.question_id, score_rows(pool))
    values = checkpoint.values()
    assert set(values) == {"tr0", "te0"}
    assert values["te0"] == {
        row["chunk_id"]: row["cross_encoder_score"] for row in score_rows(pools[1])
    }


# ---------------------------------------------------------------------------
# ScoreCheckpoint: resume and repair
# ---------------------------------------------------------------------------


def _write(path: Path, *chunks: bytes) -> None:
    path.write_bytes(b"".join(chunks))


def _score_fixture(tmp_path: Path):
    pools = [make_pool("q0", 3), make_pool("q1", 2), make_pool("q2", 4)]
    rows = {pool.question_id: score_rows(pool) for pool in pools}
    blobs = {key: csv_bytes(SCORE_COLUMNS, value) for key, value in rows.items()}
    return pools, rows, blobs, tmp_path / "scores.csv"


def test_resume_drops_a_partial_trailing_question_and_keeps_bytes(tmp_path: Path) -> None:
    pools, rows, blobs, path = _score_fixture(tmp_path)
    partial = csv_bytes(SCORE_COLUMNS, rows["q2"][:2])  # died after two of four rows
    _write(path, SCORE_HEADER, blobs["q0"], blobs["q1"], partial)
    checkpoint = ScoreCheckpoint(path, pools)
    assert checkpoint.done == {"q0", "q1"}
    assert checkpoint.repaired == {"q2"}
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"] + blobs["q1"]
    checkpoint.append_question("q2", rows["q2"])
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"] + blobs["q1"] + blobs["q2"]


def test_resume_drops_every_copy_of_a_duplicated_question(tmp_path: Path) -> None:
    pools, _rows, blobs, path = _score_fixture(tmp_path)
    _write(path, SCORE_HEADER, blobs["q0"], blobs["q1"], blobs["q2"], blobs["q1"])
    checkpoint = ScoreCheckpoint(path, pools)
    assert checkpoint.done == {"q0", "q2"}
    assert checkpoint.repaired == {"q1"}
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"] + blobs["q2"]


def test_resume_drops_an_unknown_question(tmp_path: Path) -> None:
    pools, _rows, blobs, path = _score_fixture(tmp_path)
    ghost = csv_bytes(SCORE_COLUMNS, score_rows(make_pool("ghost", 2)))
    _write(path, SCORE_HEADER, blobs["q0"], ghost, blobs["q1"])
    checkpoint = ScoreCheckpoint(path, pools)
    assert checkpoint.done == {"q0", "q1"}
    assert checkpoint.repaired == {"ghost"}
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"] + blobs["q1"]


@pytest.mark.parametrize(
    "corruption",
    [
        {"cross_encoder_score": "nan"},
        {"cross_encoder_score": "1.5"},
        {"logit": "inf"},
        {"pool_index": "7"},
        {"chunk_id": "q1#99"},
        {"split": "dev"},
    ],
)
def test_resume_drops_a_question_with_one_invalid_row(tmp_path: Path, corruption) -> None:
    pools, rows, blobs, path = _score_fixture(tmp_path)
    bad = csv_bytes(SCORE_COLUMNS, _mutate(rows["q1"], 1, **corruption))
    _write(path, SCORE_HEADER, blobs["q0"], bad, blobs["q2"])
    checkpoint = ScoreCheckpoint(path, pools)
    assert checkpoint.done == {"q0", "q2"} and checkpoint.repaired == {"q1"}
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"] + blobs["q2"]


def test_resume_drops_a_question_whose_rows_are_out_of_order(tmp_path: Path) -> None:
    pools, rows, blobs, path = _score_fixture(tmp_path)
    _write(path, SCORE_HEADER, csv_bytes(SCORE_COLUMNS, list(reversed(rows["q0"]))), blobs["q1"])
    checkpoint = ScoreCheckpoint(path, pools)
    assert checkpoint.done == {"q1"} and checkpoint.repaired == {"q0"}


def test_repair_preserves_quoted_and_unicode_fields_byte_for_byte(tmp_path: Path) -> None:
    # A chunk id with a comma, a quote and non-ASCII forces csv quoting; the
    # repair rewrite must reproduce the original bytes, not a re-quoted variant.
    pool = CachedPool(
        question_id="q-é", split="test", question="Qual é?", answer="x",
        chunk_ids=('Smith, "Jr"#00', "Zoë#01"), texts=("a", "b"),
        token_counts=(1, 1), static_features=({}, {}), gold_chunk_ids=frozenset(),
    )
    other = make_pool("q9", 2)
    kept = csv_bytes(SCORE_COLUMNS, score_rows(pool))
    assert b'"Smith, ""Jr""#00"' in kept
    partial = csv_bytes(SCORE_COLUMNS, score_rows(other)[:1])
    path = tmp_path / "scores.csv"
    _write(path, SCORE_HEADER, kept, partial)
    checkpoint = ScoreCheckpoint(path, [pool, other])
    assert checkpoint.done == {"q-é"}
    assert path.read_bytes() == SCORE_HEADER + kept
    assert set(checkpoint.values(require_complete=False)["q-é"]) == set(pool.chunk_ids)


@pytest.mark.parametrize(
    "header",
    [
        b"",
        b"question_id,split,chunk_id,pool_index,logit\r\n",
        b"split,question_id,chunk_id,pool_index,logit,cross_encoder_score\r\n",
        b"question_id,split,chunk_id,pool_index,logit,cross_encoder_score,extra\r\n",
        "﻿".encode() + SCORE_HEADER,
    ],
    ids=["empty_file", "missing_column", "reordered", "extra_column", "bom"],
)
def test_divergent_score_header_is_an_error_and_leaves_the_file(tmp_path: Path, header) -> None:
    path = tmp_path / "scores.csv"
    path.write_bytes(header)
    with pytest.raises(ValueError, match="header"):
        ScoreCheckpoint(path, [make_pool("q0", 2)])
    assert path.read_bytes() == header


def test_reopening_a_healthy_score_file_is_idempotent(tmp_path: Path) -> None:
    pools, _rows, blobs, path = _score_fixture(tmp_path)
    _write(path, SCORE_HEADER, blobs["q0"], blobs["q2"])
    stat_before = path.stat()
    for _ in range(2):
        checkpoint = ScoreCheckpoint(path, pools)
        assert checkpoint.done == {"q0", "q2"} and checkpoint.repaired == set()
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"] + blobs["q2"]
    assert path.stat().st_mtime_ns == stat_before.st_mtime_ns, "a clean open must not rewrite"


# ---------------------------------------------------------------------------
# ScoreCheckpoint: the strict reader
# ---------------------------------------------------------------------------


def test_values_requires_completion_then_returns_the_exact_bijection(tmp_path: Path) -> None:
    pools, rows, _blobs, path = _score_fixture(tmp_path)
    checkpoint = ScoreCheckpoint(path, pools)
    checkpoint.append_question("q0", rows["q0"])
    with pytest.raises(ValueError, match="incomplete; missing 2 questions"):
        checkpoint.values()
    assert set(checkpoint.values(require_complete=False)) == {"q0"}
    checkpoint.append_question("q1", rows["q1"])
    checkpoint.append_question("q2", rows["q2"])
    values = checkpoint.values()
    expected = {
        key: {row["chunk_id"]: row["cross_encoder_score"] for row in value}
        for key, value in rows.items()
    }
    assert values == expected  # exact float equality: repr round-trips
    for pool in pools:
        assert list(values[pool.question_id]) == list(pool.chunk_ids)


def test_values_rereads_disk_and_catches_tampering(tmp_path: Path) -> None:
    pools, rows, _blobs, path = _score_fixture(tmp_path)
    checkpoint = ScoreCheckpoint(path, pools)
    for pool in pools:
        checkpoint.append_question(pool.question_id, rows[pool.question_id])
    pristine = path.read_bytes()

    path.write_bytes(pristine.replace(b"q1#01,1,", b"q1#01,5,"))
    with pytest.raises(ValueError, match="invalid score row"):
        checkpoint.values()

    missing_q1 = SCORE_HEADER + csv_bytes(SCORE_COLUMNS, rows["q0"] + rows["q2"])
    path.write_bytes(missing_q1)
    with pytest.raises(ValueError, match="not bijective"):
        checkpoint.values()

    ghost = csv_bytes(SCORE_COLUMNS, score_rows(make_pool("ghost", 1)))
    path.write_bytes(pristine + ghost)
    with pytest.raises(ValueError, match="invalid score row"):
        checkpoint.values()


# ---------------------------------------------------------------------------
# ScoreCheckpoint: the stored score must be stable_sigmoid(stored logit), exactly
# ---------------------------------------------------------------------------


def _sigmoid_mismatches(pool: CachedPool) -> dict[str, list[dict[str, object]]]:
    """Payloads that pass every range check and fail ONLY the sigmoid identity."""
    good = score_rows(pool)
    rows_swapped = [dict(row) for row in good]
    rows_swapped[0]["cross_encoder_score"] = good[1]["cross_encoder_score"]
    rows_swapped[1]["cross_encoder_score"] = good[0]["cross_encoder_score"]
    # A logit inside [0, 1] makes a logit<->score column swap survive the
    # finite and [0, 1] checks, so only the identity can catch it.
    columns_swapped = [dict(row) for row in good]
    columns_swapped[2]["logit"] = stable_sigmoid(0.3)
    columns_swapped[2]["cross_encoder_score"] = 0.3
    return {
        "score_one_ulp_off": _mutate(
            good, 1, cross_encoder_score=np.nextafter(good[1]["cross_encoder_score"], 0.0).item()
        ),
        "scores_swapped_between_rows": rows_swapped,
        "logit_and_score_columns_swapped": columns_swapped,
        "score_is_rounded": _mutate(
            good, 0, cross_encoder_score=round(good[0]["cross_encoder_score"], 6)
        ),
    }


@pytest.mark.parametrize("case", sorted(_sigmoid_mismatches(make_pool("q0", 3))))
def test_append_refuses_a_score_that_is_not_the_sigmoid_of_its_logit(
    tmp_path: Path, case: str
) -> None:
    pools = [make_pool("q0", 3)]
    path = tmp_path / "scores.csv"
    checkpoint = ScoreCheckpoint(path, pools)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="exact ordered pool"):
        checkpoint.append_question("q0", _sigmoid_mismatches(pools[0])[case])
    assert path.read_bytes() == before and checkpoint.done == set()


@pytest.mark.parametrize("case", sorted(_sigmoid_mismatches(make_pool("q1", 3))))
def test_resume_drops_a_question_whose_score_is_not_the_sigmoid_of_its_logit(
    tmp_path: Path, case: str
) -> None:
    pools, _rows, blobs, path = _score_fixture(tmp_path)
    q1 = [make_pool("q1", 3)]  # _sigmoid_mismatches edits index 2: needs 3 rows
    pools = [pools[0], q1[0], pools[2]]
    bad = csv_bytes(SCORE_COLUMNS, _sigmoid_mismatches(q1[0])[case])
    _write(path, SCORE_HEADER, blobs["q0"], bad, blobs["q2"])
    checkpoint = ScoreCheckpoint(path, pools)
    assert checkpoint.done == {"q0", "q2"} and checkpoint.repaired == {"q1"}
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"] + blobs["q2"]


def test_values_rejects_a_score_that_is_not_the_sigmoid_of_its_logit(tmp_path: Path) -> None:
    pools, rows, _blobs, path = _score_fixture(tmp_path)
    checkpoint = ScoreCheckpoint(path, pools)
    for pool in pools:
        checkpoint.append_question(pool.question_id, rows[pool.question_id])
    tampered = _sigmoid_mismatches(pools[0])["scores_swapped_between_rows"]
    path.write_bytes(
        SCORE_HEADER + csv_bytes(SCORE_COLUMNS, tampered + rows["q1"] + rows["q2"])
    )
    with pytest.raises(ValueError, match="invalid score row"):
        checkpoint.values()


# ---------------------------------------------------------------------------
# I/O failures: the transaction boundary must hold even when the disk fails
# ---------------------------------------------------------------------------


class _OsProxy:
    """``os`` with one function replaced, scoped to the module under test."""

    def __init__(self, **overrides) -> None:
        self._overrides = overrides

    def __getattr__(self, name):
        return self._overrides.get(name) or getattr(os, name)


def test_failed_repair_rename_keeps_the_original_file(tmp_path: Path, monkeypatch) -> None:
    pools, rows, blobs, path = _score_fixture(tmp_path)
    original = SCORE_HEADER + blobs["q0"] + csv_bytes(SCORE_COLUMNS, rows["q1"][:1])
    path.write_bytes(original)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(reranker_cache, "os", _OsProxy(replace=boom))
    with pytest.raises(OSError, match="disk full"):
        ScoreCheckpoint(path, pools)
    assert path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["scores.csv"], "temp file leaked"


def test_crash_in_the_middle_of_an_append_is_repaired_on_resume(
    tmp_path: Path, monkeypatch
) -> None:
    pools, rows, blobs, path = _score_fixture(tmp_path)
    checkpoint = ScoreCheckpoint(path, pools)
    checkpoint.append_question("q0", rows["q0"])
    real_append = reranker_cache._append_rows

    def dies_halfway(target, header, payload):
        real_append(target, header, payload[: len(payload) // 2])
        raise OSError("killed")

    monkeypatch.setattr(reranker_cache, "_append_rows", dies_halfway)
    with pytest.raises(OSError, match="killed"):
        checkpoint.append_question("q2", rows["q2"])
    assert "q2" not in checkpoint.done
    monkeypatch.undo()

    resumed = ScoreCheckpoint(path, pools)
    assert resumed.done == {"q0"} and resumed.repaired == {"q2"}
    assert path.read_bytes() == SCORE_HEADER + blobs["q0"]


def test_in_process_retry_after_a_failed_append_stays_consistent(
    tmp_path: Path, monkeypatch
) -> None:
    pools, rows, _blobs, path = _score_fixture(tmp_path)
    checkpoint = ScoreCheckpoint(path, pools)
    real_append = reranker_cache._append_rows

    def dies_halfway(target, header, payload):
        real_append(target, header, payload[:1])
        raise OSError("transient")

    monkeypatch.setattr(reranker_cache, "_append_rows", dies_halfway)
    with pytest.raises(OSError):
        checkpoint.append_question("q0", rows["q0"])
    monkeypatch.undo()
    for pool in pools:
        checkpoint.append_question(pool.question_id, rows[pool.question_id])
    checkpoint.values()


def test_in_process_retry_after_a_failed_group_append_stays_consistent(
    tmp_path: Path, monkeypatch
) -> None:
    scenario = curve_scenario()
    path = tmp_path / "curve.csv"
    checkpoint = scenario.open(path)
    first, second = scenario.keys[:2]
    scenario.append(checkpoint, first, scenario.rows[first])
    real_append = reranker_cache._append_rows

    def dies_halfway(target, header, payload):
        real_append(target, header, payload[:1])
        raise OSError("transient")

    monkeypatch.setattr(reranker_cache, "_append_rows", dies_halfway)
    with pytest.raises(OSError):
        scenario.append(checkpoint, second, scenario.rows[second])
    monkeypatch.undo()
    assert second not in checkpoint.done
    for key in scenario.keys:  # retry with the SAME in-memory checkpoint
        if key not in checkpoint.done:
            scenario.append(checkpoint, key, scenario.rows[key])
    assert path.read_bytes() == scenario.full_bytes()
    assert checkpoint.validate_complete()["actual_groups"] == len(scenario.keys)


def test_invalidate_after_a_failed_append_never_extends_the_file(
    tmp_path: Path, monkeypatch
) -> None:
    # invalidate() rewrites the file (dropping the failed fragment); a stale
    # rollback offset must not then truncate the file "upwards" with NULs.
    checkpoint, path = _curve(tmp_path)
    checkpoint.append_group(G256, curve_rows(G256, QIDS))
    checkpoint.append_group(G2048, curve_rows(G2048, QIDS))
    real_append = reranker_cache._append_rows

    def dies_halfway(target, header, payload):
        real_append(target, header, payload[:1])
        raise OSError("transient")

    middle = EXPECTED[1]
    monkeypatch.setattr(reranker_cache, "_append_rows", dies_halfway)
    with pytest.raises(OSError):
        checkpoint.append_group(middle, curve_rows(middle, QIDS))
    monkeypatch.undo()
    checkpoint.invalidate(G256.key)
    assert path.read_bytes() == CURVE_HEADER + _blob(G2048)
    checkpoint.append_group(G256, curve_rows(G256, QIDS))
    checkpoint.append_group(middle, curve_rows(middle, QIDS))
    assert b"\x00" not in path.read_bytes()
    assert path.read_bytes() == CURVE_HEADER + _blob(G2048) + _blob(G256) + _blob(middle)
    assert checkpoint.validate_complete()["actual_groups"] == 3


# ---------------------------------------------------------------------------
# CurveCheckpoint: creation and the append contract
# ---------------------------------------------------------------------------

QIDS = ("t0", "t1", "t2")
G256 = RerankerGroup("reranker_topk", 256)
G2048 = RerankerGroup("oracle_ceiling", 2048)
EXPECTED = (G256, RerankerGroup("topk_relevance", 512), G2048)


def _curve(tmp_path: Path, expected=EXPECTED, qids=QIDS) -> tuple[CurveCheckpoint, Path]:
    path = tmp_path / "curve.csv"
    return CurveCheckpoint(path, expected, qids), path


def test_new_curve_checkpoint_writes_only_the_header(tmp_path: Path) -> None:
    checkpoint, path = _curve(tmp_path)
    assert path.read_bytes() == CURVE_HEADER
    assert checkpoint.done == set() and checkpoint.repaired == set()


def test_curve_constructor_refuses_duplicate_groups_and_questions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unique groups"):
        CurveCheckpoint(tmp_path / "a.csv", (G256, G256), QIDS)
    with pytest.raises(ValueError, match="unique question IDs"):
        CurveCheckpoint(tmp_path / "b.csv", (G256,), ("t0", "t0"))


def _bad_curve_payloads(group: RerankerGroup) -> dict[str, list[dict[str, object]]]:
    good = curve_rows(group, QIDS)
    return {
        "empty": [],
        "permuted_canonical_order": [good[1], good[0], good[2]],
        "missing_question": good[:-1],
        "extra_question": good + [{**good[0], "question_id": "t9"}],
        "question_repeated_inside_group": [good[0], good[1], dict(good[0])],
        "unknown_question": _mutate(good, 2, question_id="t9"),
        "in_family_flipped": _mutate(good, 0, in_family=0),
        "in_family_as_bool_text": _mutate(good, 0, in_family="True"),
        "selected_tokens_over_budget": _mutate(good, 1, selected_tokens=group.budget_tokens + 1),
        "selected_tokens_negative": _mutate(good, 1, selected_tokens=-1),
        "recall_above_one": _mutate(good, 2, gold_recall=1.0000001),
        "recall_negative": _mutate(good, 2, gold_recall=-0.01),
        "recall_nan": _mutate(good, 2, gold_recall=float("nan")),
        "n_selected_negative": _mutate(good, 0, n_selected=-1),
        "wrong_arm_in_row": _mutate(good, 0, arm="topk_relevance"),
        "wrong_budget_in_row": _mutate(good, 0, budget_tokens=512),
        "non_integer_tokens": _mutate(good, 0, selected_tokens="12.5"),
    }


@pytest.mark.parametrize("case", sorted(_bad_curve_payloads(G256)))
def test_append_group_refuses_anything_but_the_exact_question_set(
    tmp_path: Path, case: str
) -> None:
    checkpoint, path = _curve(tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="exact question set"):
        checkpoint.append_group(G256, _bad_curve_payloads(G256)[case])
    assert path.read_bytes() == before
    assert checkpoint.done == set()


def test_in_family_flag_follows_the_budget(tmp_path: Path) -> None:
    checkpoint, path = _curve(tmp_path)
    checkpoint.append_group(G2048, curve_rows(G2048, QIDS))  # control: in_family == 0
    with pytest.raises(ValueError):
        checkpoint.append_group(G256, _mutate(curve_rows(G256, QIDS), 0, in_family=0))
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
    assert {row["in_family"] for row in rows} == {"0"}


def test_append_group_refuses_unexpected_and_complete_groups(tmp_path: Path) -> None:
    checkpoint, path = _curve(tmp_path)
    stranger = RerankerGroup("reranker_plus_supervised", 1024)
    with pytest.raises(ValueError, match="unexpected curve group"):
        checkpoint.append_group(stranger, curve_rows(stranger, QIDS))
    checkpoint.append_group(G256, curve_rows(G256, QIDS))
    snapshot = path.read_bytes()
    with pytest.raises(ValueError, match="already complete"):
        checkpoint.append_group(G256, curve_rows(G256, QIDS))
    with pytest.raises(ValueError, match="already complete"):
        _curve(tmp_path)[0].append_group(G256, curve_rows(G256, QIDS))
    assert path.read_bytes() == snapshot


# ---------------------------------------------------------------------------
# CurveCheckpoint: resume and repair
# ---------------------------------------------------------------------------


def _blob(group, rows=None) -> bytes:
    return csv_bytes(CURVE_COLUMNS, rows if rows is not None else curve_rows(group, QIDS))


def test_curve_resume_drops_partial_trailing_group(tmp_path: Path) -> None:
    path = tmp_path / "curve.csv"
    _write(path, CURVE_HEADER, _blob(G256), _blob(G2048, curve_rows(G2048, QIDS)[:2]))
    checkpoint = CurveCheckpoint(path, EXPECTED, QIDS)
    assert checkpoint.done == {G256.key} and checkpoint.repaired == {G2048.key}
    assert path.read_bytes() == CURVE_HEADER + _blob(G256)


def test_curve_resume_drops_every_copy_of_a_duplicated_group(tmp_path: Path) -> None:
    path = tmp_path / "curve.csv"
    _write(path, CURVE_HEADER, _blob(G256), _blob(G2048), _blob(G256))
    checkpoint = CurveCheckpoint(path, EXPECTED, QIDS)
    assert checkpoint.done == {G2048.key} and checkpoint.repaired == {G256.key}
    assert path.read_bytes() == CURVE_HEADER + _blob(G2048)


def _on_disk_corruptions() -> dict[str, list[dict[str, object]]]:
    good = curve_rows(G256, QIDS)
    return {
        "question_repeated_same_count": [good[0], good[1], dict(good[1])],
        "permuted_canonical_order": [good[2], good[0], good[1]],
        "unknown_question": _mutate(good, 1, question_id="t9"),
        "in_family_wrong": _mutate(good, 0, in_family=0),
        "selected_tokens_over_budget": _mutate(good, 2, selected_tokens=257),
        "recall_above_one": _mutate(good, 2, gold_recall=1.5),
        "recall_nan": _mutate(good, 2, gold_recall="nan"),
        "n_selected_negative": _mutate(good, 2, n_selected=-3),
        "budget_zero_padded": _mutate(good, 0, budget_tokens="0256"),
    }


@pytest.mark.parametrize("case", sorted(_on_disk_corruptions()))
def test_curve_resume_drops_a_group_with_one_invalid_row(tmp_path: Path, case: str) -> None:
    path = tmp_path / "curve.csv"
    _write(path, CURVE_HEADER, _blob(G2048), _blob(G256, _on_disk_corruptions()[case]))
    checkpoint = CurveCheckpoint(path, EXPECTED, QIDS)
    assert checkpoint.done == {G2048.key}
    assert G256.key in checkpoint.repaired
    assert path.read_bytes() == CURVE_HEADER + _blob(G2048)


@pytest.mark.parametrize(
    "stranger",
    [
        {"arm": "bogus_arm", "budget_tokens": 256},
        {"arm": "reranker_topk", "budget_tokens": 4096},
        {"arm": "reranker_topk", "budget_tokens": "abc"},
        {"arm": "reranker_plus_supervised", "budget_tokens": 1024},  # real, not expected
    ],
)
def test_curve_resume_drops_unknown_groups(tmp_path: Path, stranger) -> None:
    path = tmp_path / "curve.csv"
    alien = [{**row, **stranger} for row in curve_rows(G256, QIDS)]
    _write(path, CURVE_HEADER, _blob(G256), _blob(None, alien), _blob(G2048))
    checkpoint = CurveCheckpoint(path, EXPECTED, QIDS)
    assert checkpoint.done == {G256.key, G2048.key}
    assert len(checkpoint.repaired) == 1
    assert path.read_bytes() == CURVE_HEADER + _blob(G256) + _blob(G2048)


def test_divergent_curve_header_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "curve.csv"
    header = (",".join((*CURVE_COLUMNS, "cell")) + "\r\n").encode()
    path.write_bytes(header)
    with pytest.raises(ValueError, match="header mismatch"):
        CurveCheckpoint(path, EXPECTED, QIDS)
    assert path.read_bytes() == header


def test_invalidate_removes_exactly_one_group(tmp_path: Path) -> None:
    checkpoint, path = _curve(tmp_path)
    for group in EXPECTED:
        checkpoint.append_group(group, curve_rows(group, QIDS))
    others = CURVE_HEADER + _blob(G256) + _blob(G2048)
    middle = EXPECTED[1]
    checkpoint.invalidate(middle.key)
    assert path.read_bytes() == others
    assert checkpoint.done == {G256.key, G2048.key}
    assert middle.key in checkpoint.repaired
    checkpoint.invalidate(middle.key)  # no longer done: a no-op
    checkpoint.invalidate("never:budget=1")  # unknown: a no-op
    assert path.read_bytes() == others
    checkpoint.append_group(middle, curve_rows(middle, QIDS))
    assert checkpoint.validate_complete()["actual_groups"] == 3


def test_validate_complete_counts_and_rereads_disk(tmp_path: Path) -> None:
    checkpoint, path = _curve(tmp_path)
    checkpoint.append_group(G256, curve_rows(G256, QIDS))
    with pytest.raises(ValueError, match="exactly the expected groups"):
        checkpoint.validate_complete()
    for group in EXPECTED[1:]:
        checkpoint.append_group(group, curve_rows(group, QIDS))
    assert checkpoint.validate_complete() == {
        "expected_groups": 3,
        "actual_groups": 3,
        "expected_questions_per_group": 3,
        "expected_rows": 9,
        "actual_rows": 9,
    }
    # In-memory state says complete; the bytes on disk say otherwise.
    raw = path.read_bytes()
    path.write_bytes(raw[: raw.rindex(b"\r\n", 0, len(raw) - 2) + 2])
    with pytest.raises(ValueError, match="final group census"):
        checkpoint.validate_complete()


def test_reopening_a_healthy_curve_is_idempotent(tmp_path: Path) -> None:
    checkpoint, path = _curve(tmp_path)
    checkpoint.append_group(G2048, curve_rows(G2048, QIDS))
    snapshot, mtime = path.read_bytes(), path.stat().st_mtime_ns
    for _ in range(2):
        reopened = CurveCheckpoint(path, EXPECTED, QIDS)
        assert reopened.done == {G2048.key} and reopened.repaired == set()
    assert path.read_bytes() == snapshot and path.stat().st_mtime_ns == mtime


def test_full_matrix_census_on_a_tiny_question_set(tmp_path: Path) -> None:
    full = groups()
    checkpoint = CurveCheckpoint(tmp_path / "curve.csv", full, QIDS)
    for group in full:
        checkpoint.append_group(group, curve_rows(group, QIDS))
    census = checkpoint.validate_complete()
    assert census["actual_groups"] == 16 and census["actual_rows"] == 48
    rows = list(csv.DictReader(io.StringIO((tmp_path / "curve.csv").read_text(encoding="utf-8"))))
    assert {row["budget_tokens"] for row in rows if row["in_family"] == "0"} == {"2048"}
    assert max(int(r["selected_tokens"]) - int(r["budget_tokens"]) for r in rows) <= 0


# ---------------------------------------------------------------------------
# Crash properties shared by both checkpoints
# ---------------------------------------------------------------------------


@pytest.fixture
def no_fsync(monkeypatch):
    """fsync is durability, not logic; skipping it keeps the byte sweeps fast."""
    monkeypatch.setattr(reranker_cache, "os", _OsProxy(fsync=lambda fd: None))


def _complete_before(scenario: Scenario, cut: int) -> list[str]:
    return [key for key, end in scenario.transaction_ends() if end <= cut]


@pytest.mark.parametrize("kind", sorted(SCENARIOS))
def test_truncation_at_every_line_boundary_resumes_to_the_uninterrupted_file(
    tmp_path: Path, kind: str, no_fsync
) -> None:
    scenario = SCENARIOS[kind]()
    full = scenario.full_bytes()
    boundaries = [len(scenario.header)] + [end for _s, _l, end in line_spans(full, len(scenario.header))]
    for cut in boundaries:
        path = tmp_path / f"{kind}-{cut}.csv"
        path.write_bytes(full[:cut])
        checkpoint = scenario.open(path)
        kept = _complete_before(scenario, cut)
        assert checkpoint.done == set(kept), cut
        last_good = max(
            (end for key, end in scenario.transaction_ends() if key in kept),
            default=len(scenario.header),
        )
        assert path.read_bytes() == full[:last_good], "repair must keep a byte prefix"
        run_all(scenario, path)
        assert path.read_bytes() == full, f"resume after cut {cut} diverged"


@pytest.mark.parametrize("kind", sorted(SCENARIOS))
def test_truncation_at_every_byte_outside_a_final_field_is_repaired(
    tmp_path: Path, kind: str, no_fsync
) -> None:
    """Every crash offset in the append region, except the torn-final-field zone.

    The excluded zone (a cut strictly inside the last field of a transaction's
    last row, or between that field and its CRLF) is pinned by the torn-final-field
    tests below. Everything else must resume to the exact bytes of an
    uninterrupted run.
    """
    scenario = SCENARIOS[kind]()
    full = scenario.full_bytes()
    ends = {end for _key, end in scenario.transaction_ends()}
    danger: set[int] = set()
    for _start, last_field_start, end in line_spans(full, len(scenario.header)):
        if end in ends:
            danger.update(range(last_field_start + 1, end))
    checked = 0
    for cut in range(len(scenario.header), len(full) + 1):
        if cut in danger:
            continue
        path = tmp_path / f"{kind}.csv"
        path.write_bytes(full[:cut])
        checkpoint = scenario.open(path)
        assert checkpoint.done == set(_complete_before(scenario, cut)), cut
        run_all(scenario, path)
        assert path.read_bytes() == full, f"resume after byte cut {cut} diverged"
        checked += 1
    assert checked > 3 * len(danger)


def test_truncation_inside_the_header_is_refused_not_silently_rebuilt(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    for cut in range(len(SCORE_HEADER) - 2):
        path.write_bytes(SCORE_HEADER[:cut])
        with pytest.raises(ValueError):
            ScoreCheckpoint(path, [make_pool("q0", 1)])


def _torn_final_field(kind: str) -> tuple[Scenario, bytes]:
    scenario = SCENARIOS[kind]()
    full = scenario.full_bytes()
    first_end = scenario.transaction_ends()[0][1]
    last_field_start = full.rindex(b",", 0, first_end) + 1
    # Keep only the first digit(s) of the final field: still a parseable number.
    return scenario, full[: last_field_start + 3 if kind == "score" else last_field_start + 1]


@pytest.mark.parametrize("kind", sorted(SCENARIOS))
def test_torn_final_field_is_not_accepted_as_a_complete_transaction(
    tmp_path: Path, kind: str
) -> None:
    scenario, torn = _torn_final_field(kind)
    path = tmp_path / f"{kind}.csv"
    path.write_bytes(torn)
    checkpoint = scenario.open(path)
    assert checkpoint.done == set(), "a torn row must invalidate its transaction"


@pytest.mark.parametrize("kind", sorted(SCENARIOS))
def test_missing_final_newline_does_not_glue_the_next_append(
    tmp_path: Path, kind: str
) -> None:
    scenario = SCENARIOS[kind]()
    full = scenario.full_bytes()
    first_end = scenario.transaction_ends()[0][1]
    path = tmp_path / f"{kind}.csv"
    path.write_bytes(full[: first_end - 2])  # value intact, CRLF lost
    run_all(scenario, path)
    assert path.read_bytes() == full


if HAS_HYPOTHESIS:

    @settings(max_examples=60, deadline=None, derandomize=True)
    @given(
        sizes=st.lists(st.integers(min_value=1, max_value=5), min_size=1, max_size=5),
        cut_fraction=st.floats(min_value=0.0, max_value=1.0),
        skip_mask=st.integers(min_value=0, max_value=31),
    )
    def test_property_line_crash_then_resume_equals_uninterrupted_scores(
        tmp_path_factory, sizes, cut_fraction, skip_mask
    ) -> None:
        """Random pool sizes, random crash line, and a run that crashes TWICE.

        The second phase leaves some questions undone (``skip_mask``) to model a
        second interruption; a final resume must still converge to the exact file
        and values of an uninterrupted run.
        """
        scenario = score_scenario(sizes)
        full = scenario.full_bytes()
        spans = line_spans(full, len(scenario.header))
        boundaries = [len(scenario.header)] + [end for *_rest, end in spans]
        cut = boundaries[round(cut_fraction * (len(boundaries) - 1))]
        path = tmp_path_factory.mktemp("prop") / "scores.csv"
        path.write_bytes(full[:cut])
        skip = {key for bit, key in enumerate(scenario.keys) if skip_mask >> bit & 1}
        run_all(scenario, path, skip=skip)
        final = run_all(scenario, path)
        assert final.done == set(scenario.keys)
        # Order may differ from the uninterrupted run after a double crash, so
        # compare the multiset of transactions and the strict reader's output.
        assert sorted(full.splitlines()) == sorted(path.read_bytes().splitlines())
        reference = {
            key: {row["chunk_id"]: row["cross_encoder_score"] for row in rows}
            for key, rows in scenario.rows.items()
        }
        assert final.values() == reference
