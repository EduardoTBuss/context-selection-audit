"""Transactional CSV checkpoints for Item 12.

The two long phases have different transaction boundaries:

* scores commit one complete question at a time;
* the curve commits one complete group at a time: ``(arm, budget)`` for Item 12,
  or ``(arm, seed, budget)`` for Item 13 through an explicit schema and key.

A process may die between any two row writes.  On resume, a group is complete
only when its exact expected members occur once, in canonical order, with valid
values.  Partial, duplicate and unknown fragments are removed atomically before
new work begins.
"""

from __future__ import annotations

import csv
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

from fuzzy_context.data.cross_encoder_provider import stable_sigmoid
from fuzzy_context.experiments import FAMILY_BUDGETS
from fuzzy_context.experiments.feature_cache import CachedPool

from .reranker import CURVE_COLUMNS, SCORE_COLUMNS, RerankerGroup, group_key

# csv.DictWriter terminates every record with CRLF. That terminator is the only
# proof a record was written in full: csv.DictReader treats EOF as an implicit
# terminator, so a record torn inside its last (numeric) field still parses.
_RECORD_END = b"\r\n"


def _ends_with_complete_record(path: Path) -> bool:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() < len(_RECORD_END):
            return False
        handle.seek(-len(_RECORD_END), os.SEEK_END)
        return handle.read() == _RECORD_END


def _atomic_write_csv(
    path: Path, header: Sequence[str], rows: Iterable[Mapping[str, object]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.repair-{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(header))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _append_rows(
    path: Path, header: Sequence[str], rows: Sequence[Mapping[str, object]]
) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def _append_transaction(
    checkpoint: "ScoreCheckpoint | CurveCheckpoint",
    header: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    """Append one transaction without building on a failed one's fragment.

    A failed append leaves its fragment on disk exactly as a killed process
    would (the next open repairs it).  An in-process retry first truncates back
    to the size the file had before the failed append.
    """
    path = checkpoint.path
    if checkpoint._rollback_to is not None:
        size = path.stat().st_size
        if size < checkpoint._rollback_to:
            raise ValueError(f"{path.name} shrank below its last committed size")
        with path.open("r+b") as handle:
            handle.truncate(checkpoint._rollback_to)
            handle.flush()
            os.fsync(handle.fileno())
        checkpoint._rollback_to = None
    size = path.stat().st_size
    try:
        _append_rows(path, header, rows)
    except BaseException:
        checkpoint._rollback_to = size
        raise


def _score_row_valid(
    row: Mapping[str, object], pool: CachedPool, expected_index: int
) -> bool:
    try:
        pool_index = int(row["pool_index"])
        logit = float(row["logit"])
        score = float(row["cross_encoder_score"])
        return (
            str(row["question_id"]) == pool.question_id
            and str(row["split"]) == pool.split
            and pool_index == expected_index
            and 0 <= pool_index < len(pool.chunk_ids)
            and str(row["chunk_id"]) == pool.chunk_ids[pool_index]
            and math.isfinite(logit)
            and math.isfinite(score)
            and 0.0 <= score <= 1.0
            # Both floats round-trip exactly through repr, so the stored score
            # must be the sigmoid of the stored logit bit for bit.
            and score == stable_sigmoid(logit)
        )
    except (KeyError, TypeError, ValueError, IndexError):
        return False


class ScoreCheckpoint:
    """Question-transactional writer and strict reader for reranker scores."""

    def __init__(
        self, path: str | Path, pools: Sequence[CachedPool], *, allow_dev: bool = False
    ) -> None:
        self.path = Path(path)
        self.pools = {pool.question_id: pool for pool in pools}
        if len(self.pools) != len(pools):
            raise ValueError("score checkpoint requires unique question IDs")
        if not allow_dev and any(pool.split == "dev" for pool in pools):
            raise ValueError("dev must never enter the Item-12 score cache")
        self.expected_order = tuple(pool.question_id for pool in pools)
        self.done: set[str] = set()
        self.repaired: set[str] = set()
        self._rollback_to: int | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            _atomic_write_csv(self.path, SCORE_COLUMNS, ())
            return

        with self.path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(SCORE_COLUMNS):
                raise ValueError(
                    "score checkpoint header mismatch: "
                    f"{reader.fieldnames!r} != {list(SCORE_COLUMNS)!r}"
                )
            rows = list(reader)
        torn = not _ends_with_complete_record(self.path)
        stats: dict[str, tuple[int, bool]] = {}
        for position, row in enumerate(rows, start=1):
            question_id = row.get("question_id", "")
            count, valid = stats.get(question_id, (0, True))
            pool = self.pools.get(question_id)
            valid = valid and pool is not None
            if pool is not None:
                valid = valid and _score_row_valid(row, pool, count)
            if torn and position == len(rows):
                valid = False  # unterminated last record: never committed
            stats[question_id] = (count + 1, valid)

        self.done = {
            question_id
            for question_id, (count, valid) in stats.items()
            if question_id in self.pools
            and count == len(self.pools[question_id].chunk_ids)
            and valid
        }
        self.repaired = set(stats) - self.done
        if self.repaired or torn:
            kept = set(self.done)
            _atomic_write_csv(
                self.path,
                SCORE_COLUMNS,
                (row for row in rows if row.get("question_id") in kept),
            )

    def append_question(
        self, question_id: str, rows: Sequence[Mapping[str, object]]
    ) -> None:
        pool = self.pools.get(question_id)
        if pool is None:
            raise ValueError(f"unknown score question {question_id!r}")
        if question_id in self.done:
            raise ValueError(f"score question {question_id!r} is already complete")
        if len(rows) != len(pool.chunk_ids) or any(
            not _score_row_valid(row, pool, index) for index, row in enumerate(rows)
        ):
            raise ValueError(
                f"question {question_id!r} does not contain its exact ordered pool"
            )
        _append_transaction(self, SCORE_COLUMNS, rows)
        self.done.add(question_id)

    def values(self, *, require_complete: bool = True) -> dict[str, dict[str, float]]:
        if require_complete and self.done != set(self.pools):
            missing = sorted(set(self.pools) - self.done)
            raise ValueError(f"score cache is incomplete; missing {len(missing)} questions")
        values: dict[str, dict[str, float]] = {}
        with self.path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(SCORE_COLUMNS):
                raise ValueError("reranker_scores.csv has an incompatible header")
            offsets: dict[str, int] = {}
            for row in reader:
                question_id = row["question_id"]
                pool = self.pools.get(question_id)
                index = offsets.get(question_id, 0)
                if pool is None or not _score_row_valid(row, pool, index):
                    raise ValueError(f"invalid score row for question {question_id!r}")
                values.setdefault(question_id, {})[row["chunk_id"]] = float(
                    row["cross_encoder_score"]
                )
                offsets[question_id] = index + 1
        if require_complete and (
            set(values) != set(self.pools)
            or any(
                set(values[question_id]) != set(pool.chunk_ids)
                for question_id, pool in self.pools.items()
            )
        ):
            raise ValueError("score cache is not bijective with the base cache")
        return values


def _curve_row_valid(
    row: Mapping[str, object], group: RerankerGroup, question_id: str
) -> bool:
    try:
        recall = float(row["gold_recall"])
        selected_tokens = int(row["selected_tokens"])
        n_selected = int(row["n_selected"])
        return (
            str(row["arm"]) == group.arm
            and str(row["budget_tokens"]) == str(group.budget_tokens)
            and str(row["in_family"])
            == str(int(group.budget_tokens in FAMILY_BUDGETS))
            and str(row["question_id"]) == question_id
            and math.isfinite(recall)
            and 0.0 <= recall <= 1.0
            and 0 <= selected_tokens <= group.budget_tokens
            and n_selected >= 0
        )
    except (KeyError, TypeError, ValueError):
        return False


class CurveGroup(Protocol):
    @property
    def key(self) -> str: ...


class CurveCheckpoint:
    """Group-transactional checkpoint; Item-12 schema and keys are defaults."""

    def __init__(
        self,
        path: str | Path,
        expected_groups: Sequence[CurveGroup],
        expected_question_ids: Sequence[str],
        *,
        columns: Sequence[str] = CURVE_COLUMNS,
        row_group_key: Callable[[Mapping[str, object]], str] | None = None,
        row_validator: Callable[..., bool] | None = None,
    ) -> None:
        self.path = Path(path)
        self.columns = tuple(columns)
        self.row_group_key = row_group_key or _row_group_key
        self.row_validator = row_validator or _curve_row_valid
        self.groups = {group.key: group for group in expected_groups}
        if len(self.groups) != len(expected_groups):
            raise ValueError("curve checkpoint requires unique groups")
        self.question_ids = tuple(expected_question_ids)
        if len(set(self.question_ids)) != len(self.question_ids):
            raise ValueError("curve checkpoint requires unique question IDs")
        self.question_index = {
            question_id: index for index, question_id in enumerate(self.question_ids)
        }
        self.done: set[str] = set()
        self.repaired: set[str] = set()
        self._rollback_to: int | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            _atomic_write_csv(self.path, self.columns, ())
            return

        with self.path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(self.columns):
                raise ValueError(
                    "curve checkpoint header mismatch: "
                    f"{reader.fieldnames!r} != {list(self.columns)!r}"
                )
            rows = list(reader)
        torn = not _ends_with_complete_record(self.path)

        stats: dict[str, tuple[int, int, bool, bytearray]] = {}
        for position, row in enumerate(rows, start=1):
            key = self.row_group_key(row)
            count, unique, valid, seen = stats.get(
                key, (0, 0, True, bytearray(len(self.question_ids)))
            )
            question_id = row.get("question_id", "")
            index = self.question_index.get(question_id)
            # A complete group is not merely a set: canonical question order is
            # part of the byte-level resume contract.  Validate it while the
            # current group offset is still known.
            expected_question_id = (
                self.question_ids[count] if count < len(self.question_ids) else None
            )
            if index is None or seen[index] or question_id != expected_question_id:
                valid = False
            else:
                seen[index] = 1
                unique += 1
            group = self.groups.get(key)
            if group is None or not self.row_validator(row, group, question_id):
                valid = False
            if torn and position == len(rows):
                valid = False  # unterminated last record: never committed
            stats[key] = (count + 1, unique, valid, seen)

        self.done = {
            key
            for key, (count, unique, valid, _seen) in stats.items()
            if key in self.groups
            and count == len(self.question_ids)
            and unique == len(self.question_ids)
            and valid
        }
        self.repaired = set(stats) - self.done
        if self.repaired or torn:
            kept = set(self.done)
            _atomic_write_csv(
                self.path,
                self.columns,
                (
                    row
                    for row in rows
                    if self.row_group_key(row) in kept
                ),
            )

    def invalidate(self, key: str) -> None:
        if key not in self.done:
            return
        kept = self.done - {key}
        with self.path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        _atomic_write_csv(
            self.path,
            self.columns,
            (row for row in rows if self.row_group_key(row) in kept),
        )
        self._rollback_to = None  # the rewrite dropped any failed fragment too
        self.done.discard(key)
        self.repaired.add(key)

    def append_group(
        self, group: CurveGroup, rows: Sequence[Mapping[str, object]]
    ) -> None:
        if group.key not in self.groups:
            raise ValueError(f"unexpected curve group {group.key!r}")
        if group.key in self.done:
            raise ValueError(f"curve group {group.key!r} is already complete")
        ids = [str(row.get("question_id", "")) for row in rows]
        if (
            len(rows) != len(self.question_ids)
            or len(set(ids)) != len(ids)
            or tuple(ids) != self.question_ids
            or any(
                not self.row_validator(row, group, self.question_ids[index])
                for index, row in enumerate(rows)
            )
        ):
            raise ValueError(f"group {group.key!r} does not contain the exact question set")
        _append_transaction(self, self.columns, rows)
        self.done.add(group.key)

    def validate_complete(self) -> dict[str, int]:
        if self.done != set(self.groups):
            raise ValueError("curve.csv does not contain exactly the expected groups")
        # Re-open through a fresh checkpoint to validate the bytes actually on
        # disk, rather than trusting the in-memory state after appends.
        fresh = CurveCheckpoint(
            self.path, tuple(self.groups.values()), self.question_ids,
            columns=self.columns, row_group_key=self.row_group_key,
            row_validator=self.row_validator,
        )
        if fresh.done != set(self.groups) or fresh.repaired:
            raise ValueError("curve.csv failed its final group census")
        rows = len(self.groups) * len(self.question_ids)
        return {
            "expected_groups": len(self.groups),
            "actual_groups": len(fresh.done),
            "expected_questions_per_group": len(self.question_ids),
            "expected_rows": rows,
            "actual_rows": rows,
        }


def _row_group_key(row: Mapping[str, object]) -> str:
    try:
        return group_key(str(row["arm"]), int(row["budget_tokens"]))
    except (KeyError, TypeError, ValueError):
        return ""


__all__ = ["CurveCheckpoint", "ScoreCheckpoint"]
