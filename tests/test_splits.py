"""Frozen splits stay label-blind, append-stable, and tamper-evident.

These tests pin item 9's central invariant: a question's partition is a pure
function of its declared identity, ratios, and salt.  Growing a dataset must
not reshuffle old questions, and a frozen manifest must fail closed if edited.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from fuzzy_context.evaluation.protocol import QueryKey, validate_query_splits
from fuzzy_context.evaluation.splits import (
    DEFAULT_RATIOS,
    PROTOCOL_NAME,
    SPLIT_NAMES,
    assign_split,
    build_manifest,
    freeze_manifest,
    load_manifest,
    partition,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DATASET = "synthetic-qa"
_REVISION = "sha256:fixture-v1"
_SALT = "item-9-preregistered-salt"


def question_ids(n: int, *, start: int = 0) -> list[str]:
    return [f"question-{index:06d}" for index in range(start, start + n)]


@pytest.fixture
def writable_test_directory() -> Iterator[Path]:
    """A sandbox-local alternative to pytest's user-profile temp directory."""
    path = _PROJECT_ROOT / "tests" / ".runtime" / str(uuid.uuid4())
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path)
        try:
            path.parent.rmdir()
        except OSError:
            # Parallel tests may still own siblings under the shared parent.
            pass


def test_adding_questions_moves_zero_existing_assignments() -> None:
    # Hash assignment is per identity.  A seeded shuffle would fail this test
    # because appending 500 questions would change positions in the old cohort.
    original_ids = question_ids(2_000)
    original = build_manifest(
        original_ids, dataset_id=_DATASET, dataset_revision=_REVISION, salt=_SALT
    )
    grown = build_manifest(
        original_ids + question_ids(500, start=2_000),
        dataset_id=_DATASET,
        dataset_revision=_REVISION,
        salt=_SALT,
    )

    moved = {
        question_id
        for question_id in original_ids
        if original.assignments[question_id] != grown.assignments[question_id]
    }
    assert moved == set()


def test_large_hash_sample_approximately_respects_declared_ratios() -> None:
    manifest = build_manifest(
        question_ids(20_000),
        dataset_id=_DATASET,
        dataset_revision=_REVISION,
        salt=_SALT,
    )

    # Hash buckets are uniform samples, not quota allocation.  Two percentage
    # points is over five standard deviations even for the noisiest 50% split
    # at n=20,000, while remaining robust to the fixed deterministic sample.
    tolerance = 0.02
    for split_name, expected_ratio in DEFAULT_RATIOS.items():
        observed_ratio = manifest.counts[split_name] / len(manifest.assignments)
        assert observed_ratio == pytest.approx(expected_ratio, abs=tolerance)


def test_assignment_api_accepts_identity_but_no_text_features_or_gold() -> None:
    signature = inspect.signature(assign_split)
    assert tuple(signature.parameters) == ("query", "salt", "ratios")
    assert tuple(inspect.signature(QueryKey).parameters) == (
        "dataset_id",
        "dataset_revision",
        "question_id",
    )
    forbidden = {"text", "question", "features", "gold", "answer", "label"}
    assert forbidden.isdisjoint(signature.parameters)
    assert forbidden.isdisjoint(inspect.signature(QueryKey).parameters)


def test_dataset_and_revision_are_independent_parts_of_question_identity() -> None:
    ids = question_ids(200)

    baseline = [
        assign_split(QueryKey("dataset-a", "revision-a", qid), salt=_SALT)
        for qid in ids
    ]
    other_dataset = [
        assign_split(QueryKey("dataset-b", "revision-a", qid), salt=_SALT)
        for qid in ids
    ]
    other_revision = [
        assign_split(QueryKey("dataset-a", "revision-b", qid), salt=_SALT)
        for qid in ids
    ]

    # Identity components are hashed, rather than ignored.  We compare a cohort
    # because no hash-based partition promises one particular ID must move.
    assert baseline != other_dataset
    assert baseline != other_revision


def test_different_salts_produce_different_partitions_and_blank_salt_is_refused() -> None:
    ids = question_ids(200)
    first = build_manifest(
        ids, dataset_id=_DATASET, dataset_revision=_REVISION, salt="experiment-a"
    )
    second = build_manifest(
        ids, dataset_id=_DATASET, dataset_revision=_REVISION, salt="experiment-b"
    )

    assert first.assignments != second.assignments
    for blank in ("", " ", "\t\n"):
        with pytest.raises(ValueError, match="declared salt"):
            assign_split(QueryKey(_DATASET, _REVISION, "q1"), salt=blank)


def test_different_revisions_produce_different_frozen_partitions() -> None:
    ids = question_ids(500)
    old = build_manifest(
        ids, dataset_id=_DATASET, dataset_revision="revision-1", salt=_SALT
    )
    new = build_manifest(
        ids, dataset_id=_DATASET, dataset_revision="revision-2", salt=_SALT
    )

    assert old.assignments != new.assignments
    assert old.digest != new.digest


def test_load_manifest_rejects_hand_edited_assignment_block(
    writable_test_directory: Path,
) -> None:
    manifest = build_manifest(
        question_ids(20), dataset_id=_DATASET, dataset_revision=_REVISION, salt=_SALT
    )
    path = freeze_manifest(manifest, writable_test_directory / "split.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    question_id = next(iter(payload["assignments"]))
    previous = payload["assignments"][question_id]
    payload["assignments"][question_id] = next(
        name for name in SPLIT_NAMES if name != previous
    )
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match its own digest"):
        load_manifest(path)


def test_freeze_refuses_overwrite_unless_explicitly_authorized(
    writable_test_directory: Path,
) -> None:
    path = writable_test_directory / "split.json"
    first = build_manifest(
        question_ids(20), dataset_id=_DATASET, dataset_revision=_REVISION, salt="first"
    )
    replacement = build_manifest(
        question_ids(20), dataset_id=_DATASET, dataset_revision=_REVISION, salt="replacement"
    )
    freeze_manifest(first, path)

    with pytest.raises(FileExistsError, match="already holds a frozen split"):
        freeze_manifest(replacement, path)
    assert load_manifest(path).digest == first.digest

    freeze_manifest(replacement, path, overwrite=True)
    assert load_manifest(path).digest == replacement.digest


def test_protocol_records_use_the_single_declared_dev_translation() -> None:
    manifest = build_manifest(
        question_ids(200), dataset_id=_DATASET, dataset_revision=_REVISION, salt=_SALT
    )
    records = manifest.protocol_records()
    validated = validate_query_splits(records)

    assert PROTOCOL_NAME == {"train": "train", "dev": "validation", "test": "test"}
    assert len(validated) == len(manifest.assignments)
    for record in records:
        frozen_name = manifest.assignments[record.query.question_id]
        assert record.split == PROTOCOL_NAME[frozen_name]


def test_partition_refuses_question_missing_from_frozen_manifest() -> None:
    manifest = build_manifest(
        ["known"], dataset_id=_DATASET, dataset_revision=_REVISION, salt=_SALT
    )

    with pytest.raises(KeyError, match="not in the frozen manifest"):
        partition(["known", "arrived-after-freeze"], manifest)


def test_manifest_digest_is_identical_in_a_fresh_process() -> None:
    ids = question_ids(250)
    local = build_manifest(
        ids, dataset_id=_DATASET, dataset_revision=_REVISION, salt=_SALT
    )
    code = (
        "from fuzzy_context.evaluation.splits import build_manifest; "
        f"ids={[*ids]!r}; "
        f"m=build_manifest(ids,dataset_id={_DATASET!r},"
        f"dataset_revision={_REVISION!r},salt={_SALT!r}); "
        "print(m.digest)"
    )
    environment = {
        **os.environ,
        "PYTHONPATH": str(_PROJECT_ROOT / "src"),
        # A different randomized hash seed proves Python's process-local hash
        # is not part of either assignment or canonical manifest serialization.
        "PYTHONHASHSEED": "8675309",
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(_PROJECT_ROOT),
        env=environment,
        timeout=5,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == local.digest
