"""Item 13 evaluation manifest: which MuSiQue questions are evaluated (F4a, M2).

The role ``artifacts/splits/hotpotqa_splits.json`` plays for HotpotQA, played
for the MuSiQue transfer run, with one difference that is the point of it: the
split is NOT a hash draw. Pre-registration section 3.1 fixes it by identity -
the 50 questions inspected on 2026-09-19 (``artifacts/musique/musique_features
.csv``) are burned and go to ``dev`` (smoke only); every other question of the
declared file goes to ``test`` (the confirmatory set). There is no ``train``:
section 7 forbids fitting anything on MuSiQue.

Same discipline as ``splits.py``, from the same code (``evaluation.frozen``):
the digest is recomputed on load and an edited file is refused; freezing
refuses to overwrite. Freezing reads the source file's ``id`` field only -
never text, never ``paragraphs``, never ``is_supporting``.

Gate 2 of the analysis plan checks the exclusion BY ID, so the excluded list is
stored explicitly, sorted, and covered by the digest.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from ..data.musique import DATASET_ID, question_id
from ..data.musique_source import (
    MUSIQUE_EVAL_FILENAME,
    MUSIQUE_REPOSITORY,
    MUSIQUE_REVISION,
    iter_eval_rows,
)
from .frozen import canonical_digest, refuse_existing, verify_recorded_digest, write_frozen_json
from .splits import SPLIT_NAMES

MANIFEST_KIND = "item13-musique-evaluation-manifest"
MANIFEST_FILENAME = "manifest.json"
BURNED_SPLIT = "dev"
EVALUATED_SPLIT = "test"
EVAL_SPLITS: tuple[str, ...] = (BURNED_SPLIT, EVALUATED_SPLIT)


@dataclass(frozen=True)
class MusiqueEvalManifest:
    """The frozen item-13 assignment, plus everything needed to check it."""

    dataset_id: str
    repository: str
    dataset_revision: str
    source_file: str
    source_sha256: str
    excluded_question_ids: tuple[str, ...]
    """The burned questions, sorted. They are ``dev``; nothing else is."""
    assignments: Mapping[str, str]
    """question_id -> ``dev`` | ``test``. The authoritative record."""

    def __post_init__(self) -> None:
        if not self.assignments:
            raise ValueError("an evaluation manifest must not be empty")
        unknown = set(self.assignments.values()) - set(EVAL_SPLITS)
        if unknown:
            raise ValueError(f"item 13 assigns only {EVAL_SPLITS}; got {sorted(unknown)}")
        excluded = self.excluded_question_ids
        if not excluded:
            raise ValueError("the burned set must be declared, not empty")
        if list(excluded) != sorted(set(excluded)):
            raise ValueError("excluded_question_ids must be sorted and unique")
        burned = {q for q, split in self.assignments.items() if split == BURNED_SPLIT}
        if burned != set(excluded):
            raise ValueError(
                "the dev split must be exactly the excluded questions: "
                f"{len(burned - set(excluded))} extra, {len(set(excluded) - burned)} missing"
            )

    @property
    def digest(self) -> str:
        """SHA-256 of every field above, in canonical JSON."""
        return canonical_digest(
            {
                "dataset_id": self.dataset_id,
                "repository": self.repository,
                "dataset_revision": self.dataset_revision,
                "source_file": self.source_file,
                "source_sha256": self.source_sha256,
                "excluded_question_ids": list(self.excluded_question_ids),
                "assignments": dict(sorted(self.assignments.items())),
            }
        )

    @property
    def counts(self) -> dict[str, int]:
        """Over the project's full vocabulary, so ``train`` reads an explicit 0."""
        return {
            name: sum(1 for value in self.assignments.values() if value == name)
            for name in SPLIT_NAMES
        }

    def split_of(self, question_id: str) -> str:
        try:
            return self.assignments[question_id]
        except KeyError:
            raise KeyError(
                f"{question_id!r} is not in the frozen item-13 evaluation manifest; a "
                "question may not be assigned on the fly."
            ) from None

    def question_ids(self, split: str) -> tuple[str, ...]:
        if split not in SPLIT_NAMES:
            raise ValueError(f"split must be one of {SPLIT_NAMES}")
        return tuple(sorted(q for q, s in self.assignments.items() if s == split))

    def describe(self) -> dict[str, object]:
        return {
            "manifest_kind": MANIFEST_KIND,
            "dataset_id": self.dataset_id,
            "repository": self.repository,
            "dataset_revision": self.dataset_revision,
            "source_file": self.source_file,
            "source_sha256": self.source_sha256,
            "n_questions": len(self.assignments),
            "counts": self.counts,
            "assignment_rule": (
                f"'{BURNED_SPLIT}' = the questions listed in excluded_question_ids "
                f"(burned, smoke only); '{EVALUATED_SPLIT}' = every other question of "
                "source_file. No train split (pre-registration section 7)."
            ),
            "reads_no_label": True,
            "digest_sha256": self.digest,
            "excluded_question_ids": list(self.excluded_question_ids),
            "assignments": dict(sorted(self.assignments.items())),
        }


def build_eval_manifest(
    question_ids: Iterable[str],
    *,
    excluded: Iterable[str],
    source_sha256: str,
    dataset_revision: str = MUSIQUE_REVISION,
    source_file: str = MUSIQUE_EVAL_FILENAME,
    repository: str = MUSIQUE_REPOSITORY,
) -> MusiqueEvalManifest:
    """Assign every question: excluded -> ``dev``, the rest -> ``test``.

    Refuses a duplicated question id in the source and an excluded id that the
    source does not contain: either would make "the set evaluated is the file
    minus the burned 50" (gate 2) false without anyone noticing.
    """
    ids = list(question_ids)
    if len(ids) != len(set(ids)):
        raise ValueError("the source file repeats a question id; refusing to freeze")
    burned = sorted(set(excluded))
    missing = sorted(set(burned) - set(ids))
    if missing:
        raise ValueError(
            f"{len(missing)} excluded question(s) are not in the source file, e.g. "
            f"{missing[:3]}; the exclusion list and the file disagree"
        )
    burned_set = set(burned)
    return MusiqueEvalManifest(
        dataset_id=DATASET_ID,
        repository=repository,
        dataset_revision=dataset_revision,
        source_file=source_file,
        source_sha256=source_sha256,
        excluded_question_ids=tuple(burned),
        assignments={
            qid: BURNED_SPLIT if qid in burned_set else EVALUATED_SPLIT for qid in ids
        },
    )


def eval_question_ids(path: str | Path, *, expected_sha256: str) -> list[str]:
    """Question ids of the declared file, in file order. Reads ``id`` only."""
    return [question_id(row) for row in iter_eval_rows(path, expected_sha256=expected_sha256)]


def read_excluded_ids(features_csv: str | Path) -> tuple[str, ...]:
    """Distinct ``question_id`` values of the item-5 feature table, first-seen order.

    Reads that one column; the table's features and ``is_gold`` are not touched.
    """
    with Path(features_csv).open("r", newline="", encoding="utf-8") as handle:
        ids = [row["question_id"] for row in csv.DictReader(handle)]
    return tuple(dict.fromkeys(ids))


def freeze_eval_manifest(manifest: MusiqueEvalManifest, path: str | Path) -> Path:
    """Write the manifest. There is no overwrite: item 13 freezes once."""
    target = Path(path)
    refuse_existing(
        target,
        f"{target} already holds the frozen item-13 evaluation manifest. Refreezing "
        "after the pre-registration is how the burned set quietly moves.",
    )
    return write_frozen_json(manifest.describe(), target)


def load_eval_manifest(path: str | Path) -> MusiqueEvalManifest:
    """Read the frozen manifest and REFUSE it if anything recorded no longer holds."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("manifest_kind") != MANIFEST_KIND:
        raise ValueError(f"{path} is not an item-13 evaluation manifest")
    manifest = MusiqueEvalManifest(
        dataset_id=payload["dataset_id"],
        repository=payload["repository"],
        dataset_revision=payload["dataset_revision"],
        source_file=payload["source_file"],
        source_sha256=payload["source_sha256"],
        excluded_question_ids=tuple(payload["excluded_question_ids"]),
        assignments=payload["assignments"],
    )
    verify_recorded_digest(
        path=path,
        recorded=payload.get("digest_sha256"),
        recomputed=manifest.digest,
        what="evaluation manifest",
        consequence="It was edited after the freeze; nothing computed from it is valid.",
    )
    derived = {"n_questions": len(manifest.assignments), "counts": manifest.counts}
    recorded = {key: payload.get(key) for key in derived}
    if recorded != derived:
        raise ValueError(f"evaluation manifest {path}: recorded {recorded} != derived {derived}")
    return manifest


__all__ = [
    "BURNED_SPLIT",
    "EVALUATED_SPLIT",
    "EVAL_SPLITS",
    "MANIFEST_FILENAME",
    "MANIFEST_KIND",
    "MusiqueEvalManifest",
    "build_eval_manifest",
    "eval_question_ids",
    "freeze_eval_manifest",
    "load_eval_manifest",
    "read_excluded_ids",
]
