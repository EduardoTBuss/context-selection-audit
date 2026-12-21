"""Frozen per-question splits and the manifest that makes them checkable.

``protocol.py`` already refuses a question that crosses splits. What it could not
do was say WHICH split a question belongs to, or prove that the answer did not
change between two runs. This module is that missing half.

Three properties, and each one exists because its absence is a known way to
publish a wrong number.

**Assignment is by hash, not by shuffle.** A seeded shuffle assigns split by
POSITION in a list, so adding one question to a dataset reshuffles every other
question. A hash of the question identity assigns each question independently:
new questions land wherever they land, and the questions already in ``train``
stay in ``train``. Reproducibility across dataset growth is not optional here,
because the whole point of item 9 is that a calibration set stays fixed.

**The manifest is hashed and verified on load.** A frozen split that can be
silently regenerated is not frozen, it is a suggestion. ``load_manifest``
recomputes the digest and refuses a file whose assignments were edited.

**Freezing refuses to overwrite.** Re-freezing after seeing a result is how a
test set becomes a validation set without anyone deciding to do it.

⚠️ Vocabulary divergence, declared rather than papered over: ``QuestionRecord``
uses ``train``/``dev``/``test`` while ``protocol.QuerySplitRecord`` uses
``train``/``validation``/``test``. They mean the same three things.
``PROTOCOL_NAME`` is the single translation point; nothing else may translate.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .frozen import (
    canonical_digest,
    refuse_existing,
    verify_recorded_digest,
    write_frozen_json,
)
from .protocol import QueryKey, QuerySplitRecord, validate_query_splits

SPLIT_NAMES: tuple[str, ...] = ("train", "dev", "test")

# The one place the two vocabularies meet. See the module docstring.
PROTOCOL_NAME: Mapping[str, str] = {"train": "train", "dev": "validation", "test": "test"}

# Declared default. Train is deliberately the smallest of the three: every label
# spent there counts against the supervision budget of section 44.3, and a
# calibrator that needs half the dataset is not a cheap calibrator.
DEFAULT_RATIOS: Mapping[str, float] = {"train": 0.2, "dev": 0.3, "test": 0.5}

_HASH_RESOLUTION = 1 << 32


def _bucket(query: QueryKey, salt: str) -> float:
    """A stable number in [0, 1) for one question, independent of every other.

    SHA-256 of an unambiguous joined identity. The separator matters: without it
    ``("ab", "c")`` and ``("a", "bc")`` would hash the same, and two different
    questions could be forced into the same bucket by a naming coincidence.
    """
    material = "\x1f".join((salt, query.dataset_id, query.dataset_revision, query.question_id))
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / _HASH_RESOLUTION


def _validated_ratios(ratios: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError(f"ratios must cover exactly {SPLIT_NAMES}, got {sorted(ratios)}")
    if any(value <= 0 for value in ratios.values()):
        raise ValueError("every split must get a positive share")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {total}")
    # Fixed order, so the cumulative boundaries do not depend on dict ordering.
    return tuple((name, float(ratios[name])) for name in SPLIT_NAMES)


def assign_split(
    query: QueryKey,
    *,
    salt: str,
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
) -> str:
    """Which split this question belongs to. Pure, and free of any label.

    It reads the question's IDENTITY only - never its text, never its features,
    never its gold set. A split that depended on difficulty would stratify the
    evaluation by accident and nobody would see it in the numbers.
    """
    if not salt.strip():
        raise ValueError("a split needs a declared salt; an undeclared one cannot be rerun")
    position = _bucket(query, salt)
    cumulative = 0.0
    for name, share in _validated_ratios(ratios):
        cumulative += share
        if position < cumulative:
            return name
    return SPLIT_NAMES[-1]  # only reachable through floating-point rounding


@dataclass(frozen=True)
class SplitManifest:
    """A frozen assignment, plus everything needed to recompute and check it."""

    dataset_id: str
    dataset_revision: str
    salt: str
    ratios: Mapping[str, float]
    assignments: Mapping[str, str]
    """question_id -> split name. The authoritative record."""

    def __post_init__(self) -> None:
        if not self.assignments:
            raise ValueError("a split manifest must not be empty")
        unknown = set(self.assignments.values()) - set(SPLIT_NAMES)
        if unknown:
            raise ValueError(f"unknown split names in manifest: {sorted(unknown)}")
        _validated_ratios(self.ratios)

    @property
    def digest(self) -> str:
        """SHA-256 of the assignment block, in a canonical serialization.

        Canonical means sorted keys and no whitespace: two manifests with the
        same content must have the same digest even if one was written by a
        different json dump.
        """
        return canonical_digest(
            {
                "dataset_id": self.dataset_id,
                "dataset_revision": self.dataset_revision,
                "salt": self.salt,
                "ratios": {name: self.ratios[name] for name in SPLIT_NAMES},
                "assignments": dict(sorted(self.assignments.items())),
            }
        )

    @property
    def counts(self) -> dict[str, int]:
        return {
            name: sum(1 for value in self.assignments.values() if value == name)
            for name in SPLIT_NAMES
        }

    def split_of(self, question_id: str) -> str:
        try:
            return self.assignments[question_id]
        except KeyError:
            raise KeyError(
                f"{question_id!r} is not in the frozen manifest. A question that "
                "appeared after the freeze may not be assigned on the fly: that would "
                "make the split depend on when the code ran."
            ) from None

    def question_ids(self, split: str) -> tuple[str, ...]:
        if split not in SPLIT_NAMES:
            raise ValueError(f"split must be one of {SPLIT_NAMES}")
        return tuple(sorted(q for q, s in self.assignments.items() if s == split))

    def protocol_records(self) -> tuple[QuerySplitRecord, ...]:
        """Hand the assignment to the guardrails that already exist.

        ``validate_query_splits`` is the fail-closed check for a question
        crossing splits. Routing the manifest through it means the two halves
        cannot disagree.
        """
        return tuple(
            QuerySplitRecord(
                query=QueryKey(self.dataset_id, self.dataset_revision, question_id),
                split=PROTOCOL_NAME[split],  # type: ignore[arg-type]
            )
            for question_id, split in sorted(self.assignments.items())
        )

    def describe(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_revision": self.dataset_revision,
            "salt": self.salt,
            "ratios": {name: self.ratios[name] for name in SPLIT_NAMES},
            "n_questions": len(self.assignments),
            "counts": self.counts,
            "assignment_method": (
                "SHA-256 of (salt, dataset_id, dataset_revision, question_id). "
                "Per-question and independent, so adding questions never moves the "
                "questions already assigned."
            ),
            "reads_no_label": True,
            "digest_sha256": self.digest,
            "assignments": dict(sorted(self.assignments.items())),
        }


def build_manifest(
    question_ids: Iterable[str],
    *,
    dataset_id: str,
    dataset_revision: str,
    salt: str,
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
) -> SplitManifest:
    """Assign every question, then check the result against the guardrails."""
    ids = list(dict.fromkeys(question_ids))  # de-duplicate, keep first-seen order
    if not ids:
        raise ValueError("cannot freeze a split over zero questions")
    assignments = {
        question_id: assign_split(
            QueryKey(dataset_id, dataset_revision, question_id), salt=salt, ratios=ratios
        )
        for question_id in ids
    }
    manifest = SplitManifest(
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
        salt=salt,
        ratios=ratios,
        assignments=assignments,
    )
    validate_query_splits(manifest.protocol_records())
    return manifest


def freeze_manifest(manifest: SplitManifest, path: str | Path, *, overwrite: bool = False) -> Path:
    """Write the manifest, refusing to silently replace a frozen one."""
    target = Path(path)
    if not overwrite:
        refuse_existing(
            target,
            f"{target} already holds a frozen split. Overwriting it after seeing a "
            "result is how a test set quietly becomes a validation set; pass "
            "overwrite=True only with a dated note saying why.",
        )
    return write_frozen_json(manifest.describe(), target)


def load_manifest(path: str | Path) -> SplitManifest:
    """Read a frozen split and REFUSE it if its recorded digest no longer holds."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = SplitManifest(
        dataset_id=payload["dataset_id"],
        dataset_revision=payload["dataset_revision"],
        salt=payload["salt"],
        ratios=payload["ratios"],
        assignments=payload["assignments"],
    )
    verify_recorded_digest(
        path=path,
        recorded=payload.get("digest_sha256"),
        recomputed=manifest.digest,
        what="split manifest",
        consequence=(
            "The assignments were edited after the freeze, and no result computed "
            "from it is valid."
        ),
    )
    return manifest


def partition(
    question_ids: Sequence[str], manifest: SplitManifest
) -> dict[str, tuple[str, ...]]:
    """Group the questions actually in hand by their FROZEN split.

    Anything absent from the manifest raises rather than defaulting, because a
    question with no frozen split is a question whose split would be decided by
    whoever ran the code last.
    """
    grouped: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for question_id in question_ids:
        grouped[manifest.split_of(question_id)].append(question_id)
    return {name: tuple(values) for name, values in grouped.items()}
