"""The two ``DatasetSource`` implementations of the feature-cache builder.

Each one only DELEGATES to its adapter (``data.hotpotqa``, ``data.musique``) and
its frozen split. No formula lives here: the paragraph string, the question id
and the record are the adapter's own functions, by import (FONTE ÚNICA).

HotpotQA reproduces the item-11 builder exactly: ``load_dataset`` of the
distractor ``validation`` split, the item-9 split manifest, ``GoldNotInPool``
as the one skippable condition.

MuSiQue reads through the item-13 loader (declared file only, SHA-256 checked
against the frozen evaluation manifest before the first row) and the item-13
evaluation manifest. A question with no supporting paragraph is the skippable
condition; the builder counts it (pre-registration 3.1: descartes contados).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fuzzy_context.data import hotpotqa, musique
from fuzzy_context.data.musique_source import (
    MUSIQUE_REPOSITORY,
    MUSIQUE_REVISION,
    eval_file_sha256,
    iter_eval_rows,
    refuse_undeclared_file,
)
from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.evaluation.musique_eval import MusiqueEvalManifest, load_eval_manifest
from fuzzy_context.evaluation.splits import SplitManifest, load_manifest

HOTPOTQA_REPOSITORY = "hotpotqa/hotpot_qa"
HOTPOTQA_CONFIGURATION = "distractor"
HOTPOTQA_SPLIT = "validation"


def _load_hotpotqa_rows() -> Iterable[Mapping[str, object]]:
    from datasets import load_dataset  # lazy: heavy import, offline cache only

    return load_dataset(HOTPOTQA_REPOSITORY, HOTPOTQA_CONFIGURATION, split=HOTPOTQA_SPLIT)


class NoSupportingParagraph(ValueError):
    """A MuSiQue row none of whose paragraphs is supporting: skipped and counted."""


@dataclass(frozen=True)
class HotpotQASource:
    split_manifest: SplitManifest
    split_manifest_path: Path
    rows_factory: Callable[[], Iterable[Mapping[str, object]]] = field(
        default=_load_hotpotqa_rows
    )

    @property
    def dataset_id(self) -> str:
        return hotpotqa.DATASET_ID

    @property
    def gold_not_in_pool(self) -> type[Exception]:
        return hotpotqa.GoldNotInPool

    def iter_rows(self) -> Iterable[Mapping[str, object]]:
        return self.rows_factory()

    def question_id(self, row: Mapping[str, object]) -> str:
        return hotpotqa.question_id(row)

    def question_text(self, row: Mapping[str, object]) -> str:
        return str(row["question"])

    def paragraph_texts(self, row: Mapping[str, object]) -> list[str]:
        return hotpotqa.paragraph_texts(row)

    def build_record(
        self,
        row: Mapping[str, object],
        *,
        split: str,
        count_tokens: Callable[[str], int],
        budget_tokens: int,
        feature_names: Sequence[str],
        extras: Mapping[str, object],
    ) -> QuestionRecord:
        return hotpotqa.build_record(
            row,  # type: ignore[arg-type]
            split=split,
            count_tokens=count_tokens,
            budget_tokens=budget_tokens,
            feature_names=feature_names,
            extras=extras,
        )

    def describe(self) -> dict[str, object]:
        return {
            "repository": HOTPOTQA_REPOSITORY,
            "configuration": HOTPOTQA_CONFIGURATION,
            "split": HOTPOTQA_SPLIT,
        }


@dataclass(frozen=True)
class MusiqueSource:
    eval_file: Path
    split_manifest: MusiqueEvalManifest
    split_manifest_path: Path

    def __post_init__(self) -> None:
        refuse_undeclared_file(self.eval_file)
        if self.split_manifest.dataset_revision != MUSIQUE_REVISION:
            raise ValueError(
                f"evaluation manifest is for revision {self.split_manifest.dataset_revision}, "
                f"item 13 is pinned to {MUSIQUE_REVISION}"
            )
        if self.split_manifest.source_file != self.eval_file.name:
            raise ValueError("evaluation manifest and eval file name disagree")

    @property
    def dataset_id(self) -> str:
        return musique.DATASET_ID

    @property
    def gold_not_in_pool(self) -> type[Exception]:
        return NoSupportingParagraph

    def iter_rows(self) -> Iterable[Mapping[str, object]]:
        return iter_eval_rows(self.eval_file, expected_sha256=self.split_manifest.source_sha256)

    def question_id(self, row: Mapping[str, object]) -> str:
        return musique.question_id(row)

    def question_text(self, row: Mapping[str, object]) -> str:
        return str(row["question"])

    def paragraph_texts(self, row: Mapping[str, object]) -> list[str]:
        return musique.paragraph_texts(row)

    def build_record(
        self,
        row: Mapping[str, object],
        *,
        split: str,
        count_tokens: Callable[[str], int],
        budget_tokens: int,
        feature_names: Sequence[str],
        extras: Mapping[str, object],
    ) -> QuestionRecord:
        record = musique.build_record(
            row,  # type: ignore[arg-type]
            split=split,
            count_tokens=count_tokens,
            budget_tokens=budget_tokens,
            feature_names=feature_names,
            extras=extras,
        )
        if not record.gold_chunk_ids:
            raise NoSupportingParagraph(record.question_id)
        return record

    def describe(self) -> dict[str, object]:
        return {
            "repository": MUSIQUE_REPOSITORY,
            "revision": self.split_manifest.dataset_revision,
            "file": self.split_manifest.source_file,
            "file_sha256": self.split_manifest.source_sha256,
        }


def hotpotqa_source(splits_path: Path) -> HotpotQASource:
    return HotpotQASource(split_manifest=load_manifest(splits_path), split_manifest_path=splits_path)


def musique_source(splits_path: Path, eval_file: Path) -> MusiqueSource:
    """Build the source and verify the file bytes NOW, before any model is loaded."""
    source = MusiqueSource(
        eval_file=eval_file,
        split_manifest=load_eval_manifest(splits_path),
        split_manifest_path=splits_path,
    )
    actual = eval_file_sha256(eval_file)
    if actual != source.split_manifest.source_sha256:
        raise ValueError(
            f"{eval_file} has SHA-256 {actual}; the evaluation manifest froze "
            f"{source.split_manifest.source_sha256}"
        )
    return source


__all__ = [
    "HOTPOTQA_CONFIGURATION",
    "HOTPOTQA_REPOSITORY",
    "HOTPOTQA_SPLIT",
    "HotpotQASource",
    "MusiqueSource",
    "NoSupportingParagraph",
    "hotpotqa_source",
    "musique_source",
]
