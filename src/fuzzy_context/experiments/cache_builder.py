"""The feature-cache writer, for any dataset that satisfies ``DatasetSource``.

Extracted from ``scripts/build_feature_cache.py`` (item 13, F4a, M3). The loop,
the column list and the one ``writerow`` are the item-11 builder's, unchanged:
for HotpotQA the bytes written must be identical to the frozen cache. What a
dataset contributes is behind ``DatasetSource`` (``experiments.cache_sources``).

Models are INJECTED (``BuildModels``): this module never loads a tokenizer or a
dense encoder, so it runs offline in the suite with a word counter and a fake
scorer, and the script is the only place a real model is constructed.

Two structural guarantees, both inherited from the item-11 builder:

* ``token_cost`` is not cached (D7); the reader recomputes it per budget.
* ``is_gold`` is written in its own column from ``QuestionRecord``; the
  ``CandidateChunk`` never carries it, and ``schemas.py`` would refuse it.

Item-13 additions: ``only_split`` restricts the pass to one frozen split, and
rows of any other split are skipped BEFORE their paragraphs, features or
labels are touched (the MuSiQue ``test`` set stays unseen during the ``dev``
smoke); a question id seen twice in the source is refused; the gold-count
census per question is reported (analysis-plan gate 11).
"""

from __future__ import annotations

import csv
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from fuzzy_context.data.dense_provider import DenseScorer
from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.evaluation.split_lookup import SplitLookup
from fuzzy_context.evaluation.splits import SPLIT_NAMES
from fuzzy_context.features import REGISTRY
from fuzzy_context.features.dense import DENSE_SCORE_EXTRA
from fuzzy_context.models.features import FEATURE_NAMES, STATIC_FEATURE_NAMES

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"

# The budget the pool is BUILT with. It only reaches ``token_cost``, which the
# cache discards, so it cannot leak into a cached column; it is recorded in the
# manifest anyway, because a reader that ever caches a budget-dependent feature
# has to be able to tell which budget it came from.
BUILD_BUDGET_TOKENS = 2048

CACHE_COLUMNS = (
    "question_id",
    "split",
    "question",
    "chunk_id",
    "pool_index",
    "text",
    "token_count",
    *STATIC_FEATURE_NAMES,
    "is_gold",
)


class DatasetSource(Protocol):
    """Everything the builder needs from one dataset, and nothing more."""

    @property
    def dataset_id(self) -> str: ...

    @property
    def split_manifest(self) -> SplitLookup: ...

    @property
    def split_manifest_path(self) -> Path: ...

    @property
    def gold_not_in_pool(self) -> type[Exception]:
        """The ONE exception meaning "skip this row, count it"; all else propagates."""
        ...

    def iter_rows(self) -> Iterable[Mapping[str, object]]: ...

    def question_id(self, row: Mapping[str, object]) -> str: ...

    def question_text(self, row: Mapping[str, object]) -> str: ...

    def paragraph_texts(self, row: Mapping[str, object]) -> list[str]: ...

    def build_record(
        self,
        row: Mapping[str, object],
        *,
        split: str,
        count_tokens: Callable[[str], int],
        budget_tokens: int,
        feature_names: Sequence[str],
        extras: Mapping[str, object],
    ) -> QuestionRecord: ...

    def describe(self) -> dict[str, object]:
        """The ``dataset`` block of the cache manifest (repository, revision, ...)."""
        ...


@dataclass(frozen=True)
class BuildModels:
    """The two models a pass needs, constructed by the caller."""

    count_tokens: Callable[[str], int]
    dense: DenseScorer
    tokenizer_id: str


# The dataset whose cache manifest predates item 13 and keeps its name: items
# 11/12 read ``<cache dir>/manifest.json`` to verify the HotpotQA cache hash.
_LEGACY_MANIFEST_DATASET = "hotpotqa"


def cache_filename(dataset_id: str) -> str:
    return f"{dataset_id}_feature_cache.csv"


def manifest_filename(dataset_id: str) -> str:
    """``manifest.json`` for HotpotQA (unchanged), ``<dataset>_manifest.json`` otherwise.

    Distinct names so that building the MuSiQue cache into ``artifacts/cache``
    can never overwrite the manifest that pins the frozen HotpotQA cache.
    """
    if dataset_id == _LEGACY_MANIFEST_DATASET:
        return "manifest.json"
    return f"{dataset_id}_manifest.json"


def build(
    source: DatasetSource,
    *,
    out_dir: Path,
    models: BuildModels,
    limit: int | None,
    progress_every: int,
    only_split: str | None = None,
) -> dict[str, object]:
    """One pass over ``source``: write ``<out_dir>/<dataset>_feature_cache.csv``.

    ``limit`` caps the number of questions WRITTEN (as before). Returns the
    summary block of the cache manifest.
    """
    if only_split is not None and only_split not in SPLIT_NAMES:
        raise ValueError(f"only_split must be one of {SPLIT_NAMES}, got {only_split!r}")
    manifest = source.split_manifest
    in_scope_total = (
        manifest.counts[only_split] if only_split is not None else sum(manifest.counts.values())
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / cache_filename(source.dataset_id)

    written = 0
    skipped_no_gold = 0
    skipped_not_in_manifest = 0
    skipped_other_split = 0
    in_scope_seen = 0
    stopped_by_limit = False
    seen: set[str] = set()
    gold_census: Counter[int] = Counter()
    started = time.time()
    # An empty requested split reads no row at all.
    rows = iter(()) if only_split is not None and in_scope_total == 0 else source.iter_rows()
    with cache_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CACHE_COLUMNS))
        writer.writeheader()
        for row in rows:
            if limit is not None and written >= limit:
                stopped_by_limit = True
                break
            question_id = source.question_id(row)
            if question_id in seen:
                raise ValueError(f"{question_id!r} appears twice in the source")
            seen.add(question_id)
            try:
                split = manifest.split_of(question_id)
            except KeyError:
                skipped_not_in_manifest += 1
                continue
            if only_split is not None and split != only_split:
                # Skipped on identity alone: no text, feature or label is read.
                skipped_other_split += 1
                continue
            in_scope_seen += 1
            # With --only-split, the last question of the split ends the pass:
            # no further row of any other split is even parsed.
            scope_done = only_split is not None and in_scope_seen == in_scope_total

            texts = source.paragraph_texts(row)
            extras = {DENSE_SCORE_EXTRA: models.dense.score(source.question_text(row), texts)}
            try:
                record = source.build_record(
                    row,
                    split=split,
                    count_tokens=models.count_tokens,
                    budget_tokens=BUILD_BUDGET_TOKENS,
                    feature_names=FEATURE_NAMES,
                    extras=extras,
                )
            except source.gold_not_in_pool:
                skipped_no_gold += 1
                if scope_done:
                    break
                continue

            for index, chunk in enumerate(record.pool):
                writer.writerow(
                    {
                        "question_id": record.question_id,
                        "split": record.split,
                        "question": record.question,
                        "chunk_id": chunk.chunk_id,
                        "pool_index": index,
                        "text": chunk.text,
                        "token_count": chunk.token_count,
                        **{name: chunk.feature(name) for name in STATIC_FEATURE_NAMES},
                        # Evaluator-side, in its own column. The loader keeps it
                        # out of CandidateChunk; schemas.py would refuse it anyway.
                        "is_gold": int(record.is_gold(chunk.chunk_id)),
                    }
                )
            written += 1
            gold_census[record.n_gold] += 1
            if progress_every and written % progress_every == 0:
                rate = written / max(time.time() - started, 1e-9)
                print(
                    f"  {written} questions cached ({rate:.1f}/s)",
                    file=sys.stderr,
                    flush=True,
                )
            if scope_done:
                break

    return {
        "dataset_id": source.dataset_id,
        "cache_path": str(cache_path),
        "only_split": only_split,
        "limit": limit,
        "questions_cached": written,
        "skipped_gold_not_in_pool": skipped_no_gold,
        "skipped_absent_from_split_manifest": skipped_not_in_manifest,
        "skipped_other_split": skipped_other_split,
        # None when a --limit stopped the pass: completeness is then not claimed.
        "manifest_questions_absent_from_source": (
            None if stopped_by_limit else in_scope_total - in_scope_seen
        ),
        "gold_chunks_census": {str(n): gold_census[n] for n in sorted(gold_census)},
        "elapsed_seconds": round(time.time() - started, 1),
        "dense_model": models.dense.identity,
        "tokenizer_id": models.tokenizer_id,
        "build_budget_tokens": BUILD_BUDGET_TOKENS,
        "cached_features": list(STATIC_FEATURE_NAMES),
        "recomputed_per_budget": ["token_cost"],
        "feature_declarations": REGISTRY.describe(list(FEATURE_NAMES)),
    }


def cache_manifest(
    source: DatasetSource,
    summary: Mapping[str, object],
    *,
    environment: Mapping[str, object],
    sha256_of: Callable[[Path], str],
) -> dict[str, object]:
    """The manifest written next to the cache: provenance, summary and hashes."""
    cache_path = Path(str(summary["cache_path"]))
    return {
        "artefact_kind": "feature cache - NOT an experimental result",
        "dataset": source.describe(),
        "splits_manifest": {
            "path": source.split_manifest_path.as_posix(),
            "sha256": sha256_of(source.split_manifest_path),
            "digest_sha256": source.split_manifest.digest,
        },
        "environment_at_start": dict(environment),
        **summary,
        "sha256": {cache_path.name: sha256_of(cache_path)},
    }


__all__ = [
    "BUILD_BUDGET_TOKENS",
    "BuildModels",
    "CACHE_COLUMNS",
    "DatasetSource",
    "TOKENIZER_ID",
    "build",
    "cache_filename",
    "cache_manifest",
    "manifest_filename",
]
