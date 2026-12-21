"""Shared synthetic fixtures for the structural refactor suite.

Everything here is hand-built and offline. No dataset download, no network, no
LLM call: the whole suite must run in seconds, and a fixture that needs the real
HotpotQA cache would make the refactor untestable on a clean machine.

IMPORT ORDER WARNING (production defect, see
``test_feature_registry.py::test_features_package_imports_on_its_own``):
``fuzzy_context.data.__init__`` imports ``fuzzy_context.features`` while
The import cycle that made this file import ``fuzzy_context.data`` first was
fixed on 2026-09-19 by moving the feature primitives into
``fuzzy_context.features.primitives``; the workaround is gone.
"""

from __future__ import annotations

import csv
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from fuzzy_context.data.hotpotqa import build_record
from fuzzy_context.data.records import QuestionRecord

# Paragraph sentences are deliberately uneven in length so that token counts,
# BM25 scores and pairwise Jaccard all differ between candidates: a fixture
# where every candidate is identical would hide ordering bugs.
_PARAGRAPHS: tuple[tuple[str, list[str]], ...] = (
    ("Alpha Particle", ["An alpha particle is a helium nucleus. ", "It was named by Rutherford. "]),
    ("Beta Decay", ["Beta decay emits an electron. ", "The neutrino was postulated later. "]),
    ("Ernest Rutherford", ["Rutherford named the alpha particle. ", "He worked in Manchester. "]),
    ("Gamma Ray", ["Gamma rays are photons. "]),
    ("Helium", ["Helium is a noble gas with two protons and two electrons in its ground state. "]),
)


def word_tokens(text: str) -> int:
    """A deterministic stand-in for the downstream LLM tokenizer."""
    return len(text.split())


def hotpot_row(
    *,
    row_id: str = "q0001",
    question: str = "who named the alpha particle emitted in decay",
    answer: str = "Ernest Rutherford",
    gold_titles: Sequence[str] = ("Alpha Particle", "Ernest Rutherford"),
    n_paragraphs: int = 5,
) -> dict:
    """One synthetic row shaped exactly like ``hotpotqa/hotpot_qa`` (distractor)."""
    chosen = _PARAGRAPHS[:n_paragraphs]
    supporting_titles: list[str] = []
    supporting_ids: list[int] = []
    for title in gold_titles:
        supporting_titles.append(title)
        supporting_ids.append(0)
    return {
        "id": row_id,
        "question": question,
        "answer": answer,
        "context": {
            "title": [title for title, _ in chosen],
            "sentences": [list(sentences) for _, sentences in chosen],
        },
        "supporting_facts": {"title": supporting_titles, "sent_id": supporting_ids},
    }


def make_record(
    *,
    budget_tokens: int = 2048,
    split: str = "train",
    feature_names: Sequence[str] | None = None,
    extras: Mapping[str, object] | None = None,
    **row_kwargs: object,
) -> QuestionRecord:
    """Build a real ``QuestionRecord`` through the real adapter.

    ``extras`` is the same per-question mapping the production caller passes:
    synthetic dense scores enter here, which is how feature 7 is exercised
    without ever loading the bi-encoder of ``data.dense_provider``.
    """
    kwargs: dict = {}
    if feature_names is not None:
        kwargs["feature_names"] = tuple(feature_names)
    if extras is not None:
        kwargs["extras"] = dict(extras)
    return build_record(
        hotpot_row(**row_kwargs),  # type: ignore[arg-type]
        split=split,
        count_tokens=word_tokens,
        budget_tokens=budget_tokens,
        **kwargs,
    )


@pytest.fixture
def record() -> QuestionRecord:
    """The canonical five-paragraph synthetic record, built at budget 2048."""
    return make_record()


# ---------------------------------------------------------------------------
# Item 11: a synthetic feature cache, in the format the builder writes
# ---------------------------------------------------------------------------
#
# ``scripts/build_feature_cache.py`` needs HotpotQA, a tokenizer and a dense
# encoder, so it cannot run in the suite. What CAN be pinned offline is the
# artefact contract: records built through the real adapter, written with the
# real ``CACHE_COLUMNS`` and read back by the real reader. The mirrored writer
# below is itself pinned against the production one by an AST test in
# ``test_item11_feature_cache.py``.

# ``BUILD_BUDGET_TOKENS`` of the builder: the budget the pool is BUILT with. It
# only ever reaches token_cost, which the cache discards.
CACHE_BUILD_BUDGET = 2048


def ten_feature_record(
    *,
    row_id: str = "q0001",
    split: str = "train",
    budget_tokens: int = CACHE_BUILD_BUDGET,
    **row_kwargs: object,
) -> QuestionRecord:
    """A record carrying all TEN declared features, dense scores supplied by hand.

    The dense channel is the only feature needing an external model; the extras
    mapping is the same door the production caller uses, so the suite stays
    offline while still exercising the ten-column vector item 11 reads.
    """
    from fuzzy_context.features.dense import DENSE_SCORE_EXTRA
    from fuzzy_context.models.features import FEATURE_NAMES

    row = hotpot_row(row_id=row_id, **row_kwargs)  # type: ignore[arg-type]
    rng = random.Random(f"dense:{row_id}")
    dense = [round(rng.uniform(0.05, 0.95), 4) for _ in row["context"]["title"]]
    return make_record(
        row_id=row_id,
        split=split,
        budget_tokens=budget_tokens,
        feature_names=FEATURE_NAMES,
        extras={DENSE_SCORE_EXTRA: dense},
        **row_kwargs,
    )


def cache_row_for(record: QuestionRecord, index: int, chunk) -> dict[str, object]:
    """One cache row, mirroring the ``writer.writerow`` call of the builder."""
    from fuzzy_context.models.features import STATIC_FEATURE_NAMES

    return {
        "question_id": record.question_id,
        "split": record.split,
        "question": record.question,
        "chunk_id": chunk.chunk_id,
        "pool_index": index,
        "text": chunk.text,
        "token_count": chunk.token_count,
        **{name: chunk.feature(name) for name in STATIC_FEATURE_NAMES},
        "is_gold": int(record.is_gold(chunk.chunk_id)),
    }


def write_feature_cache(path, records: Sequence[QuestionRecord]):
    """Write a cache CSV with the production column list and column order."""
    from scripts.build_feature_cache import CACHE_COLUMNS  # lazy: heavy import

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CACHE_COLUMNS))
        writer.writeheader()
        for record in records:
            for index, chunk in enumerate(record.pool):
                writer.writerow(cache_row_for(record, index, chunk))
    return target


# Cycled so that identical feature vectors do not all carry identical labels:
# a training set where y is a function of the row index teaches nothing.
_GOLD_CYCLE: tuple[tuple[str, ...], ...] = (
    ("Alpha Particle", "Ernest Rutherford"),
    ("Beta Decay", "Gamma Ray"),
    ("Helium", "Alpha Particle"),
    ("Ernest Rutherford", "Gamma Ray"),
)


def synthetic_cache(path, *, n_train: int = 12, n_test: int = 6):
    """A tiny two-split cache: enough train questions for the n = 10 cell."""
    records = [
        ten_feature_record(
            row_id=f"train{i:03d}", split="train", gold_titles=_GOLD_CYCLE[i % 4]
        )
        for i in range(n_train)
    ] + [
        ten_feature_record(
            row_id=f"test{i:03d}", split="test", gold_titles=_GOLD_CYCLE[i % 4]
        )
        for i in range(n_test)
    ]
    return write_feature_cache(path, records)
