"""Synthetic, offline fixtures for the item-13 data-layer tests (F4a).

No real MuSiQue row, no tokenizer, no dense encoder: a word counter and a
deterministic fake scorer stand in, through the same injection points the
production script uses.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from fuzzy_context.data.musique_source import MUSIQUE_EVAL_FILENAME
from fuzzy_context.experiments.cache_builder import BuildModels


def word_tokens(text: str) -> int:
    return len(text.split())


class FakeDense:
    """Deterministic stand-in for ``TransformerDenseScorer`` (no model loaded)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    @property
    def identity(self) -> dict[str, str]:
        return {"model_id": "fake-dense-for-tests", "revision": "none"}

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        self.calls.append(question)
        scores = []
        for text in texts:
            digest = hashlib.sha256(f"{question}\x1f{text}".encode("utf-8")).digest()
            scores.append(round(int.from_bytes(digest[:2], "big") / 65535, 6))
        return scores


def fake_models(dense: FakeDense | None = None) -> BuildModels:
    return BuildModels(
        count_tokens=word_tokens,
        dense=dense if dense is not None else FakeDense(),
        tokenizer_id="word-counter-for-tests",
    )


def musique_row(
    row_id: str,
    *,
    supporting: Sequence[int] = (1, 3),
    n_paragraphs: int = 6,
) -> dict:
    """One row with the declared ``dgslibisey/MuSiQue`` field shape."""
    return {
        "id": row_id,
        "question": f"Which bridge entity links the documents of {row_id}?",
        "answer": "Synthetic Answer",
        "answer_aliases": [],
        "answerable": True,
        "question_decomposition": [],
        "paragraphs": [
            {
                "idx": index,
                "title": f"Doc {row_id} {index}",
                "paragraph_text": (
                    f"  Paragraph {index} of {row_id} mentions bridge entity "
                    f"{'alpha beta' if index % 2 else 'gamma'} and topic {index}.  "
                ),
                "is_supporting": index in supporting,
            }
            for index in range(n_paragraphs)
        ],
    }


def write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def write_eval_file(directory: Path, rows: Iterable[Mapping[str, object]]) -> Path:
    """A file carrying the declared name, in a tmp folder."""
    return write_jsonl(directory / MUSIQUE_EVAL_FILENAME, rows)


class GuardedRow(Mapping[str, object]):
    """A row that records every key read, and may forbid all but ``allowed``."""

    def __init__(self, row: Mapping[str, object], *, allowed: frozenset[str] | None) -> None:
        self._row = dict(row)
        self._allowed = allowed
        self.read: list[str] = []

    def __getitem__(self, key: str) -> object:
        self.read.append(key)
        if self._allowed is not None and key not in self._allowed:
            raise AssertionError(f"forbidden read of {key!r} on row {self._row.get('id')!r}")
        return self._row[key]

    def __iter__(self):
        raise AssertionError("iterating a guarded row reads every field")

    def __len__(self) -> int:
        return len(self._row)
