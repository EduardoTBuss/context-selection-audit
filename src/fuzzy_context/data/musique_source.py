"""The ONE door through which item 13 reads MuSiQue (F4a, gate 7).

Pre-registration section 3.1 fixes the data by revision and by FILE: the
``musique_ans_v1.0_dev.jsonl`` of snapshot ``c8f4f8c9...`` and nothing else. The
same snapshot directory also holds ``musique_ans_v1.0_train.jsonl``, and reading
it is forbidden (section 7). So this loader does not take a split name or a glob:
it takes an explicit path and refuses, by name, every file that is not the
declared one - the train file included - before a single line is parsed.

When a SHA-256 is supplied it is checked over the raw bytes BEFORE the first row
is yielded. A generator that checked at the end would already have handed the
caller rows from a file that is not the declared one.

``paragraph_texts`` is the adapter's own function, re-exported by identity. The
dense encoder must see the exact string the pool carries; a second copy of that
formula is how a published number moves in its fourth decimal (2026-09-19).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

from ..experiments.runtime import sha256_file
from .musique import paragraph_texts

MUSIQUE_REPOSITORY = "dgslibisey/MuSiQue"
MUSIQUE_REVISION = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
MUSIQUE_EVAL_FILENAME = "musique_ans_v1.0_dev.jsonl"

_REPO_FOLDER = "datasets--" + MUSIQUE_REPOSITORY.replace("/", "--")


def default_hub_cache() -> Path:
    """The HuggingFace hub cache, with the library's own precedence.

    ``HF_HUB_CACHE`` wins; otherwise ``$HF_HOME/hub``; otherwise
    ``~/.cache/huggingface/hub``.
    """
    explicit = os.environ.get("HF_HUB_CACHE")
    if explicit:
        return Path(explicit)
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_eval_file(hub_cache: Path | None = None) -> Path:
    """Path of the declared evaluation file inside the pinned snapshot.

    Raises ``FileNotFoundError`` rather than falling back to another revision:
    a silent fallback is exactly the "different snapshot than every other
    script" failure ``scripts/explore_musique.py`` already documents.
    """
    root = default_hub_cache() if hub_cache is None else Path(hub_cache)
    path = root / _REPO_FOLDER / "snapshots" / MUSIQUE_REVISION / MUSIQUE_EVAL_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist. Item 13 reads {MUSIQUE_REPOSITORY}@"
            f"{MUSIQUE_REVISION}/{MUSIQUE_EVAL_FILENAME} and nothing else; there is "
            "no fallback to another revision or file."
        )
    return path


def refuse_undeclared_file(path: str | Path) -> Path:
    """Refuse any file whose name is not the declared evaluation file."""
    target = Path(path)
    if target.name != MUSIQUE_EVAL_FILENAME:
        raise ValueError(
            f"refusing {target.name!r}: item 13 may read only {MUSIQUE_EVAL_FILENAME!r} "
            "(pre-registration 3.1/7; the train file in particular is never read)"
        )
    return target


def eval_file_sha256(path: str | Path) -> str:
    """SHA-256 of the file bytes (the provenance helper every script shares).

    Hashing reads every byte, so the name check comes first here too: not even
    a digest of the train file is ever computed.
    """
    return sha256_file(refuse_undeclared_file(path))


def iter_eval_rows(path: str | Path, *, expected_sha256: str | None) -> Iterator[dict]:
    """Yield the JSONL rows of the declared file, in file order.

    Validation happens eagerly, at CALL time, not at the first ``next``: the
    name check and the digest check both run before this function returns, so
    no caller can hold an iterator over an undeclared or altered file.

    ``expected_sha256=None`` skips only the digest check (the name check is
    unconditional). Every production caller passes the digest recorded in the
    frozen evaluation manifest.
    """
    target = refuse_undeclared_file(path)
    if expected_sha256 is not None:
        actual = eval_file_sha256(target)
        if actual != expected_sha256:
            raise ValueError(
                f"{target} has SHA-256 {actual}, expected {expected_sha256}. The bytes "
                "are not the declared evaluation file; no row is read."
            )
    return _rows(target)


def _rows(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield row


__all__ = [
    "MUSIQUE_EVAL_FILENAME",
    "MUSIQUE_REPOSITORY",
    "MUSIQUE_REVISION",
    "default_hub_cache",
    "eval_file_sha256",
    "iter_eval_rows",
    "paragraph_texts",
    "refuse_undeclared_file",
    "resolve_eval_file",
]
