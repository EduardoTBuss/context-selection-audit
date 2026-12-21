"""What a frozen split manifest has to answer, whichever dataset froze it.

``SplitManifest`` (item 9, hash draw over HotpotQA) and ``MusiqueEvalManifest``
(item 13, burned-by-identity over MuSiQue) are different freezes with the same
job in a run: say which split a question is in, and carry a digest the run can
record. The feature-cache builder and the run scripts depend on this protocol,
not on either class.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .musique_eval import MANIFEST_KIND as MUSIQUE_EVAL_KIND
from .musique_eval import load_eval_manifest
from .splits import load_manifest


class SplitLookup(Protocol):
    @property
    def dataset_id(self) -> str: ...

    @property
    def dataset_revision(self) -> str: ...

    @property
    def digest(self) -> str: ...

    @property
    def counts(self) -> dict[str, int]: ...

    def split_of(self, question_id: str) -> str: ...

    def question_ids(self, split: str) -> tuple[str, ...]: ...


def load_split_lookup(path: str | Path) -> SplitLookup:
    """Load either frozen manifest, each through its own digest-verifying loader."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("manifest_kind") == MUSIQUE_EVAL_KIND:
        return load_eval_manifest(path)
    return load_manifest(path)


__all__ = ["SplitLookup", "load_split_lookup"]
