"""The freezing discipline every evaluation manifest shares.

Extracted from ``splits.py`` (item 13, F4a) so that the item-13 evaluation
manifest obeys the SAME three rules as the item-9 split, from the same lines of
code rather than a copy:

1. the digest is SHA-256 of a canonical JSON (sorted keys, no whitespace), so it
   depends on content and not on who dumped it;
2. a frozen file is never silently replaced;
3. a file whose recorded digest no longer matches its content is refused.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path


def canonical_digest(payload: Mapping[str, object]) -> str:
    """SHA-256 of ``payload`` in canonical JSON: sorted keys, no whitespace."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def refuse_existing(target: Path, message: str) -> None:
    """Raise ``FileExistsError(message)`` if ``target`` already exists."""
    if target.exists():
        raise FileExistsError(message)


def write_frozen_json(payload: Mapping[str, object], path: str | Path) -> Path:
    """Write ``payload`` as indented UTF-8 JSON, creating parent folders.

    The overwrite check is the caller's (``refuse_existing``), because each
    manifest words its refusal for its own failure mode.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def verify_recorded_digest(
    *, path: str | Path, recorded: object, recomputed: str, what: str, consequence: str
) -> None:
    """Refuse a frozen file whose recorded digest does not match its content."""
    if recorded != recomputed:
        raise ValueError(
            f"{what} {path} does not match its own digest "
            f"(recorded {recorded}, recomputed {recomputed}). {consequence}"
        )


__all__ = ["canonical_digest", "refuse_existing", "verify_recorded_digest", "write_frozen_json"]
