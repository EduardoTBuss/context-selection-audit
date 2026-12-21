"""Provenance helpers every experiment script must share.

These four functions were written inline in ``scripts/replicate_tie.py`` and
were about to be written a second time in the confounding grid. This project
already paid for a duplicated helper once: on 2026-09-19 a "cosmetic"
tokenizer that existed in two places moved a published number in its fourth
decimal. So provenance gets one implementation, imported by every script.

A run that cannot say which commit, which environment and which file hashes
produced it is not an experiment, it is an anecdote.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

_MANIFEST_PACKAGES = ("datasets", "transformers", "numpy", "scipy", "torch")


def git_field(*args: str) -> str:
    """One git fact about the working tree, or ``unknown`` off a repository."""
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:  # noqa: BLE001 - provenance must never abort a run
        return "unknown"


def sha256_file(path: str | Path) -> str:
    """Digest of an artefact, so a claim can be tied to the exact bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_file_eol_normalized(path: str | Path) -> str:
    """Digest of a TRACKED TEXT file that survives git's line-ending conversion.

    With ``core.autocrlf=true`` and no ``.gitattributes``, the bytes of a
    tracked text file depend on how it reached the working tree (edited in
    place, checked out, stashed, cloned into a worktree): the same commit can
    yield LF, CRLF or mixed bytes. ``sha256_file`` of such a file therefore
    does not reproduce from the commit. Folding every CRLF to LF before
    hashing makes the digest a function of the committed content only.

    Use this for source code, normative documents and the frozen split JSON.
    Keep ``sha256_file`` for untracked binary/data artefacts (feature cache,
    model weights, run outputs), whose bytes are the claim.
    """
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def environment() -> dict[str, object]:
    """Everything outside the code that can move a number."""
    packages: dict[str, str] = {}
    for name in _MANIFEST_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "absent"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git_commit": git_field("rev-parse", "HEAD"),
        "git_dirty": bool(git_field("status", "--porcelain")),
    }


def snapshot_environment_at_start() -> dict[str, object]:
    """Capture provenance BEFORE the run, not when the manifest is written.

    🔴 Why this exists. ``environment()`` reads the git commit at the moment it
    is called. A 90-minute grid whose manifest is written at the end therefore
    records the commit as of the END - and on a working session the commit moves.
    A real run on 2026-09-19 recorded ``f54d0ff`` although the code it loaded was
    ``fe4fb54`` plus uncommitted work: seven commits landed while it ran. The
    data was fine; the provenance pointed at code that did not produce it, which
    is exactly the thing a manifest exists to prevent.

    Call this once at the top of a script and pass the result to the manifest.
    """
    started = environment()
    started["captured"] = "at run start, before any measurement"
    return started


def write_json(payload: Mapping[str, object], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
