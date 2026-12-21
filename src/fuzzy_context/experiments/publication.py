"""Atomic publication helpers shared by the post-processing CLIs.

Moved verbatim from ``scripts/analyze_item12_reranker.py`` (which now imports
them) so the Item-12 and Item-13 analyses publish through one implementation.
This is the only module under ``experiments/`` that writes files, and it
writes only what a CLI hands it.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(payload: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_csv(
    rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def git_head(repository: Path) -> str:
    """HEAD of ``repository``; raises ``RuntimeError`` off a repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("cannot read the analysis git commit") from error


def is_nonempty_target(target: Path) -> bool:
    """True when ``target`` exists and is a file or a non-empty directory."""
    return target.exists() and (not target.is_dir() or any(target.iterdir()))


class StagedGeneration:
    """One output generation, staged next to ``target`` and renamed at the end.

    Refuses a non-empty ``target`` up front and again right before the rename,
    so a generation is never merged into, or overwrites, an existing one.
    """

    def __init__(self, target: Path, expected_names: Sequence[str]) -> None:
        if is_nonempty_target(target):
            raise FileExistsError("refusing existing nonempty --out; choose a new generation")
        self.target = target
        self.expected_names = tuple(sorted(expected_names))
        target.parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(
            tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent)
        )

    def path(self, name: str) -> Path:
        if name not in self.expected_names:
            raise ValueError(f"unexpected output name {name!r}")
        return self.staging / name

    def publish(self) -> None:
        staged = tuple(sorted(path.name for path in self.staging.iterdir()))
        if staged != self.expected_names:
            raise RuntimeError("internal error: unexpected staged output set")
        if self.target.exists():
            if is_nonempty_target(self.target):
                raise FileExistsError("output target became nonempty before publication")
            self.target.rmdir()
        self.staging.rename(self.target)

    def discard(self) -> None:
        shutil.rmtree(self.staging, ignore_errors=True)


__all__ = [
    "StagedGeneration",
    "atomic_csv",
    "atomic_json",
    "git_head",
    "is_nonempty_target",
    "utc_now",
]
