"""Shared commit, tracked-tree and text-hash gates for experiment runners.

The caller supplies its script and normative-document inventory. Source-tree
enumeration, EOL-normalized hashing and Git checks have one implementation for
Items 12 and 13, so the run manifest cannot claim a different provenance gate
because a script copied an older version of these helpers.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from fuzzy_context.experiments.runtime import sha256_file_eol_normalized

_GIT_SHA = re.compile(r"[0-9a-f]{40}\Z")


def normative_hashes(
    repository: Path, *, normative_documents: Sequence[str]
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for relative in normative_documents:
        path = repository / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing normative document: {path}")
        result[relative] = {"sha256": sha256_file_eol_normalized(path)}
    return result


def code_paths(
    repository: Path, *, script_paths: Sequence[str], source_root: str = "src/fuzzy_context",
) -> tuple[str, ...]:
    root = repository / source_root
    source = [
        path.relative_to(repository).as_posix()
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    if not source:
        raise FileNotFoundError(f"no Python source under {root}")
    return tuple(sorted({*script_paths, *source}))


def code_hashes(
    repository: Path, *, script_paths: Sequence[str], source_root: str = "src/fuzzy_context",
    run_label: str,
) -> dict[str, object]:
    files: dict[str, str] = {}
    digest = hashlib.sha256()
    for relative in code_paths(repository, script_paths=script_paths, source_root=source_root):
        path = repository / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing {run_label} pipeline file: {path}")
        value = sha256_file_eol_normalized(path)
        files[relative] = value
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\0")
    return {"files": files, "pipeline_sha256": digest.hexdigest()}


def untracked_pipeline_files(
    repository: Path, *, script_paths: Sequence[str],
    normative_documents: Sequence[str], source_root: str = "src/fuzzy_context",
) -> list[str]:
    required = [*code_paths(repository, script_paths=script_paths, source_root=source_root),
                *normative_documents]
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *required],
        cwd=repository, check=True, capture_output=True, text=True,
    )
    tracked = {entry for entry in listed.stdout.split("\0") if entry}
    return [relative for relative in required if relative not in tracked]


def tracked_dirty(
    repository: Path, *, script_paths: Sequence[str], normative_documents: Sequence[str],
    source_root: str = "src/fuzzy_context", run_label: str,
) -> bool:
    """Reject untracked pipeline files; report any tracked modification."""
    untracked = untracked_pipeline_files(
        repository, script_paths=script_paths,
        normative_documents=normative_documents, source_root=source_root,
    )
    if untracked:
        raise SystemExit(
            f"refusing {run_label}: pipeline files are not tracked by git "
            "(git add and commit them first): " + ", ".join(untracked)
        )
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repository, check=True, capture_output=True, text=True,
    )
    return bool(result.stdout.strip())


def git_head(repository: Path) -> str:
    """Resolve HEAD in the declared repository, independent of process cwd."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository,
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def verify_commit(
    environment: Mapping[str, object], repository: Path,
    head_commit_resolver: Callable[[Path], str] = git_head, *, run_label: str,
) -> None:
    recorded = environment.get("git_commit")
    if not isinstance(recorded, str) or not _GIT_SHA.fullmatch(recorded):
        raise SystemExit(
            f"refusing {run_label}: recorded git_commit {recorded!r} is not a 40-hex SHA"
        )
    head = head_commit_resolver(repository)
    if head != recorded:
        raise SystemExit(
            f"refusing {run_label}: recorded git_commit {recorded} differs from "
            f"HEAD of {repository} ({head!r})"
        )


__all__ = [
    "code_hashes", "code_paths", "git_head", "normative_hashes",
    "tracked_dirty", "untracked_pipeline_files", "verify_commit",
]
