"""Reproducible post-processing for the pre-registered Item-13 MuSiQue transfer run.

Reads the immutable run written by the transfer runner (``manifest.json``,
``curve.csv``, ``activation_census.json`` and, if the runner wrote it,
``question_hops.csv``) plus the published Item-12 ``summary.json`` (HotpotQA side
of the descriptive TX1 table).  It never edits an input, never scores, never
trains.  The statistics live in ``src/fuzzy_context/experiments/transfer_*.py``;
this script owns provenance and atomic publication only.

Provenance failures (hash, status, split, normative documents, commit, dirty
tree) REFUSE the run and publish nothing.  Once provenance holds, the frozen
plan decides the status (``completed`` / ``invalid`` / ``stopped_below_floor``)
and all four artefacts are published atomically either way, so a stopped or
invalid run is reported rather than silently dropped.  Exit code 0 only for
``completed``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import scipy

from fuzzy_context.experiments.publication import (
    StagedGeneration,
    atomic_csv,
    atomic_json,
    git_head,
    utc_now,
)
from fuzzy_context.experiments.reranker_analysis import DEFAULT_BOOTSTRAP_REPLICATES
from fuzzy_context.experiments.runtime import sha256_file, sha256_file_eol_normalized
from fuzzy_context.experiments.transfer_analysis import (
    CONFIRMATORY_SEED,
    HYPOTHESIS_FIELDS,
    METRIC,
    STATUS_COMPLETED,
    evaluate_transfer_run,
)
from fuzzy_context.experiments.transfer_contract import (
    CENSUS_FILENAME,
    CURVE_FILENAME,
    EVALUATION_SPLIT,
    HOPS_FILENAME,
    MANIFEST_FILENAME,
    MIN_EVAL_QUESTIONS,
    NORMATIVE_DOCUMENTS,
    REQUIRED_MANIFEST_KEYS,
    REQUIRED_RUN_OUTPUTS,
)
from fuzzy_context.experiments.transfer_exploratory import EXPLORATORY_SEED, HotpotQAReference

DEFAULT_RUN = "artifacts/musique_transfer"
DEFAULT_OUT = "artifacts/musique_transfer/analysis"
DEFAULT_ITEM12_SUMMARY = "artifacts/reranker/analysis/summary.json"

OUTPUT_NAMES = (
    "analysis_manifest.json",
    "validation_report.json",
    "hypothesis_tests.csv",
    "summary.json",
)
CODE_FILES = (
    "scripts/analyze_item13_transfer.py",
    "src/fuzzy_context/experiments/transfer_contract.py",
    "src/fuzzy_context/experiments/transfer_validation.py",
    "src/fuzzy_context/experiments/transfer_exploratory.py",
    "src/fuzzy_context/experiments/transfer_analysis.py",
    "src/fuzzy_context/experiments/reranker_analysis.py",
    "src/fuzzy_context/experiments/publication.py",
)
TEXT_HASH_METHOD = "sha256_crlf_to_lf"
REFERENCE_ATOL = 1e-9
_FULL_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


class ValidationError(ValueError):
    """A provenance gate refused the run; nothing may be published."""


def _read_json(path: Path, label: str) -> object:
    if not path.is_file():
        raise ValidationError(f"missing {label}: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError(f"cannot read {label}: {error}") from error


def _tracked_dirty(repository: Path) -> bool:
    """True when tracked files are modified; refuses untracked analysis code."""
    listed = subprocess.run(
        ["git", "ls-files", "--", *CODE_FILES, *NORMATIVE_DOCUMENTS],
        cwd=repository, check=True, capture_output=True, text=True,
    ).stdout.split()
    untracked = sorted((set(CODE_FILES) | set(NORMATIVE_DOCUMENTS)) - set(listed))
    if untracked:
        raise ValidationError("analysis code or normative documents are not tracked: " + ", ".join(untracked))
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repository, check=True, capture_output=True, text=True,
    )
    return bool(status.stdout.strip())


def _validate_provenance(
    manifest: object, run_dir: Path, *, repository: Path, tracked_dirty_checker
) -> tuple[list[str], dict[str, Path]]:
    """Plan Sec. 13 gate 1 (the part this run manifest carries)."""

    if not isinstance(manifest, Mapping):
        raise ValidationError("run manifest must be an object")
    missing = [key for key in REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValidationError(f"run manifest lacks required keys: {missing}")
    if manifest["status"] != "completed":
        raise ValidationError(f"run status is {manifest['status']!r}, not 'completed'")
    if manifest["evaluation_split"] != EVALUATION_SPLIT:
        raise ValidationError(f"evaluation_split is {manifest['evaluation_split']!r}, not {EVALUATION_SPLIT!r}")
    n_questions = manifest["n_questions"]
    if isinstance(n_questions, bool) or not isinstance(n_questions, int) or n_questions <= 0:
        raise ValidationError(f"n_questions must be a positive integer, got {n_questions!r}")
    checks = ["run manifest status is completed on the test split", f"declared n_questions={n_questions}"]

    outputs = manifest["outputs"]
    if not isinstance(outputs, Mapping):
        raise ValidationError("run manifest outputs must be an object")
    names = [*REQUIRED_RUN_OUTPUTS, *([HOPS_FILENAME] if HOPS_FILENAME in outputs else [])]
    paths: dict[str, Path] = {}
    for name in names:
        entry = outputs.get(name)
        path = run_dir / name
        if not isinstance(entry, Mapping) or not path.is_file():
            raise ValidationError(f"run output {name} is missing from the manifest or the disk")
        actual = sha256_file(path)
        if entry.get("sha256") != actual:
            raise ValidationError(f"{name} hash differs from the run manifest ({actual} != {entry.get('sha256')})")
        paths[name] = path
    checks.append(f"{', '.join(names)} SHA-256 match the run manifest")

    documents = manifest["normative_documents"]
    for relative in NORMATIVE_DOCUMENTS:
        entry = documents.get(relative) if isinstance(documents, Mapping) else None
        current = sha256_file_eol_normalized(repository / relative)
        if not isinstance(entry, Mapping) or entry.get("sha256") != current:
            raise ValidationError(f"normative document hash mismatch: {relative}")
    checks.append("preregistration and statistical plan match the run manifest")

    environment = manifest["environment_at_start"]
    commit = environment.get("git_commit") if isinstance(environment, Mapping) else None
    if not isinstance(commit, str) or not _FULL_GIT_SHA.match(commit):
        raise ValidationError(f"run manifest git_commit is not a 40-character hex SHA: {commit!r}")
    checks.append(f"run commit registered: {commit}")

    dead_set = manifest["theorem_dead_set"]
    if (
        not isinstance(dead_set, list)
        or not all(isinstance(rule, str) for rule in dead_set)
        or len(set(dead_set)) != len(dead_set)
    ):
        raise ValidationError("theorem_dead_set must be a list of unique rule ids")
    checks.append("theorem_dead_set recorded by the runner")

    if bool(tracked_dirty_checker(repository)):
        raise ValidationError("refusing analysis: tracked working tree is dirty at analysis time")
    checks.append("tracked working tree is clean at analysis time")
    return checks, paths


def _load_hotpotqa_reference(path: Path) -> HotpotQAReference:
    """TX1 HotpotQA side from the published Item-12 summary (descriptive only)."""

    payload = _read_json(path, "Item-12 summary.json")
    try:
        means = payload["descriptive"]["mean_recall_by_group"]  # type: ignore[index]
        values = (
            float(means["topk_relevance@512"]),
            float(means["reranker_topk@512"]),
            float(payload["R1"]["evidence"]["estimate"]),  # type: ignore[index]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValidationError(f"Item-12 summary.json lacks the TX1 fields: {error}") from error
    if not all(math.isfinite(value) for value in values):
        raise ValidationError("Item-12 summary.json TX1 fields are not finite")
    topk, reranker, gain = values
    if abs(gain - (reranker - topk)) > REFERENCE_ATOL:
        raise ValidationError("Item-12 R1 estimate is inconsistent with its group means")
    return HotpotQAReference(topk, reranker, gain)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--item12-summary", default=DEFAULT_ITEM12_SUMMARY)
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    repository: Path | None = None,
    tracked_dirty_checker=_tracked_dirty,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    min_eval_questions: int = MIN_EVAL_QUESTIONS,
) -> int:
    """Validate and publish the Item-13 analysis; keyword injections exist only for tests."""

    args = _parse_args(argv)
    repository = (repository or Path(__file__).resolve().parents[1]).resolve()
    run_dir = Path(args.run)
    item12_summary = Path(args.item12_summary)
    try:
        generation = StagedGeneration(Path(args.out), OUTPUT_NAMES)
    except FileExistsError as error:
        raise SystemExit(str(error)) from error

    started = time.time()
    try:
        manifest_path = run_dir / MANIFEST_FILENAME
        manifest = _read_json(manifest_path, "run manifest")
        checks, paths = _validate_provenance(
            manifest, run_dir, repository=repository, tracked_dirty_checker=tracked_dirty_checker
        )
        reference = _load_hotpotqa_reference(item12_summary)
        census = _read_json(paths[CENSUS_FILENAME], CENSUS_FILENAME)
        with contextlib.ExitStack() as stack:
            curve_reader = csv.DictReader(
                stack.enter_context(paths[CURVE_FILENAME].open("r", newline="", encoding="utf-8"))
            )
            hops_reader = None
            if HOPS_FILENAME in paths:
                hops_reader = csv.DictReader(
                    stack.enter_context(paths[HOPS_FILENAME].open("r", newline="", encoding="utf-8"))
                )
            outcome = evaluate_transfer_run(
                curve_header=curve_reader.fieldnames,
                curve_rows=curve_reader,
                expected_questions=int(manifest["n_questions"]),  # type: ignore[index]
                census_payload=census,
                declared_dead_set=manifest["theorem_dead_set"],  # type: ignore[index]
                hops_header=hops_reader.fieldnames if hops_reader is not None else None,
                hops_rows=hops_reader,
                hotpotqa_reference=reference,
                min_eval_questions=min_eval_questions,
                bootstrap_replicates=bootstrap_replicates,
            )

        report = {**outcome.validation_report, "provenance_checks": checks}
        atomic_json(report, generation.path("validation_report.json"))
        atomic_csv(outcome.hypothesis_rows, HYPOTHESIS_FIELDS, generation.path("hypothesis_tests.csv"))
        atomic_json(outcome.summary, generation.path("summary.json"))
        analysis_manifest = {
            "schema_version": 1,
            "state": "completed",
            "analysis_status": outcome.status,
            "started_at_utc": utc_now(),
            "elapsed_seconds": round(time.time() - started, 3),
            "analysis_commit": git_head(repository),
            "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__},
            "bootstrap": {
                "replicates": bootstrap_replicates,
                "confirmatory_seed": CONFIRMATORY_SEED,
                "exploratory_seed": EXPLORATORY_SEED,
            },
            "min_eval_questions": min_eval_questions,
            "inputs": {"run_dir": str(run_dir.resolve()), "item12_summary": str(item12_summary.resolve())},
            "run_input_sha256": {
                MANIFEST_FILENAME: sha256_file(manifest_path),
                **{name: sha256_file(path) for name, path in paths.items()},
            },
            "item12_summary_sha256": sha256_file(item12_summary),
            "text_hash_method": TEXT_HASH_METHOD,
            "normative_document_sha256": {
                relative: sha256_file_eol_normalized(repository / relative)
                for relative in NORMATIVE_DOCUMENTS
            },
            "code_sha256": {
                relative: sha256_file_eol_normalized(repository / relative) for relative in CODE_FILES
            },
            "run_commit": manifest["environment_at_start"]["git_commit"],  # type: ignore[index]
            "metric": METRIC,
        }
        atomic_json(analysis_manifest, generation.path("analysis_manifest.json"))
        generation.publish()
    except BaseException as error:
        generation.discard()
        if isinstance(error, (ValidationError, RuntimeError, FileExistsError)):
            raise SystemExit(str(error)) from error
        raise
    print(json.dumps({"status": outcome.status, "out": str(Path(args.out).resolve())}, indent=2))
    return 0 if outcome.status == STATUS_COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
