"""Reproducible post-processing for the pre-registered Item-12 reranker run.

This script reads the immutable raw run produced by
``scripts/run_item12_reranker.py`` (``manifest.json``, ``reranker_scores.csv``
and ``curve.csv``). It never edits any of the three, never runs the
cross-encoder, and never trains a model. All pure statistics are frozen in
``src/fuzzy_context/experiments/reranker_analysis.py``; this module owns only
provenance, independent structural validation, single-source recomputation and
atomic publication of the four S5 artefacts under ``artifacts/reranker/analysis/``.

Gate order (S5 of ``docs/reviews/stats_item12_plano_pre_run_2026-09-22.md``):

1. provenance -- hashes, commit, code, model, cache, splits, normative docs;
2. 51,546 unique score rows, zero ``dev``, sigmoid contract, cache-base bijection;
3. 59,024 curve rows, 16 groups, budget and oracle-dominance bounds;
4. single-source recomputation of ``topk_relevance`` and ``oracle_ceiling``;
5. static isolation-of-label checks from the frozen run manifest.

Any failed gate raises before anything is published.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fuzzy_context.data.cross_encoder_provider import (
    CROSS_ENCODER_BATCH_SIZE,
    CROSS_ENCODER_CONFIG_SHA256,
    CROSS_ENCODER_MAX_LENGTH,
    CROSS_ENCODER_WEIGHTS_SHA256,
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_CROSS_ENCODER_REVISION,
    stable_sigmoid,
)
from fuzzy_context.evaluation.splits import load_manifest
from fuzzy_context.experiments import FAMILY_BUDGETS
from fuzzy_context.experiments.feature_cache import load_pools
from fuzzy_context.experiments.reranker import (
    ALL_BUDGETS,
    ARMS,
    CURVE_COLUMNS,
    EVALUATION_SPLIT,
    EXPECTED_GROUPS,
    FORBIDDEN_SPLIT,
    GBM_SEED,
    NORMATIVE_DOCUMENTS,
    ORACLE_ARM,
    RERANKER_ARM,
    SCORE_COLUMNS,
    SUPERVISED_ARM,
    TOPK_ARM,
    TRAINING_SPLIT,
)
from fuzzy_context.experiments.reranker_analysis import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    ValidatedRerankerCurve,
    analyze,
)
from fuzzy_context.experiments.publication import atomic_csv, atomic_json, utc_now
from fuzzy_context.experiments.runtime import sha256_file, sha256_file_eol_normalized
from fuzzy_context.experiments.scoring import oracle_scores_for_pool, relevance_scores
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors._common import greedy_admit

# Reused, not reimplemented: the runner already owns code/normative hashing and
# the frozen expected census/model-hash defaults. A second implementation of
# any of these is exactly the kind of duplicated formula this project has
# already been burned by once (see ``experiments/runtime.py`` docstring).
try:  # Importable both as ``scripts.analyze_item12_reranker`` and as a script
    # file: run as ``python scripts/analyze_item12_reranker.py``, ``scripts``
    # may resolve to an unrelated installed package (e.g. pywin32's) instead
    # of this repository's ``scripts`` directory. Same fallback as the runner.
    from scripts.run_item12_reranker import (
        DEFAULT_MODEL_HASHES,
        STANDARD_CENSUS,
        RunCensus,
        _code_hashes,
        _normative_hashes,
        _tracked_dirty,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use
    from run_item12_reranker import (
        DEFAULT_MODEL_HASHES,
        STANDARD_CENSUS,
        RunCensus,
        _code_hashes,
        _normative_hashes,
        _tracked_dirty,
    )

try:
    from scripts.run_data_efficiency import gold_recall
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use
    from run_data_efficiency import gold_recall


DEFAULT_RUN = "artifacts/reranker"
DEFAULT_OUT = "artifacts/reranker/analysis"

PLAN_DOCUMENT = "docs/reviews/stats_item12_plano_pre_run_2026-09-22.md"
PREREGISTRATION_DOCUMENT = "docs/preregistro/item12_reranker_cross_encoder.md"
ADDENDUM_DOCUMENT = "docs/preregistro/item12_decisoes_implementacao_pre_run_2026-09-22.md"
ANALYSIS_MODULE = "src/fuzzy_context/experiments/reranker_analysis.py"

OUTPUT_NAMES = (
    "analysis_manifest.json",
    "validation_report.json",
    "hypothesis_tests.csv",
    "summary.json",
)

HYPOTHESIS_FIELDS = (
    "prediction",
    "budget_tokens",
    "contrast",
    "estimand",
    "estimate",
    "margin",
    "alternative",
    "p_value_raw",
    "p_value_holm",
    "p_value_refute_raw",
    "p_value_refute_holm",
    "decision_alpha",
    "verdict",
    "lower_bound",
    "upper_bound",
    "bound_confidence",
    "bound_method",
    "positive_gap_questions",
    "positive_gap_proportion",
    "sign_p_value_descriptive",
    "source_artifact",
)

FLOAT_ATOL = 1e-9

TEXT_HASH_METHOD = "sha256_crlf_to_lf"
_FULL_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


class ValidationError(ValueError):
    """A gate refused the run; nothing may be published."""


# Moved to ``experiments/publication.py`` (shared with the Item-13 analysis);
# re-bound here under the historical private names, behaviour unchanged.
_utc_now = utc_now
_atomic_json = atomic_json
_atomic_csv = atomic_csv


def _git_head(repository: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValidationError("cannot read the analysis git commit") from error


@dataclass(frozen=True, slots=True)
class LoadedRun:
    """The three raw inputs, opened once and reused by every gate."""

    run_dir: Path
    manifest_path: Path
    scores_path: Path
    curve_path: Path
    manifest: dict[str, object]


def _load_run(run_dir: Path) -> LoadedRun:
    manifest_path = run_dir / "manifest.json"
    scores_path = run_dir / "reranker_scores.csv"
    curve_path = run_dir / "curve.csv"
    for path, label in (
        (manifest_path, "run manifest"),
        (scores_path, "reranker_scores.csv"),
        (curve_path, "curve.csv"),
    ):
        if not path.is_file():
            raise ValidationError(f"missing {label}: {path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError(f"cannot read run manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise ValidationError("run manifest must be an object")
    return LoadedRun(run_dir, manifest_path, scores_path, curve_path, manifest)


def _validate_provenance(
    run: LoadedRun,
    *,
    repository: Path,
    expected_model_hashes: Mapping[str, str],
    tracked_dirty_checker,
) -> list[str]:
    """S5 gate 1: hashes, commit, code, model, cache, splits, normative docs."""

    checks: list[str] = []
    manifest = run.manifest

    if manifest.get("status") != "completed":
        raise ValidationError(
            f"run status is {manifest.get('status')!r}, not 'completed'"
        )
    checks.append("run manifest status is completed")

    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping):
        raise ValidationError("run manifest lacks an outputs block")
    for name, path in (
        ("reranker_scores.csv", run.scores_path),
        ("curve.csv", run.curve_path),
    ):
        entry = outputs.get(name)
        if not isinstance(entry, Mapping):
            raise ValidationError(f"run manifest lacks an outputs entry for {name}")
        recorded = entry.get("sha256")
        actual = sha256_file(path)
        if recorded != actual:
            raise ValidationError(
                f"{name} hash differs from the run manifest "
                f"({actual} != {recorded})"
            )
    checks.append("reranker_scores.csv and curve.csv SHA-256 match the run manifest")

    model = manifest.get("model")
    if not isinstance(model, Mapping):
        raise ValidationError("run manifest lacks a model identity block")
    required_model_fields = {
        "cross_encoder_model_id": DEFAULT_CROSS_ENCODER_MODEL,
        "cross_encoder_model_revision": DEFAULT_CROSS_ENCODER_REVISION,
        "cross_encoder_config_sha256": expected_model_hashes["config.json"],
        "cross_encoder_weights_sha256": expected_model_hashes["model.safetensors"],
        "cross_encoder_batch_size": CROSS_ENCODER_BATCH_SIZE,
        "cross_encoder_max_length": CROSS_ENCODER_MAX_LENGTH,
    }
    for key, expected in required_model_fields.items():
        if model.get(key) != expected:
            raise ValidationError(
                f"run model identity mismatch for {key}: {model.get(key)!r} != {expected!r}"
            )
    actual_file_sha256 = model.get("actual_file_sha256")
    if not isinstance(actual_file_sha256, Mapping) or any(
        actual_file_sha256.get(name) != expected_model_hashes[name]
        for name in ("config.json", "model.safetensors")
    ):
        raise ValidationError(
            "run manifest actual_file_sha256 does not match the frozen I1 model hashes"
        )
    checks.append("model id/revision/config/weights hashes match I1's frozen values")

    recorded_documents = manifest.get("normative_documents")
    if not isinstance(recorded_documents, Mapping):
        raise ValidationError("run manifest lacks normative document hashes")
    current_documents = _normative_hashes(repository)
    for relative in NORMATIVE_DOCUMENTS:
        recorded_entry = recorded_documents.get(relative)
        current_entry = current_documents.get(relative)
        if (
            not isinstance(recorded_entry, Mapping)
            or recorded_entry.get("sha256") != current_entry["sha256"]
        ):
            raise ValidationError(f"normative document hash mismatch: {relative}")
    checks.append("all three normative documents match the run manifest")

    recorded_code = manifest.get("code")
    if not isinstance(recorded_code, Mapping):
        raise ValidationError("run manifest lacks a code provenance block")
    current_code = _code_hashes(repository)
    if recorded_code.get("pipeline_sha256") != current_code["pipeline_sha256"]:
        raise ValidationError(
            "pipeline code hash differs from the run manifest; the artefact does "
            "not reproduce from the current commit and cannot be analysed"
        )
    recorded_files = recorded_code.get("files")
    if not isinstance(recorded_files, Mapping) or recorded_files != current_code["files"]:
        raise ValidationError(
            "one or more Item-12 pipeline files differ from the run manifest"
        )
    checks.append("pipeline code hashes match the run manifest exactly")

    environment = manifest.get("environment_at_start")
    if not isinstance(environment, Mapping) or not environment.get("git_commit"):
        raise ValidationError("run manifest lacks a registered git commit")
    run_commit = environment["git_commit"]
    if not isinstance(run_commit, str) or not _FULL_GIT_SHA.match(run_commit):
        raise ValidationError(
            f"run manifest git_commit is not a 40-character hex SHA: {run_commit!r}"
        )
    checks.append(f"run commit registered: {run_commit}")

    if bool(tracked_dirty_checker(repository)):
        raise ValidationError(
            "refusing analysis: tracked working tree is dirty at analysis time"
        )
    checks.append("tracked working tree is clean at analysis time")

    return checks


def _cache_and_splits_paths(manifest: Mapping[str, object]) -> tuple[Path, Path]:
    cache = manifest.get("cache")
    splits = manifest.get("splits")
    if not isinstance(cache, Mapping) or not isinstance(splits, Mapping):
        raise ValidationError("run manifest lacks cache or splits provenance")
    cache_path = Path(str(cache["path"]))
    splits_path = Path(str(splits["path"]))
    if not cache_path.is_file():
        raise ValidationError(f"cache-base referenced by the run manifest is missing: {cache_path}")
    if not splits_path.is_file():
        raise ValidationError(f"split manifest referenced by the run manifest is missing: {splits_path}")
    actual_cache_sha256 = sha256_file(cache_path)
    if actual_cache_sha256 != cache.get("sha256"):
        raise ValidationError("cache-base SHA-256 differs from the run manifest")
    # The frozen split JSON is a tracked text file; core.autocrlf makes its raw
    # bytes depend on how it reached the working tree, so it is compared with
    # the EOL-normalized digest (see runtime.sha256_file_eol_normalized), not
    # sha256_file. The cache-base above is an untracked binary/data artefact
    # and keeps sha256_file.
    actual_splits_sha256 = sha256_file_eol_normalized(splits_path)
    if actual_splits_sha256 != splits.get("sha256"):
        raise ValidationError("split manifest SHA-256 differs from the run manifest")
    return cache_path, splits_path


def _validate_scores(
    scores_path: Path,
    *,
    expected_census: RunCensus,
    cache_pairs: set[tuple[str, str]],
    question_splits: Mapping[str, str],
    pool_chunk_order: Mapping[str, tuple[str, ...]],
) -> tuple[dict[str, int], list[str]]:
    """S5 gate 2: independent streaming validation of ``reranker_scores.csv``."""

    checks: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    questions_by_split: dict[str, set[str]] = {TRAINING_SPLIT: set(), EVALUATION_SPLIT: set()}
    row_count = 0
    with scores_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SCORE_COLUMNS:
            raise ValidationError("reranker_scores.csv header is incompatible")
        for row in reader:
            row_count += 1
            split = row["split"]
            if split == FORBIDDEN_SPLIT:
                raise ValidationError("reranker_scores.csv contains a dev row")
            if split not in questions_by_split:
                raise ValidationError(f"reranker_scores.csv has an unknown split {split!r}")
            question_id = row["question_id"]
            chunk_id = row["chunk_id"]
            pair = (question_id, chunk_id)
            if pair in seen_pairs:
                raise ValidationError(f"duplicate (question_id, chunk_id) row: {pair!r}")
            seen_pairs.add(pair)
            questions_by_split[split].add(question_id)
            expected_split = question_splits.get(question_id)
            if expected_split is None:
                raise ValidationError(
                    f"reranker_scores.csv references a question absent from the "
                    f"cache-base: {question_id!r}"
                )
            if split != expected_split:
                raise ValidationError(
                    f"reranker_scores.csv split {split!r} disagrees with the "
                    f"cache-base split {expected_split!r} for question {question_id!r}"
                )
            order = pool_chunk_order.get(question_id, ())
            try:
                pool_index = int(row["pool_index"])
            except (TypeError, ValueError) as error:
                raise ValidationError(
                    f"reranker_scores.csv has a nonnumeric pool_index for {pair!r}"
                ) from error
            if (
                pool_index < 0
                or pool_index >= len(order)
                or order[pool_index] != chunk_id
            ):
                raise ValidationError(
                    f"pool_index {pool_index} for {pair!r} does not match its "
                    "position in the cache-base pool"
                )
            try:
                logit = float(row["logit"])
                score = float(row["cross_encoder_score"])
            except (TypeError, ValueError) as error:
                raise ValidationError("reranker_scores.csv contains a nonnumeric row") from error
            if not math.isfinite(logit):
                raise ValidationError(f"non-finite logit for {pair!r}")
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValidationError(f"cross_encoder_score outside [0,1] for {pair!r}")
            expected_score = stable_sigmoid(logit)
            if not math.isclose(score, expected_score, rel_tol=0.0, abs_tol=FLOAT_ATOL):
                raise ValidationError(
                    f"cross_encoder_score != stable_sigmoid(logit) for {pair!r}: "
                    f"{score} != {expected_score}"
                )
    checks.append("reranker_scores.csv header matches the frozen schema")
    checks.append("zero dev rows and every score equals stable_sigmoid(logit) in [0,1]")
    checks.append(
        "every row's split matches the cache-base split and pool_index matches "
        "the chunk_id's position in the cache-base pool"
    )

    if row_count != expected_census.score_rows:
        raise ValidationError(
            f"reranker_scores.csv row count {row_count} != expected {expected_census.score_rows}"
        )
    if len(questions_by_split[TRAINING_SPLIT]) != expected_census.train_questions:
        raise ValidationError("reranker_scores.csv train question count mismatch")
    if len(questions_by_split[EVALUATION_SPLIT]) != expected_census.test_questions:
        raise ValidationError("reranker_scores.csv test question count mismatch")
    checks.append("51,546-style row and question census matches the run's expected census")

    if seen_pairs != cache_pairs:
        missing = sorted(cache_pairs - seen_pairs)[:3]
        extra = sorted(seen_pairs - cache_pairs)[:3]
        raise ValidationError(
            "reranker_scores.csv is not bijective with the cache-base "
            f"(missing sample={missing}, extra sample={extra})"
        )
    checks.append("reranker_scores.csv is bijective with the recomputed cache-base pairs")

    return (
        {
            "score_rows": row_count,
            "train_questions": len(questions_by_split[TRAINING_SPLIT]),
            "test_questions": len(questions_by_split[EVALUATION_SPLIT]),
        },
        checks,
    )


def _validate_curve(
    curve_path: Path,
    *,
    expected_census: RunCensus,
    test_question_ids: Sequence[str],
) -> tuple[dict[tuple[str, int], dict[str, float]], dict[str, int], list[str]]:
    """S5 gate 3: independent streaming validation of ``curve.csv``."""

    checks: list[str] = []
    question_set = set(test_question_ids)
    expected_groups = {(arm, budget) for arm in ARMS for budget in ALL_BUDGETS}
    per_group_rows: dict[tuple[str, int], dict[str, float]] = {
        key: {} for key in expected_groups
    }
    row_count = 0
    with curve_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CURVE_COLUMNS:
            raise ValidationError("curve.csv header is incompatible")
        for row in reader:
            row_count += 1
            arm = row["arm"]
            try:
                budget_tokens = int(row["budget_tokens"])
                in_family = int(row["in_family"])
                gold_recall_value = float(row["gold_recall"])
                selected_tokens = int(row["selected_tokens"])
                n_selected = int(row["n_selected"])
            except (TypeError, ValueError) as error:
                raise ValidationError("curve.csv contains a truncated or nonnumeric row") from error
            key = (arm, budget_tokens)
            if key not in expected_groups:
                raise ValidationError(f"curve.csv has an unknown group {key!r}")
            question_id = row["question_id"]
            if question_id not in question_set:
                raise ValidationError(f"curve.csv references an unknown question {question_id!r}")
            group_rows = per_group_rows[key]
            if question_id in group_rows:
                raise ValidationError(f"duplicate curve row for group {key!r}, question {question_id!r}")
            if not math.isfinite(gold_recall_value) or not 0.0 <= gold_recall_value <= 1.0:
                raise ValidationError(f"gold_recall outside [0,1] for {key!r}, {question_id!r}")
            if selected_tokens < 0 or selected_tokens > budget_tokens:
                raise ValidationError(
                    f"selected_tokens {selected_tokens} exceeds budget {budget_tokens} "
                    f"for {key!r}, {question_id!r}"
                )
            if n_selected < 0:
                raise ValidationError(f"negative n_selected for {key!r}, {question_id!r}")
            if in_family != int(budget_tokens in FAMILY_BUDGETS):
                raise ValidationError(f"in_family is incoherent for {key!r}, {question_id!r}")
            group_rows[question_id] = gold_recall_value
    checks.append("curve.csv header matches the frozen schema")

    if row_count != expected_census.curve_rows:
        raise ValidationError(
            f"curve.csv row count {row_count} != expected {expected_census.curve_rows}"
        )
    if len(expected_groups) != EXPECTED_GROUPS:
        raise ValidationError("internal error: frozen group count drifted")
    for key, group_rows in per_group_rows.items():
        if set(group_rows) != question_set:
            raise ValidationError(f"curve.csv group {key!r} does not cover every test question")
    checks.append(
        f"curve.csv has exactly {EXPECTED_GROUPS} groups x "
        f"{expected_census.test_questions} identical test question IDs"
    )

    for budget_tokens in ALL_BUDGETS:
        oracle = per_group_rows[(ORACLE_ARM, budget_tokens)]
        for arm in ARMS:
            values = per_group_rows[(arm, budget_tokens)]
            for question_id, value in values.items():
                if value > oracle[question_id] + FLOAT_ATOL:
                    raise ValidationError(
                        f"oracle_ceiling violated at budget={budget_tokens}, "
                        f"question={question_id!r}, arm={arm!r}: {value} > {oracle[question_id]}"
                    )
    checks.append("oracle_ceiling is never below another arm at any (question, budget)")

    return per_group_rows, {"curve_rows": row_count}, checks


def _recompute_single_source(
    per_group_rows: Mapping[tuple[str, int], Mapping[str, float]],
    *,
    test_pools,
) -> list[str]:
    """S5 gate 4: recompute ``topk_relevance`` and ``oracle_ceiling`` point-by-point.

    Imports the exact functions the runner used (``relevance_scores``,
    ``oracle_scores_for_pool``, ``greedy_admit``, ``gold_recall``); this module
    does not carry a second copy of any of those formulas.
    """

    checks: list[str] = []
    for budget_tokens in ALL_BUDGETS:
        budget = ContextBudget(max_tokens=budget_tokens)
        for arm in (TOPK_ARM, ORACLE_ARM):
            recorded = per_group_rows[(arm, budget_tokens)]
            for cached in test_pools:
                pool = cached.pool_at(budget)
                if arm == TOPK_ARM:
                    score_map = relevance_scores(pool)
                else:
                    score_map = oracle_scores_for_pool(pool, cached.gold_chunk_ids, budget)
                trace = greedy_admit(
                    selector=arm,
                    candidates=pool,
                    budget=budget,
                    score_fn=_lookup(score_map, budget),
                )
                recomputed = gold_recall(cached.gold_chunk_ids, trace.selected_chunk_ids)
                on_record = recorded[cached.question_id]
                if not math.isclose(recomputed, on_record, rel_tol=0.0, abs_tol=FLOAT_ATOL):
                    raise ValidationError(
                        f"single-source recomputation mismatch for arm={arm!r}, "
                        f"budget={budget_tokens}, question={cached.question_id!r}: "
                        f"recomputed={recomputed} != curve.csv={on_record}"
                    )
    checks.append(
        "topk_relevance and oracle_ceiling recomputed point-by-point from the "
        "cache-base with the runner's own scoring/selection/recall functions "
        "and match curve.csv exactly"
    )
    return checks


def _lookup(score_map: Mapping[str, float], budget: ContextBudget):
    from fuzzy_context.experiments.scoring import lookup_score_fn

    return lookup_score_fn(score_map, budget)


def _validate_label_isolation(
    manifest: Mapping[str, object], *, expected_census: RunCensus
) -> list[str]:
    """S5 gate 5: static, post-hoc isolation-of-label checks."""

    checks: list[str] = []
    identities = manifest.get("arm_identities")
    if not isinstance(identities, Mapping):
        raise ValidationError("run manifest lacks arm_identities")
    for arm in (TOPK_ARM, RERANKER_ARM):
        entry = identities.get(arm)
        if not isinstance(entry, Mapping) or entry.get("labels_consumed_hotpotqa") != 0:
            raise ValidationError(f"{arm} does not declare zero HotpotQA labels consumed")
    checks.append("topk_relevance and reranker_topk declare zero HotpotQA labels consumed")

    supervised = identities.get(SUPERVISED_ARM)
    if not isinstance(supervised, Mapping) or supervised.get("dev_questions_consumed") != 0:
        raise ValidationError("reranker_plus_supervised does not declare zero dev questions consumed")
    if supervised.get("training_questions") != expected_census.train_questions:
        raise ValidationError("reranker_plus_supervised training_questions differs from the expected census")
    checks.append("reranker_plus_supervised declares zero dev questions and the expected training census")

    if manifest.get("dev_rows_read") != 0:
        raise ValidationError("run manifest declares nonzero dev_rows_read")
    checks.append("run manifest declares dev_rows_read == 0")

    gbm_fits = manifest.get("gbm_fits")
    if not isinstance(gbm_fits, Mapping) or set(gbm_fits) != {str(b) for b in ALL_BUDGETS}:
        raise ValidationError("gbm_fits does not cover exactly the four frozen budgets")
    for budget_key, fit in gbm_fits.items():
        if not isinstance(fit, Mapping) or fit.get("dev_questions_consumed") != 0:
            raise ValidationError(f"GBM fit for budget {budget_key!r} did not declare zero dev questions")
        hyperparameters = fit.get("hyperparameters")
        if not isinstance(hyperparameters, Mapping) or hyperparameters.get("random_state") != GBM_SEED:
            raise ValidationError(f"GBM fit for budget {budget_key!r} was not seeded with {GBM_SEED}")
    checks.append(
        "exactly one GBM fit per frozen budget, seed 11, zero dev questions consumed; "
        "dynamic isolation (no label reaching the provider/feature/selector) is "
        "guaranteed by the commit's own test suite, whose code hash was verified "
        "in gate 1"
    )
    return checks


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    repository: Path | None = None,
    tracked_dirty_checker=_tracked_dirty,
    expected_census: RunCensus = STANDARD_CENSUS,
    expected_model_hashes: Mapping[str, str] = DEFAULT_MODEL_HASHES,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
) -> int:
    """Validate and publish the Item-12 analysis; injections exist only for tests."""

    args = _parse_args(argv)
    repository = (repository or Path(__file__).resolve().parents[1]).resolve()
    run_dir = Path(args.run)
    target = Path(args.out)

    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise SystemExit("refusing existing nonempty --out; choose a new generation")

    started = time.time()
    environment = {"python": sys.version, "numpy": np.__version__}
    analysis_manifest: dict[str, object] = {
        "schema_version": 1,
        "state": "running",
        "started_at_utc": _utc_now(),
        "ended_at_utc": None,
        "analysis_commit": _git_head(repository),
        "environment_at_start": environment,
        "bootstrap": {"replicates": bootstrap_replicates},
        "inputs": {
            "run_dir": str(run_dir.resolve()) if run_dir.exists() else str(run_dir),
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))

    def publish() -> None:
        if target.exists():
            if not target.is_dir() or any(target.iterdir()):
                raise ValidationError("output target became nonempty before publication")
            target.rmdir()
        staging.rename(target)

    try:
        run = _load_run(run_dir)
        checks = _validate_provenance(
            run,
            repository=repository,
            expected_model_hashes=expected_model_hashes,
            tracked_dirty_checker=tracked_dirty_checker,
        )

        cache_path, splits_path = _cache_and_splits_paths(run.manifest)
        split_manifest = load_manifest(splits_path)
        pools = load_pools(cache_path, splits=[TRAINING_SPLIT, EVALUATION_SPLIT])
        if any(pool.split == FORBIDDEN_SPLIT for pool in pools):
            raise ValidationError("dev entered the Item-12 cache-base reload")
        for pool in pools:
            if split_manifest.split_of(pool.question_id) != pool.split:
                raise ValidationError(
                    f"cache split disagrees with the frozen assignment for {pool.question_id!r}"
                )
        cache_pairs = {
            (pool.question_id, chunk_id) for pool in pools for chunk_id in pool.chunk_ids
        }
        question_splits = {pool.question_id: pool.split for pool in pools}
        pool_chunk_order = {pool.question_id: pool.chunk_ids for pool in pools}
        test_pools = tuple(pool for pool in pools if pool.split == EVALUATION_SPLIT)
        test_question_ids = tuple(sorted(pool.question_id for pool in test_pools))

        score_counts, score_checks = _validate_scores(
            run.scores_path,
            expected_census=expected_census,
            cache_pairs=cache_pairs,
            question_splits=question_splits,
            pool_chunk_order=pool_chunk_order,
        )
        checks.extend(score_checks)

        per_group_rows, curve_counts, curve_checks = _validate_curve(
            run.curve_path,
            expected_census=expected_census,
            test_question_ids=test_question_ids,
        )
        checks.extend(curve_checks)

        checks.extend(_recompute_single_source(per_group_rows, test_pools=test_pools))
        checks.extend(_validate_label_isolation(run.manifest, expected_census=expected_census))

        groups = {
            (arm, budget): np.asarray(
                [per_group_rows[(arm, budget)][question_id] for question_id in test_question_ids],
                dtype=float,
            )
            for arm in ARMS
            for budget in ALL_BUDGETS
        }
        curve = ValidatedRerankerCurve(test_question_ids, groups)

        validation_report = {
            "valid": True,
            "checks": checks,
            "observed": {**score_counts, **curve_counts, "test_questions": len(test_question_ids)},
        }
        _atomic_json(validation_report, staging / "validation_report.json")

        hypothesis_rows, summary = analyze(curve, bootstrap_replicates=bootstrap_replicates)
        _atomic_csv(hypothesis_rows, HYPOTHESIS_FIELDS, staging / "hypothesis_tests.csv")
        _atomic_json(summary, staging / "summary.json")

        script_path = Path(__file__).resolve()
        analysis_module_path = repository / ANALYSIS_MODULE
        analysis_manifest.update(
            {
                "state": "completed",
                "ended_at_utc": _utc_now(),
                "elapsed_seconds": round(time.time() - started, 3),
                "run_input_sha256": {
                    "manifest.json": sha256_file(run.manifest_path),
                    "reranker_scores.csv": sha256_file(run.scores_path),
                    "curve.csv": sha256_file(run.curve_path),
                },
                "text_hash_method": TEXT_HASH_METHOD,
                "normative_document_sha256": {
                    PLAN_DOCUMENT: sha256_file_eol_normalized(repository / PLAN_DOCUMENT),
                    PREREGISTRATION_DOCUMENT: sha256_file_eol_normalized(
                        repository / PREREGISTRATION_DOCUMENT
                    ),
                    ADDENDUM_DOCUMENT: sha256_file_eol_normalized(repository / ADDENDUM_DOCUMENT),
                },
                "code_sha256": {
                    "analyze_item12_reranker.py": sha256_file_eol_normalized(script_path),
                    ANALYSIS_MODULE: sha256_file_eol_normalized(analysis_module_path),
                },
                "run_commit": run.manifest.get("environment_at_start", {}).get("git_commit"),
                "metric": "gold-paragraph recall; not task accuracy",
            }
        )
        _atomic_json(analysis_manifest, staging / "analysis_manifest.json")

        if sorted(path.name for path in staging.iterdir()) != sorted(OUTPUT_NAMES):
            raise ValidationError("internal error: unexpected staged output set")
        publish()
        print(json.dumps({"status": "completed", "out": str(target.resolve())}, indent=2))
        return 0
    except BaseException as error:
        for name in OUTPUT_NAMES:
            (staging / name).unlink(missing_ok=True)
        try:
            staging.rmdir()
        except OSError:
            pass
        if isinstance(error, ValidationError):
            raise SystemExit(str(error)) from error
        raise


if __name__ == "__main__":
    raise SystemExit(main())
