"""Reproducible post-processing for the pre-registered item-11 curve.

This script reads the immutable raw curve and runner manifest.  It never edits
either input and does not train a model.  The statistical rules are frozen in
the 2026-09-19 analysis plan and its 2026-09-20 pre-run addendum; where they
conflict, the addendum wins.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from fuzzy_context.experiments import CONTROL_BUDGETS, FAMILY_BUDGETS
from fuzzy_context.experiments.data_efficiency import ARMS, N_GRID, SEEDS, cells
from fuzzy_context.experiments.runtime import sha256_file


DEFAULT_RAW = Path("artifacts/data_efficiency")
DEFAULT_OUT = DEFAULT_RAW / "analysis"
BOOTSTRAP_SEED = 20260919
DEFAULT_BOOTSTRAP_REPLICATES = 10_000
ACCEPTED_RUNNER_COMMIT = "fa2d317b3041a54b372ffe60177d3f31638958df"
RUNNER_SCHEMA_VERSION = 2
ALPHA = 0.05
P3_MARGIN = 0.02
P4_MARGIN = 0.10
POSITIVE_N_GRID = tuple(n for n in N_GRID if n > 0)
RUN_NORMATIVE_DOCUMENTS = (
    "docs/reviews/stats_item11_plano_2026-09-19.md",
    "docs/reviews/stats_item11_adendo_pre_run_2026-09-20.md",
)
ANALYSIS_NORMATIVE_DOCUMENTS = (
    *RUN_NORMATIVE_DOCUMENTS,
    "docs/reviews/stats_item11_adendo_execucao_pre_analise_2026-09-20.md",
)
REQUIRED_COLUMNS = (
    "cell_id", "arm", "n", "seed", "budget_tokens", "in_family",
    "question_id", "gold_recall", "selected_tokens", "n_selected",
)
OUTPUT_NAMES = (
    "hypothesis_tests.csv",
    "table_resultado_completo.csv",
    "summary.json",
    "n_star_distribution.csv",
    "validation_report.json",
)


class ValidationError(ValueError):
    """The raw run is invalid; inference must not start."""


@dataclass(frozen=True)
class GroupIdentity:
    arm: str
    n: int | None
    seed: int | None
    budget: int


@dataclass
class ValidatedCurve:
    questions: tuple[str, ...]
    groups: dict[GroupIdentity, np.ndarray]
    manifest: dict[str, object]
    row_count: int


@dataclass(frozen=True)
class BootstrapPlan:
    """The one E1 index matrix shared by every family and E4."""

    indices: np.ndarray

    @classmethod
    def build(cls, n_questions: int, replicates: int) -> BootstrapPlan:
        if n_questions <= 0 or replicates <= 0:
            raise ValueError("bootstrap dimensions must be positive")
        if n_questions > np.iinfo(np.uint16).max:
            raise ValueError("question count exceeds the exact uint16 index representation")
        rng = np.random.default_rng(BOOTSTRAP_SEED)  # exactly once per analysis
        indices = np.empty((replicates, n_questions), dtype=np.uint16)
        offset = 0
        while offset < replicates:
            width = min(128, replicates - offset)
            # Default int64 generation preserves the exact conceptual E1 stream;
            # uint16 is only the lossless storage representation (N=3,689).
            indices[offset:offset + width] = rng.integers(
                0, n_questions, size=(width, n_questions), endpoint=False
            )
            offset += width
        return cls(indices)

    @property
    def replicates(self) -> int:
        return int(self.indices.shape[0])

    def means(self, vectors: Sequence[np.ndarray]) -> np.ndarray:
        matrix = np.stack(vectors)
        if matrix.shape[1] != self.indices.shape[1]:
            raise ValueError("bootstrap vectors are not aligned to the global I matrix")
        result = np.empty((len(vectors), self.replicates), dtype=float)
        offset = 0
        while offset < self.replicates:
            stop = min(offset + 128, self.replicates)
            block = self.indices[offset:stop]
            for row, vector in enumerate(matrix):
                result[row, offset:stop] = vector[block].mean(axis=1)
            offset = stop
        return result


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(payload: Mapping[str, object], path: Path) -> None:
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


def _atomic_csv(rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Canonical Holm step-down adjusted p-values, stable across ties."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.any(~np.isfinite(values)):
        raise ValueError("Holm requires a finite non-empty vector")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    adjusted_ranked = np.maximum.accumulate(
        np.asarray([(len(values) - index) * value for index, value in enumerate(ranked)])
    )
    adjusted_ranked = np.minimum(adjusted_ranked, 1.0)
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return adjusted.tolist()


def holm_local_alphas(p_values: Sequence[float], alpha: float = ALPHA) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    for rank, original_index in enumerate(order):
        result[original_index] = alpha / (len(values) - rank)
    return result.tolist()


def suffix_n_star(grid: Sequence[int], rejections: Sequence[bool]) -> int | None:
    """A6: smallest n whose test and every larger-n test reject."""
    if len(grid) != len(rejections) or sorted(grid) != list(grid):
        raise ValueError("n-star requires an aligned ascending grid")
    for index, n in enumerate(grid):
        if all(rejections[index:]):
            return n
    return None


def count_greater_equal_sorted(sorted_values: np.ndarray, threshold: float) -> int:
    """Count ``>=`` exactly as E1/E4, including ties at the threshold."""
    return int(len(sorted_values) - np.searchsorted(sorted_values, threshold, side="left"))


def _question_set_sha256(question_ids: Sequence[str]) -> str:
    payload = json.dumps(sorted(question_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_cell_id(cell_id: str, budget: int) -> GroupIdentity:
    try:
        arm, n_part, seed_part = cell_id.split(":")
        n_text = n_part.removeprefix("n=")
        seed_text = seed_part.removeprefix("seed=")
        n = None if n_text == "None" else int(n_text)
        seed = None if seed_text == "None" else int(seed_text)
    except (ValueError, TypeError) as error:
        raise ValidationError(f"invalid manifest cell_id {cell_id!r}") from error
    return GroupIdentity(arm, n, seed, budget)


def _git_head(repository: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValidationError("cannot verify the analysis git commit") from error


def _analysis_provenance(repository: Path, *, allow_nonstandard: bool) -> dict[str, object]:
    commit = _git_head(repository)
    script = Path(__file__).resolve()
    if not allow_nonstandard:
        try:
            subprocess.check_call(
                ["git", "merge-base", "--is-ancestor", ACCEPTED_RUNNER_COMMIT, commit],
                cwd=repository, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.check_call(
                ["git", "ls-files", "--error-unmatch", str(script.relative_to(repository))],
                cwd=repository, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            dirty = subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=repository, text=True,
            ).strip()
            if dirty:
                raise ValidationError("standard analysis requires a clean tracked worktree matching HEAD")
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValidationError("analysis must be tracked at HEAD descending from accepted runner") from error
    return {"git_commit": commit, "code_sha256": sha256_file(script)}


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_manifest(
    manifest: dict[str, object], curve_path: Path, repository: Path, oracle_path: Path,
    *, allow_nonstandard: bool,
) -> tuple[dict[GroupIdentity, str], list[str]]:
    checks: list[str] = []
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != RUNNER_SCHEMA_VERSION:
        raise ValidationError("runner schema_version is incompatible")
    if any(manifest.get(key) != value for key, value in (
        ("training_split", "train"), ("evaluation_split", "test"), ("refused_split", "dev"),
    )):
        raise ValidationError("runner split identities must be train/test/dev-refused")
    if manifest.get("state") != "completed" or manifest.get("exit_code") != 0:
        raise ValidationError("runner manifest is not completed with exit_code 0")
    checks.append("runner manifest completed")

    recorded_hashes = manifest.get("sha256")
    if not isinstance(recorded_hashes, Mapping):
        raise ValidationError("runner manifest lacks artifact hashes")
    recorded_sha = recorded_hashes.get("curve.csv")
    actual_sha = sha256_file(curve_path)
    if recorded_sha != actual_sha:
        raise ValidationError("curve.csv hash differs from runner manifest")
    checks.append("curve.csv SHA-256 matches runner manifest")
    try:
        oracle_sha = sha256_file(oracle_path)
    except OSError as error:
        raise ValidationError("required oracle_ceiling.json is missing or unreadable") from error
    if recorded_hashes.get("oracle_ceiling.json") != oracle_sha:
        raise ValidationError("oracle_ceiling.json hash differs from runner manifest")
    checks.append("oracle_ceiling.json SHA-256 matches runner manifest")

    environment = manifest.get("environment_at_start")
    if not isinstance(environment, Mapping) or environment.get("git_dirty") is not False:
        raise ValidationError("runner environment must record git_dirty=false")
    if not allow_nonstandard and environment.get("git_commit") != ACCEPTED_RUNNER_COMMIT:
        raise ValidationError("runner commit is not the accepted runner commit")
    checks.append("runner provenance validated independently of analysis HEAD")

    recorded_documents = manifest.get("normative_documents")
    if not isinstance(recorded_documents, Mapping):
        raise ValidationError("manifest lacks normative document hashes")
    for relative in RUN_NORMATIVE_DOCUMENTS:
        entry = recorded_documents.get(relative)
        if not isinstance(entry, Mapping) or entry.get("sha256") != sha256_file(repository / relative):
            raise ValidationError(f"normative document hash mismatch: {relative}")
    checks.append("analysis plan and pre-run addendum hashes match")

    for field in ("cache", "code", "gold_chunks_census", "matrix", "counts"):
        if not isinstance(manifest.get(field), Mapping):
            raise ValidationError(f"manifest lacks required provenance field {field!r}")
    checks.append("cache/code/census/matrix/count provenance present")

    matrix = manifest["matrix"]
    counts = manifest["counts"]
    assert isinstance(matrix, Mapping) and isinstance(counts, Mapping)
    if any(counts.get(name) != matrix.get(expected) for name, expected in (
        ("actual_groups", "expected_groups"),
        ("expected_groups", "expected_groups"),
        ("expected_questions_per_group", "expected_questions_per_group"),
        ("actual_rows", "expected_rows"),
        ("expected_rows", "expected_rows"),
    )):
        raise ValidationError("runner manifest completeness counts disagree")
    budgets = matrix.get("budgets")
    cell_ids = matrix.get("cell_ids")
    if not isinstance(budgets, list) or not isinstance(cell_ids, list):
        raise ValidationError("manifest matrix lacks budgets or cell IDs")
    if len(set(budgets)) != len(budgets) or len(set(cell_ids)) != len(cell_ids):
        raise ValidationError("manifest matrix contains duplicate budgets or cell IDs")
    if any(not _is_sha256(matrix.get(key)) for key in (
        "train_question_set_sha256", "test_question_set_sha256",
    )):
        raise ValidationError("manifest lacks valid train/test question fingerprints")
    census = manifest["gold_chunks_census"]
    for split in ("train", "test"):
        entry = census.get(split)
        if not isinstance(entry, Mapping) or entry.get("questions") != manifest.get(f"n_{split}_questions"):
            raise ValidationError("split question counts disagree with gold census")
    if manifest.get("n_test_questions") != matrix.get("expected_questions_per_group"):
        raise ValidationError("test count differs from matrix")
    expected: dict[GroupIdentity, str] = {}
    for budget_value in budgets:
        budget = int(budget_value)
        for cell_id_value in cell_ids:
            cell_id = str(cell_id_value)
            identity = _parse_cell_id(cell_id, budget)
            expected[identity] = f"{cell_id}:budget={budget}"
    if len(expected) != int(matrix["expected_groups"]):
        raise ValidationError("manifest matrix group count is internally inconsistent")
    identities = manifest.get("arm_identities")
    if not isinstance(identities, Mapping) or set(identities) != set(expected.values()):
        raise ValidationError("arm_identities keys must exactly match declared groups")
    for identity, key in expected.items():
        entry = identities[key]
        if not isinstance(entry, Mapping):
            raise ValidationError("arm identity must be an object")
        if identity.arm != "gbm_n" or not identity.n:
            continue
        paragraphs = entry.get("n_training_paragraphs")
        iterations = entry.get("n_iter_")
        params = entry.get("hyperparameters")
        if (
            type(paragraphs) is not int or paragraphs <= 0
            or entry.get("labels_consumed_paragraphs") != paragraphs
            or entry.get("labels_consumed_questions") != identity.n
            or entry.get("sample_seed") != identity.seed
            or entry.get("early_stopping_auto_threshold_crossed") is not (paragraphs > 10_000)
            or entry.get("do_early_stopping_") is not (paragraphs > 10_000)
            or type(iterations) is not int or not 1 <= iterations <= 100
            or (paragraphs <= 10_000 and iterations != 100)
            or entry.get("validation_fraction") != 0.1
            or entry.get("sklearn_version") != "1.7.0"
            or not isinstance(params, Mapping)
            or any(params.get(name) != value for name, value in (
                ("early_stopping", "auto"), ("validation_fraction", 0.1),
                ("max_iter", 100), ("max_depth", 3), ("random_state", identity.seed),
            ))
        ):
            raise ValidationError(f"GBM A1 provenance missing or inconsistent: {key}")
    checks.append("exact arm identities and frozen GBM A1 fields validated")

    if not allow_nonstandard:
        if (
            int(matrix.get("expected_groups", -1)) != 308
            or int(matrix.get("expected_questions_per_group", -1)) != 3689
            or int(matrix.get("expected_rows", -1)) != 1_136_212
            or list(budgets) != [256, 512, 1024, 2048]
            or matrix.get("arms") != list(ARMS)
            or matrix.get("seeds") != list(SEEDS)
            or matrix.get("n_grid") != list(N_GRID)
            or cell_ids != [cell.cell_id for cell in cells()]
            or matrix.get("limit_train") is not None
            or matrix.get("limit_test") is not None
        ):
            raise ValidationError("input is not the pre-registered standard 308-group run")
        cache = manifest["cache"]
        census = manifest["gold_chunks_census"]
        code = manifest["code"]
        assert isinstance(cache, Mapping) and isinstance(census, Mapping)
        assert isinstance(code, Mapping)
        build_manifest = cache.get("build_manifest")
        train_census = census.get("train")
        test_census = census.get("test")
        if (
            not isinstance(build_manifest, Mapping)
            or cache.get("sha256") != build_manifest.get("recorded_cache_sha256")
            or not isinstance(train_census, Mapping)
            or train_census.get("questions") != 1488
            or not isinstance(test_census, Mapping)
            or test_census.get("questions") != 3689
            or not all(_is_sha256(code.get(name))
                       for name in ("runner_sha256", "source_tree_sha256"))
        ):
            raise ValidationError("standard cache/code/gold-census provenance is incompatible")
        checks.append("standard matrix is exactly 308 x 3689 = 1,136,212 rows")
    else:
        checks.append("nonstandard question count explicitly allowed for a bounded test")
    return expected, checks


def _validate_curve_impl(
    curve_path: Path, manifest_path: Path, *, oracle_path: Path | None = None,
    allow_nonstandard: bool = False,
) -> tuple[ValidatedCurve, dict[str, object]]:
    repository = Path(__file__).resolve().parents[1]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValidationError(f"cannot read runner manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise ValidationError("runner manifest must be an object")
    expected, checks = _validate_manifest(
        manifest, curve_path, repository, oracle_path or DEFAULT_RAW / "oracle_ceiling.json",
        allow_nonstandard=allow_nonstandard
    )

    with curve_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != REQUIRED_COLUMNS:
            raise ValidationError("curve.csv header is incompatible")
        first = next(reader, None)
        if first is None:
            raise ValidationError("curve.csv is empty")
        first_cell = first["cell_id"]
        question_ids = [first["question_id"]]
        for row in reader:
            if row["cell_id"] == first_cell:
                question_ids.append(row["question_id"])
    if not question_ids or len(set(question_ids)) != len(question_ids):
        raise ValidationError("first curve group has duplicate or missing question IDs")
    question_ids.sort()
    question_index = {question: index for index, question in enumerate(question_ids)}
    n_questions = len(question_ids)
    matrix = manifest["matrix"]
    assert isinstance(matrix, Mapping)
    if n_questions != int(matrix["expected_questions_per_group"]):
        raise ValidationError("question count differs from the manifest")
    census = manifest["gold_chunks_census"]
    assert isinstance(census, Mapping)
    test_census = census.get("test")
    if not isinstance(test_census, Mapping) or test_census.get("questions") != n_questions:
        raise ValidationError("gold_chunks_census test count differs from the curve")
    recorded_q_hash = matrix.get("test_question_set_sha256")
    if recorded_q_hash != _question_set_sha256(question_ids):
        raise ValidationError("test question-set hash differs from the manifest")

    groups = {identity: np.full(n_questions, np.nan) for identity in expected}
    cell_keys = {key: identity for identity, key in expected.items()}
    row_count = 0
    with curve_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row_count += 1
            identity = cell_keys.get(row["cell_id"])
            if identity is None:
                raise ValidationError(f"unexpected cell {row['cell_id']!r}")
            index = question_index.get(row["question_id"])
            if index is None:
                raise ValidationError("question sets differ between groups")
            target = groups[identity]
            if not np.isnan(target[index]):
                raise ValidationError("duplicate (cell, question_id) key")
            try:
                recall = float(row["gold_recall"])
                selected_tokens = int(row["selected_tokens"])
                n_selected = int(row["n_selected"])
                row_n = None if row["n"] == "" else int(row["n"])
                row_seed = None if row["seed"] == "" else int(row["seed"])
                row_budget = int(row["budget_tokens"])
                row_in_family = int(row["in_family"])
            except (TypeError, ValueError) as error:
                raise ValidationError("curve contains a truncated or nonnumeric row") from error
            if (
                not math.isfinite(recall) or not 0 <= recall <= 1
                or selected_tokens < 0 or selected_tokens > identity.budget
                or n_selected < 0
                or row_in_family != int(identity.budget in FAMILY_BUDGETS)
                or (row["arm"], row_n, row_seed, row_budget)
                != (identity.arm, identity.n, identity.seed, identity.budget)
            ):
                raise ValidationError("curve row violates identity, recall, or budget bounds")
            target[index] = recall

    if row_count != int(matrix["expected_rows"]) or any(np.isnan(value).any() for value in groups.values()):
        raise ValidationError("curve does not contain every declared group/question pair")
    checks.extend((
        "unique complete key for every declared group/question pair",
        "finite recall in [0,1] and selected_tokens within budget",
        "identical question set in every group",
    ))

    for budget in matrix["budgets"]:
        budget = int(budget)
        logistic_floor = groups[GroupIdentity("logistic_n", 0, SEEDS[0], budget)]
        gbm_floor = groups[GroupIdentity("gbm_n", 0, SEEDS[0], budget)]
        if not np.array_equal(logistic_floor, gbm_floor):
            raise ValidationError("logistic_n=0 and gbm_n=0 differ pointwise")
        oracle = groups[GroupIdentity("oracle_ceiling", None, None, budget)]
        for identity, values in groups.items():
            if identity.budget == budget and np.any(oracle < values):
                raise ValidationError("oracle is below another arm on at least one question")
    checks.extend((
        "logistic_n=0 equals gbm_n=0 pointwise",
        "oracle ceiling is never below another arm",
    ))
    observed = {
        "groups": len(groups),
        "questions_per_group": n_questions,
        "rows": row_count,
    }
    report = {"valid": True, "checks": checks, "observed": observed}
    return ValidatedCurve(tuple(question_ids), groups, manifest, row_count), report


def validate_curve(
    curve_path: Path, manifest_path: Path, *, oracle_path: Path | None = None,
    allow_nonstandard: bool = False,
) -> tuple[ValidatedCurve, dict[str, object]]:
    """Normalize malformed or unreadable structural inputs to the E5 invalid state."""
    try:
        return _validate_curve_impl(
            curve_path, manifest_path, oracle_path=oracle_path,
            allow_nonstandard=allow_nonstandard,
        )
    except ValidationError:
        raise
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        raise ValidationError(
            f"structural validation failed ({type(error).__name__}): {error}"
        ) from error


def _aggregate(curve: ValidatedCurve) -> dict[tuple[str, int | None, int], np.ndarray]:
    buckets: dict[tuple[str, int | None, int], list[np.ndarray]] = {}
    for identity, values in curve.groups.items():
        buckets.setdefault((identity.arm, identity.n, identity.budget), []).append(values)
    return {key: np.mean(np.stack(values), axis=0) for key, values in buckets.items()}


def _upper_p(estimate: float, margin: float, errors: np.ndarray) -> float:
    return float((1 + np.count_nonzero(errors >= estimate - margin)) / (len(errors) + 1))


def _lower_p(estimate: float, margin: float, errors: np.ndarray) -> float:
    return float((1 + np.count_nonzero(errors <= estimate - margin)) / (len(errors) + 1))


def _basic_lower(estimate: float, errors: np.ndarray, alpha: float) -> float:
    return float(estimate - np.quantile(errors, 1 - alpha, method="higher"))


def _basic_upper(estimate: float, errors: np.ndarray, alpha: float) -> float:
    return float(estimate - np.quantile(errors, alpha, method="lower"))


def _sign_robustness(diff: np.ndarray) -> dict[str, object]:
    wins = int(np.count_nonzero(diff > 0))
    losses = int(np.count_nonzero(diff < 0))
    discordant = wins + losses
    p_value = (
        float(binomtest(wins, discordant, 0.5, alternative="greater").pvalue)
        if discordant else 1.0
    )
    return {
        "sign_estimand": "win_probability_among_discordant_pairs",
        "sign_win_probability": wins / discordant if discordant else "",
        "sign_role": "descriptive robustness only; never determines verdict",
        "sign_wins": wins,
        "sign_losses": losses,
        "sign_discordant": discordant,
        "sign_p_value_descriptive": p_value,
    }


def _family_rows(
    prediction: str,
    labels: Sequence[dict[str, object]],
    diffs: Sequence[np.ndarray],
    *,
    margin: float,
    bootstrap: BootstrapPlan,
    simultaneous_bonferroni: bool = False,
) -> tuple[list[dict[str, object]], np.ndarray, list[float]]:
    boot = bootstrap.means(diffs)
    estimates = [float(diff.mean()) for diff in diffs]
    errors = boot - np.asarray(estimates)[:, None]
    # E1 is literal: center each question BEFORE resampling. The basic bound
    # errors above are a different object; cancellation can change exact ties.
    null = bootstrap.means([diff - estimate + margin for diff, estimate in zip(diffs, estimates)]) - margin
    raw = [_upper_p(est, margin, value) for est, value in zip(estimates, null)]
    adjusted = holm_adjust(raw)
    local = holm_local_alphas(raw)
    rows: list[dict[str, object]] = []
    for index, (label, diff, estimate) in enumerate(zip(labels, diffs, estimates)):
        bound_alpha = ALPHA / len(diffs) if simultaneous_bonferroni else local[index]
        row = {
            "prediction": prediction,
            **label,
            "estimand": "paired_mean_difference",
            "estimate": estimate,
            "margin": margin,
            "alternative": "greater",
            "p_value_raw": raw[index],
            "p_value_holm": adjusted[index],
            "p_value_confirm_iut": "",
            "p_value_refute_raw": "",
            "p_value_refute_holm": "",
            "holm_reject": int(adjusted[index] <= ALPHA),
            "lower_bound": _basic_lower(estimate, errors[index], bound_alpha),
            "upper_bound": "",
            "bound_confidence": 1 - bound_alpha,
            "lower_bound_confidence": 1 - bound_alpha,
            "upper_bound_confidence": "",
            "lower_bound_method": "bonferroni_basic" if simultaneous_bonferroni else "holm_rank_basic",
            "upper_bound_method": "",
            "simultaneous_bound_method": (
                "bonferroni_basic" if simultaneous_bonferroni else "holm_rank_basic"
            ),
            **(_sign_robustness(diff) if prediction in {"P2", "P5"} else {}),
        }
        rows.append(row)
    return rows, boot, adjusted


def _p4_rows(
    aggregate: Mapping[tuple[str, int | None, int], np.ndarray],
    bootstrap: BootstrapPlan,
) -> tuple[list[dict[str, object]], str]:
    specs = (
        ("topk_relevance", None),
        ("fuzzy_20rules", None),
        ("logistic_n", 1488),
        ("gbm_n", 1488),
    )
    oracle = aggregate[("oracle_ceiling", None, 512)]
    gaps = [oracle - aggregate[(arm, n, 512)] for arm, n in specs]
    boot = bootstrap.means(gaps)
    estimates = [float(gap.mean()) for gap in gaps]
    errors = boot - np.asarray(estimates)[:, None]
    null = bootstrap.means([gap - estimate + P4_MARGIN for gap, estimate in zip(gaps, estimates)]) - P4_MARGIN
    confirm_p = [_upper_p(est, P4_MARGIN, value) for est, value in zip(estimates, null)]
    refute_raw = [_lower_p(est, P4_MARGIN, value) for est, value in zip(estimates, null)]
    refute_adjusted = holm_adjust(refute_raw)
    rows = []
    for index, ((arm, n), gap, estimate) in enumerate(zip(specs, gaps, estimates)):
        rows.append(
            {
                "prediction": "P4",
                "arm": arm,
                "n": "" if n is None else n,
                "budget_tokens": 512,
                "contrast": "oracle_ceiling - arm",
                "estimand": "paired_mean_difference",
                "estimate": estimate,
                "margin": P4_MARGIN,
                "alternative": "ternary: greater(IUT) / less(Holm)",
                "p_value_raw": confirm_p[index],
                "p_value_holm": refute_adjusted[index],
                "p_value_confirm_iut": confirm_p[index],
                "p_value_refute_raw": refute_raw[index],
                "p_value_refute_holm": refute_adjusted[index],
                "holm_reject": int(refute_adjusted[index] <= ALPHA),
                "lower_bound": _basic_lower(estimate, errors[index], ALPHA),
                "upper_bound": _basic_upper(estimate, errors[index], ALPHA / len(gaps)),
                "bound_confidence": "",
                "lower_bound_confidence": 0.95,
                "upper_bound_confidence": 1 - ALPHA / len(gaps),
                "lower_bound_method": "IUT_basic",
                "upper_bound_method": "bonferroni_basic",
                "simultaneous_bound_method": "IUT lower; Bonferroni upper; Holm-m4 refutation",
            }
        )
    confirmed = all(
        _basic_lower(estimate, error, ALPHA) > P4_MARGIN
        for estimate, error in zip(estimates, errors)
    )
    refuted = any(value <= ALPHA for value in refute_adjusted)
    if confirmed and refuted:
        raise RuntimeError("internal contradiction: P4 is both confirmed and refuted")
    if confirmed:
        verdict = "confirmed"
    elif refuted:
        verdict = "refuted"
    else:
        verdict = "indeterminate"
    return rows, verdict


def bootstrap_n_star_distribution(
    diffs_by_n: Mapping[int, np.ndarray], bootstrap: BootstrapPlan,
) -> tuple[list[int | None], dict[str, object]]:
    """E4: conditional stability using fixed empirical-null vectors, not B²."""
    grid = tuple(POSITIVE_N_GRID)
    if set(diffs_by_n) != set(grid):
        raise ValueError("n-star stability requires all eight positive n values")
    vectors = [diffs_by_n[n] for n in grid]
    boot = bootstrap.means(vectors)
    b = bootstrap.replicates
    estimates = np.asarray([float(vector.mean()) for vector in vectors])
    null_vectors = bootstrap.means([vector - estimate for vector, estimate in zip(vectors, estimates)])
    sorted_null = np.sort(null_vectors, axis=1)
    outcomes: list[int | None] = []
    for replicate in range(b):
        p_values = []
        for row in range(len(grid)):
            t_observed = boot[row, replicate]
            count_ge = count_greater_equal_sorted(sorted_null[row], t_observed)
            p_values.append((1 + count_ge) / (b + 1))
        adjusted = holm_adjust(p_values)
        outcomes.append(suffix_n_star(grid, [value <= ALPHA for value in adjusted]))
    return outcomes, {
        "name": "conditional bootstrap stability over fixed empirical-null vectors",
        "is_confidence_interval": False,
        "holm_recomputed_per_replicate": True,
        "nested_bootstrap": False,
    }


def _table_rows(
    curve: ValidatedCurve,
    aggregate: Mapping[tuple[str, int | None, int], np.ndarray],
    bootstrap: BootstrapPlan,
    hypothesis_rows: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    keys = sorted(
        aggregate,
        key=lambda key: (key[2], ARMS.index(key[0]), -1 if key[1] is None else key[1]),
    )
    vectors = [aggregate[key] for key in keys]
    boot = bootstrap.means(vectors)
    rows = []
    for index, (arm, n, budget) in enumerate(keys):
        per_seed = [
            float(values.mean()) for identity, values in curve.groups.items()
            if (identity.arm, identity.n, identity.budget) == (arm, n, budget)
        ]
        low, high = np.quantile(boot[index], [0.025, 0.975], method="linear")
        topk = aggregate[("topk_relevance", None, budget)]
        discordant = int(np.count_nonzero(vectors[index] != topk))
        rows.append(
            {
                "arm": arm,
                "n": "" if n is None else n,
                "budget_tokens": budget,
                "n_questions": len(curve.questions),
                "n_seeds_aggregated": len(per_seed),
                "mean_gold_recall": float(vectors[index].mean()),
                "ci_lower_95_descriptive": float(low),
                "ci_upper_95_descriptive": float(high),
                "ci_method": "question-cluster percentile; descriptive",
                "seed_mean_min": min(per_seed),
                "seed_mean_max": max(per_seed),
                "seed_mean_amplitude": max(per_seed) - min(per_seed),
                "n_discordant_vs_topk": discordant,
                "sign_robustness_insufficient_lt30": int(discordant < 30),
                "confirmatory_source": "hypothesis_tests.csv",
                "confirmatory_family_bounds": json.dumps([
                    row for row in hypothesis_rows
                    if row["budget_tokens"] == budget and (
                        (row["arm"] == arm and row["n"] == ("" if n is None else n))
                        or (arm == "topk_relevance" and row["prediction"] in {"P2", "P3"})
                        or (arm == "oracle_ceiling" and row["prediction"] == "P4")
                        or (arm == "logistic_n" and n == 1488 and row["prediction"] == "P5")
                    )
                ], separators=(",", ":")),
            }
        )
    return rows


HYPOTHESIS_FIELDS = (
    "prediction", "arm", "n", "budget_tokens", "contrast", "estimand",
    "estimate", "margin", "alternative", "p_value_raw", "p_value_holm",
    "p_value_confirm_iut", "p_value_refute_raw", "p_value_refute_holm",
    "holm_reject", "lower_bound", "upper_bound", "bound_confidence",
    "simultaneous_bound_method", "sign_wins", "sign_losses",
    "sign_discordant", "sign_p_value_descriptive",
    "sign_estimand", "sign_win_probability", "sign_role",
    "lower_bound_confidence", "upper_bound_confidence",
    "lower_bound_method", "upper_bound_method",
)
TABLE_FIELDS = (
    "arm", "n", "budget_tokens", "n_questions", "n_seeds_aggregated",
    "mean_gold_recall", "ci_lower_95_descriptive", "ci_upper_95_descriptive",
    "ci_method", "seed_mean_min", "seed_mean_max", "seed_mean_amplitude",
    "n_discordant_vs_topk", "sign_robustness_insufficient_lt30",
    "confirmatory_source", "confirmatory_family_bounds",
)


def analyze(curve: ValidatedCurve, *, bootstrap_replicates: int) -> tuple[
    list[dict[str, object]], list[dict[str, object]], dict[str, object],
    list[dict[str, object]],
]:
    aggregate = _aggregate(curve)
    bootstrap = BootstrapPlan.build(len(curve.questions), bootstrap_replicates)
    hypothesis_rows: list[dict[str, object]] = []

    p1_details = []
    p1_confirmed = True
    for budget in (*FAMILY_BUDGETS, *CONTROL_BUDGETS):
        floor = aggregate[("logistic_n", 0, budget)]
        topk = aggregate[("topk_relevance", None, budget)]
        difference = float((floor - topk).mean())
        p1_details.append({"budget_tokens": budget, "floor_minus_topk_mean": difference})
        p1_confirmed &= difference <= 0

    p2_diffs = [
        aggregate[("logistic_n", n, 512)] - aggregate[("topk_relevance", None, 512)]
        for n in POSITIVE_N_GRID
    ]
    p2_labels = [
        {"arm": "logistic_n", "n": n, "budget_tokens": 512,
         "contrast": "logistic_n - topk_relevance"}
        for n in POSITIVE_N_GRID
    ]
    p2_rows, _p2_boot, p2_adjusted = _family_rows(
        "P2", p2_labels, p2_diffs, margin=0.0, bootstrap=bootstrap,
        simultaneous_bonferroni=True,
    )
    hypothesis_rows.extend(p2_rows)
    observed_n_star = suffix_n_star(
        POSITIVE_N_GRID, [value <= ALPHA for value in p2_adjusted]
    )

    p3_labels, p3_diffs = [], []
    for budget in FAMILY_BUDGETS:
        for arm in ("logistic_n", "gbm_n"):
            p3_labels.append(
                {"arm": arm, "n": 1488, "budget_tokens": budget,
                 "contrast": f"{arm} - topk_relevance"}
            )
            p3_diffs.append(
                aggregate[(arm, 1488, budget)]
                - aggregate[("topk_relevance", None, budget)]
            )
    p3_rows, _p3_boot, p3_adjusted = _family_rows(
        "P3", p3_labels, p3_diffs, margin=P3_MARGIN,
        bootstrap=bootstrap, simultaneous_bonferroni=True,
    )
    hypothesis_rows.extend(p3_rows)

    p4_rows, p4_verdict = _p4_rows(aggregate, bootstrap)
    hypothesis_rows.extend(p4_rows)

    p5_labels, p5_diffs = [], []
    for budget in FAMILY_BUDGETS:
        p5_labels.append(
            {"arm": "gbm_n", "n": 1488, "budget_tokens": budget,
             "contrast": "gbm_n - logistic_n"}
        )
        p5_diffs.append(
            aggregate[("gbm_n", 1488, budget)]
            - aggregate[("logistic_n", 1488, budget)]
        )
    p5_rows, _p5_boot, p5_adjusted = _family_rows(
        "P5", p5_labels, p5_diffs, margin=0.0, bootstrap=bootstrap,
        simultaneous_bonferroni=True,
    )
    hypothesis_rows.extend(p5_rows)

    n_stars, n_star_method = bootstrap_n_star_distribution(
        dict(zip(POSITIVE_N_GRID, p2_diffs)), bootstrap
    )
    counts = Counter("none" if value is None else str(value) for value in n_stars)
    n_star_rows = [
        {
            "n_star": label,
            "count": counts.get(label, 0),
            "proportion": counts.get(label, 0) / bootstrap_replicates,
            "observed": int(label == ("none" if observed_n_star is None else str(observed_n_star))),
        }
        for label in [*(str(n) for n in POSITIVE_N_GRID), "none"]
    ]

    summary = {
        "metric": "gold-paragraph recall; not task accuracy",
        "P1": {"verdict": "confirmed" if p1_confirmed else "refuted", "details": p1_details},
        "P2": {
            "verdict": "confirmed" if observed_n_star is not None else "refuted",
            "n_star": observed_n_star,
            "bootstrap_distribution_method": n_star_method,
            "bootstrap_distribution_source": "n_star_distribution.csv",
        },
        "P3": {
            "verdict": "confirmed" if any(value <= ALPHA for value in p3_adjusted) else "refuted",
            "holm_m": 6,
            "margin": P3_MARGIN,
            "bounds": "simultaneous Bonferroni lower bounds",
        },
        "P4": {"verdict": p4_verdict, "margin": P4_MARGIN},
        "P5": {
            "verdict": "confirmed" if any(value <= ALPHA for value in p5_adjusted) else "refuted",
            "holm_m": 3,
        },
    }
    for prediction in ("P2", "P3", "P4", "P5"):
        summary[prediction]["evidence"] = [
            {**row, "source_artifact": "hypothesis_tests.csv",
             "p_value_method": "question-cluster centered bootstrap; Holm" if prediction != "P4"
             else "question-cluster centered bootstrap; IUT confirmation / Holm refutation"}
            for row in hypothesis_rows if row["prediction"] == prediction
        ]
    return hypothesis_rows, _table_rows(curve, aggregate, bootstrap, hypothesis_rows), summary, n_star_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curve", default=str(DEFAULT_RAW / "curve.csv"))
    parser.add_argument("--manifest", default=str(DEFAULT_RAW / "manifest.json"))
    parser.add_argument("--oracle", default=str(DEFAULT_RAW / "oracle_ceiling.json"))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument(
        "--allow-nonstandard", action="store_true",
        help="label execution nonstandard; permit synthetic counts, reduced B and uncommitted analysis",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.bootstrap_replicates <= 0:
        raise SystemExit("--bootstrap-replicates must be positive")
    if not args.allow_nonstandard and args.bootstrap_replicates != DEFAULT_BOOTSTRAP_REPLICATES:
        raise SystemExit("standard analysis requires B=10000; reduced B requires --allow-nonstandard")
    curve_path, manifest_path, oracle_path = (Path(value).resolve() for value in (args.curve, args.manifest, args.oracle))
    target = Path(args.out).resolve()
    inputs = (curve_path, manifest_path, oracle_path)
    for index, path in enumerate(inputs):
        if path == target or target in path.parents:
            raise SystemExit("input/output path alias is forbidden")
        for other in inputs[:index]:
            if path == other or (path.exists() and other.exists() and path.samefile(other)):
                raise SystemExit("input path aliases are forbidden")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise SystemExit("refusing existing nonempty output target; choose a new generation")
    repository = Path(__file__).resolve().parents[1]
    environment = {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__}
    started = time.time()
    analysis_manifest: dict[str, object] = {
        "schema_version": 2,
        "execution_mode": "nonstandard" if args.allow_nonstandard else "standard",
        "state": "running",
        "started_at_utc": _utc_now(),
        "ended_at_utc": None,
        "exit_code": None,
        "environment_at_start": environment,
        "command": {
            "argv": [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
            "args": vars(args),
        },
        "inputs": {
            "curve": str(curve_path.resolve()),
            "manifest": str(manifest_path.resolve()),
            "oracle": str(oracle_path),
        },
        "bootstrap": {"replicates": args.bootstrap_replicates, "seed": BOOTSTRAP_SEED},
        "normative_precedence": [
            ANALYSIS_NORMATIVE_DOCUMENTS[2],
            ANALYSIS_NORMATIVE_DOCUMENTS[1],
            ANALYSIS_NORMATIVE_DOCUMENTS[0],
        ],
        "statistical_document_sha256": {
            relative: sha256_file(Path(__file__).resolve().parents[1] / relative)
            for relative in ANALYSIS_NORMATIVE_DOCUMENTS
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=target.parent))

    def publish() -> None:
        # Never merge generations. Only an empty requested directory may go.
        if target.exists():
            if not target.is_dir() or any(target.iterdir()):
                raise ValidationError("output target became nonempty before publication")
            target.rmdir()
        out.rename(target)

    try:
        _atomic_json(analysis_manifest, out / "analysis_manifest.json")
        analysis_manifest["postprocessor"] = _analysis_provenance(repository, allow_nonstandard=args.allow_nonstandard)
        curve, validation_report = validate_curve(
            curve_path, manifest_path, oracle_path=oracle_path, allow_nonstandard=args.allow_nonstandard
        )
        analysis_manifest["runner_provenance"] = curve.manifest["environment_at_start"]
        analysis_manifest["input_sha256"] = {
            "curve.csv": sha256_file(curve_path), "manifest.json": sha256_file(manifest_path),
            "oracle_ceiling.json": sha256_file(oracle_path),
        }
        _atomic_json(validation_report, out / "validation_report.json")
        hypothesis, table, summary, n_star = analyze(
            curve, bootstrap_replicates=args.bootstrap_replicates
        )
        _atomic_csv(hypothesis, HYPOTHESIS_FIELDS, out / "hypothesis_tests.csv")
        _atomic_csv(table, TABLE_FIELDS, out / "table_resultado_completo.csv")
        _atomic_json(summary, out / "summary.json")
        _atomic_csv(
            n_star, ("n_star", "count", "proportion", "observed"),
            out / "n_star_distribution.csv",
        )
        analysis_manifest.update(
            {
                "state": "completed",
                "ended_at_utc": _utc_now(),
                "exit_code": 0,
                "elapsed_seconds": round(time.time() - started, 3),
                "output_sha256": {
                    name: sha256_file(out / name) for name in OUTPUT_NAMES
                },
            }
        )
        if analysis_manifest["input_sha256"] != {
            "curve.csv": sha256_file(curve_path), "manifest.json": sha256_file(manifest_path),
            "oracle_ceiling.json": sha256_file(oracle_path),
        }:
            raise ValidationError("input bytes changed during analysis")
        _atomic_json(analysis_manifest, out / "analysis_manifest.json")
        publish()
        return 0
    except BaseException as error:
        # Remove only this invocation's known generated scientific outputs.
        # The staging directory is private; existing generations are untouched.
        for name in OUTPUT_NAMES:
            (out / name).unlink(missing_ok=True)
        _atomic_json(
            {"valid": False, "error": str(error), "checks": []},
            out / "validation_report.json",
        )
        analysis_manifest.update(
            {
                "state": "invalid" if isinstance(error, ValidationError) else
                         "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "ended_at_utc": _utc_now(),
                "exit_code": 2 if isinstance(error, ValidationError) else
                             130 if isinstance(error, KeyboardInterrupt) else 1,
                "failure": {"type": type(error).__name__, "message": str(error)},
            }
        )
        analysis_manifest.pop("output_sha256", None)
        _atomic_json(analysis_manifest, out / "analysis_manifest.json")
        try:
            publish()
        except (OSError, ValidationError):
            # Retain this unique failed staging directory for diagnosis.
            print(f"failure evidence retained at {out}", file=sys.stderr)
        if isinstance(error, ValidationError):
            raise SystemExit(str(error)) from error
        raise


if __name__ == "__main__":
    raise SystemExit(main())
