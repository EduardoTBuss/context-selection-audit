"""Run Item 12: the frozen cross-encoder reranker experiment.

This runner only produces raw score and selection artefacts.  It performs no
statistical analysis and calls no generative LLM.  The cross-encoder is pinned,
offline, and used exactly once per (question, paragraph) pair in train+test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from fuzzy_context.data.cross_encoder_provider import (
    CROSS_ENCODER_BATCH_SIZE,
    CROSS_ENCODER_CONFIG_SHA256,
    CROSS_ENCODER_MAX_LENGTH,
    CROSS_ENCODER_WEIGHTS_SHA256,
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_CROSS_ENCODER_REVISION,
    TransformerCrossEncoderScorer,
)
from fuzzy_context.evaluation.splits import load_manifest
from fuzzy_context.experiments.feature_cache import CachedPool, load_pools
from fuzzy_context.experiments.reranker import (
    ALL_BUDGETS,
    ARMS,
    CURVE_COLUMNS,
    EVALUATION_SPLIT,
    EXPECTED_CURVE_ROWS,
    EXPECTED_SCORE_QUESTIONS,
    EXPECTED_SCORE_ROWS,
    EXPECTED_TEST_PAIRS,
    EXPECTED_TEST_QUESTIONS,
    EXPECTED_TRAIN_PAIRS,
    EXPECTED_TRAIN_QUESTIONS,
    FORBIDDEN_SPLIT,
    GBM_SEED,
    NORMATIVE_DOCUMENTS,
    ORACLE_ARM,
    RERANKER_ARM,
    SCORE_COLUMNS,
    SUPERVISED_ARM,
    TOPK_ARM,
    TRAINING_SPLIT,
    RerankerGroup,
    groups,
)
from fuzzy_context.experiments.reranker_cache import CurveCheckpoint, ScoreCheckpoint
from fuzzy_context.experiments.provenance import (
    code_hashes, code_paths, git_head, normative_hashes,
    tracked_dirty, untracked_pipeline_files, verify_commit,
)
from fuzzy_context.experiments.runtime import (
    sha256_file,
    sha256_file_eol_normalized,
    snapshot_environment_at_start,
)
from fuzzy_context.experiments.scoring import (
    lookup_score_fn,
    oracle_scores_for_pool,
    relevance_scores,
)
from fuzzy_context.experiments.transfer_models import (
    attach_cross_encoder_scores,
    fit_item12_gbm,
)
from fuzzy_context.models.reranker import Item12GbmChunkScorer
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors._common import greedy_admit

try:  # Importable both as ``scripts.run_item12_reranker`` and as a script file.
    from scripts.run_data_efficiency import gold_recall
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use
    from run_data_efficiency import gold_recall


DEFAULT_CACHE = "artifacts/cache/hotpotqa_feature_cache.csv"
DEFAULT_CACHE_MANIFEST = "artifacts/cache/manifest.json"
DEFAULT_SPLITS = "artifacts/splits/hotpotqa_splits.json"
DEFAULT_OUT = "artifacts/reranker"
MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class RunCensus:
    """Expected frozen dataset census; injectable only for synthetic tests."""

    train_questions: int
    test_questions: int
    train_pairs: int
    test_pairs: int

    @property
    def score_questions(self) -> int:
        return self.train_questions + self.test_questions

    @property
    def score_rows(self) -> int:
        return self.train_pairs + self.test_pairs

    @property
    def curve_rows(self) -> int:
        return len(ARMS) * len(ALL_BUDGETS) * self.test_questions


STANDARD_CENSUS = RunCensus(
    train_questions=EXPECTED_TRAIN_QUESTIONS,
    test_questions=EXPECTED_TEST_QUESTIONS,
    train_pairs=EXPECTED_TRAIN_PAIRS,
    test_pairs=EXPECTED_TEST_PAIRS,
)

DEFAULT_MODEL_HASHES = {
    "config.json": CROSS_ENCODER_CONFIG_SHA256,
    "model.safetensors": CROSS_ENCODER_WEIGHTS_SHA256,
}

# Tracked text files (code, normative documents, the frozen split JSON) are
# hashed with CRLF folded to LF: with core.autocrlf=true and no .gitattributes
# their working-tree bytes depend on how they were checked out, so only the
# normalised digest reproduces from the commit. Untracked artefacts (cache,
# model files, outputs) keep the raw-byte sha256_file.
TEXT_HASH_METHOD = "sha256_crlf_to_lf"

# Like Item 11 (scripts/run_data_efficiency.py), the fingerprint covers the
# WHOLE source tree: a partial list silently missed modules that move results
# (features/primitives.py -> token_cost in the GBM, confound_grid.py -> budgets,
# registry.py, evaluation/splits.py, data/hotpotqa.py). The analysis script is
# deliberately excluded; its hash belongs to the analysis manifest.
SCRIPT_CODE_PATHS = (
    "scripts/run_item12_reranker.py",
    # gold_recall is imported from the Item-11 runner (single source); a change
    # there moves every recall in curve.csv, so it is part of the fingerprint.
    "scripts/run_data_efficiency.py",
)
SOURCE_ROOT = "src/fuzzy_context"

# Snapshot files hashed for the record only (I1 freezes config + weights).
TOKENIZER_FILES = ("tokenizer.json", "vocab.txt", "special_tokens_map.json")

# Every pool is scored by one score_with_logits call, so batches never mix
# questions (largest pool: 10 paragraphs < CROSS_ENCODER_BATCH_SIZE = 32).
CROSS_ENCODER_BATCHING = "per_question_pool"

FaultHook = Callable[[str, str | None], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(payload: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _question_set_sha256(question_ids: Sequence[str]) -> str:
    payload = json.dumps(sorted(question_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_normative_hashes = partial(normative_hashes, normative_documents=NORMATIVE_DOCUMENTS)
_code_paths = partial(code_paths, script_paths=SCRIPT_CODE_PATHS, source_root=SOURCE_ROOT)
_code_hashes = partial(
    code_hashes, script_paths=SCRIPT_CODE_PATHS, source_root=SOURCE_ROOT, run_label="Item-12"
)
_untracked_pipeline_files = partial(
    untracked_pipeline_files, script_paths=SCRIPT_CODE_PATHS,
    normative_documents=NORMATIVE_DOCUMENTS, source_root=SOURCE_ROOT,
)
_tracked_dirty = partial(
    tracked_dirty, script_paths=SCRIPT_CODE_PATHS, normative_documents=NORMATIVE_DOCUMENTS,
    source_root=SOURCE_ROOT, run_label="Item-12",
)
_git_head = git_head
_verify_commit = partial(verify_commit, run_label="Item-12")


def _library_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    result: dict[str, str | None] = {}
    for key, distribution in (
        ("tokenizers_version", "tokenizers"),
        ("huggingface_hub_version", "huggingface_hub"),
        ("scikit_learn_version", "scikit-learn"),
    ):
        try:
            result[key] = version(distribution)
        except PackageNotFoundError:
            result[key] = None
    return result


def _runtime_versions() -> dict[str, object]:
    import torch
    import transformers

    return {
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "torch_num_threads": torch.get_num_threads(),
        **_library_versions(),
    }


def _loaded_tokenizer_class(scorer: object) -> str | None:
    """Tokenizer class only if the scorer already holds one; never loads it."""
    tokenizer = getattr(scorer, "_tokenizer", None)
    if tokenizer is None:
        return None
    kind = type(tokenizer)
    return f"{kind.__module__}.{kind.__qualname__}"


def _resolve_snapshot(model_id: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_files_only=True,
        )
    )


def _model_identity(
    scorer,
    *,
    snapshot_resolver: Callable[[str, str], Path],
    expected_hashes: Mapping[str, str],
    runtime_versions_factory: Callable[[], Mapping[str, object]],
) -> dict[str, object]:
    identity = dict(scorer.identity)
    required = {
        "cross_encoder_model_id": DEFAULT_CROSS_ENCODER_MODEL,
        "cross_encoder_model_revision": DEFAULT_CROSS_ENCODER_REVISION,
        "cross_encoder_config_sha256": expected_hashes["config.json"],
        "cross_encoder_weights_sha256": expected_hashes["model.safetensors"],
        "cross_encoder_batch_size": CROSS_ENCODER_BATCH_SIZE,
        "cross_encoder_max_length": CROSS_ENCODER_MAX_LENGTH,
    }
    for key, expected in required.items():
        if identity.get(key) != expected:
            raise ValueError(
                f"cross-encoder identity mismatch for {key}: "
                f"{identity.get(key)!r} != {expected!r}"
            )

    snapshot = Path(snapshot_resolver(DEFAULT_CROSS_ENCODER_MODEL, DEFAULT_CROSS_ENCODER_REVISION))
    actual: dict[str, str] = {}
    for filename, expected in expected_hashes.items():
        path = snapshot / filename
        if not path.is_file():
            raise FileNotFoundError(f"pinned cross-encoder snapshot lacks {filename}: {path}")
        actual[filename] = sha256_file(path)
        if actual[filename] != expected:
            raise ValueError(
                f"pinned cross-encoder {filename} hash mismatch: "
                f"{actual[filename]} != {expected}"
            )
    # Recorded, not compared: I1 freezes only config and weights.
    tokenizer_files = {
        filename: (
            sha256_file(snapshot / filename) if (snapshot / filename).is_file() else None
        )
        for filename in TOKENIZER_FILES
    }
    return {
        **identity,
        "snapshot_path": str(snapshot.resolve()),
        "actual_file_sha256": actual,
        "tokenizer_file_sha256": tokenizer_files,
        **dict(runtime_versions_factory()),
    }


def _read_cache_manifest(path: Path, cache_path: Path, cache_sha256: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        recorded = payload["sha256"][cache_path.name]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"unreadable cache manifest {path}: {error}") from error
    if recorded != cache_sha256:
        raise ValueError("base cache hash differs from its cache manifest")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "recorded_cache_sha256": recorded,
    }


def _load_and_validate_pools(
    cache_path: Path,
    splits_path: Path,
    census: RunCensus,
) -> tuple[tuple[CachedPool, ...], tuple[CachedPool, ...], dict[str, object]]:
    split_manifest = load_manifest(splits_path)
    # The filter is at the only cache reader. Dev rows are skipped before a
    # CachedPool exists and therefore cannot reach the scorer or evaluator.
    pools = load_pools(cache_path, splits=[TRAINING_SPLIT, EVALUATION_SPLIT])
    train = tuple(pool for pool in pools if pool.split == TRAINING_SPLIT)
    test = tuple(pool for pool in pools if pool.split == EVALUATION_SPLIT)
    if any(pool.split == FORBIDDEN_SPLIT for pool in pools):
        raise ValueError("dev entered the Item-12 pool loader")
    if len({pool.question_id for pool in pools}) != len(pools):
        raise ValueError("base cache contains duplicate train/test question IDs")
    for pool in pools:
        if split_manifest.split_of(pool.question_id) != pool.split:
            raise ValueError(
                f"cache split disagrees with frozen assignment for {pool.question_id!r}"
            )
    observed = RunCensus(
        train_questions=len(train),
        test_questions=len(test),
        train_pairs=sum(len(pool.chunk_ids) for pool in train),
        test_pairs=sum(len(pool.chunk_ids) for pool in test),
    )
    if observed != census:
        raise ValueError(f"Item-12 cache census mismatch: {observed!r} != {census!r}")
    split_info = {
        "path": str(splits_path.resolve()),
        "sha256": sha256_file_eol_normalized(splits_path),
        "digest_sha256": split_manifest.digest,
        "counts": split_manifest.counts,
    }
    return train, test, split_info


def _matrix(census: RunCensus) -> dict[str, object]:
    plan = groups()
    return {
        "arms": list(ARMS),
        "budgets": list(ALL_BUDGETS),
        "groups": [
            {
                "key": group.key,
                "arm": group.arm,
                "budget_tokens": group.budget_tokens,
                "in_family": group.in_family,
            }
            for group in plan
        ],
        "expected_groups": len(plan),
        "expected_questions_per_group": census.test_questions,
        "expected_curve_rows": census.curve_rows,
        "gbm_seed": GBM_SEED,
        "cross_encoder_batch_size": CROSS_ENCODER_BATCH_SIZE,
        "cross_encoder_max_length": CROSS_ENCODER_MAX_LENGTH,
        "cross_encoder_batching": CROSS_ENCODER_BATCHING,
    }


def _schemas() -> dict[str, list[str]]:
    return {
        "reranker_scores.csv": list(SCORE_COLUMNS),
        "curve.csv": list(CURVE_COLUMNS),
    }


def _environment_signature(environment: Mapping[str, object]) -> dict[str, object]:
    return {
        key: environment.get(key)
        for key in ("python", "platform", "packages", "git_commit", "git_tracked_dirty")
    }


def _validate_resume(previous: Mapping[str, object], current: Mapping[str, object]) -> None:
    if previous.get("status") == "completed":
        raise SystemExit("refusing to overwrite a completed Item-12 run")
    if previous.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise SystemExit("refusing resume: manifest schema is incompatible")
    fields = (
        "text_hash_method",
        "code",
        "normative_documents",
        "cache",
        "splits",
        "model",
        "matrix",
        "schemas",
        "question_sets",
        "arm_identities",
    )
    for field in fields:
        if previous.get(field) != current.get(field):
            raise SystemExit(f"refusing resume: {field} is incompatible")
    previous_environment = previous.get("environment_at_start")
    if not isinstance(previous_environment, Mapping) or (
        _environment_signature(previous_environment)
        != _environment_signature(current["environment_at_start"])
    ):
        raise SystemExit("refusing resume: commit or runtime environment is incompatible")


def _arm_identities(
    model: Mapping[str, object], census: RunCensus
) -> dict[str, object]:
    supervised_identity = Item12GbmChunkScorer(seed=GBM_SEED).identity()
    supervised_identity.update(
        {
            "training_questions": census.train_questions,
            "dev_questions_consumed": 0,
        }
    )
    return {
        TOPK_ARM: {
            "name": TOPK_ARM,
            "score_source": "fuzzy_context.experiments.scoring.relevance_scores",
            "labels_consumed_hotpotqa": 0,
        },
        RERANKER_ARM: {
            "name": RERANKER_ARM,
            "score_source": "cross_encoder_score",
            "cross_encoder_model_id": model["cross_encoder_model_id"],
            "cross_encoder_model_revision": model["cross_encoder_model_revision"],
            "labels_consumed_hotpotqa": 0,
            "external_supervision": "MS MARCO",
        },
        ORACLE_ARM: {
            "name": ORACLE_ARM,
            "score_source": "fuzzy_context.experiments.scoring.oracle_scores_for_pool",
            "is_ceiling_not_method": True,
        },
        SUPERVISED_ARM: supervised_identity,
    }


def _score_counts(checkpoint: ScoreCheckpoint) -> dict[str, int]:
    questions = len(checkpoint.done)
    rows = sum(len(checkpoint.pools[qid].chunk_ids) for qid in checkpoint.done)
    return {"score_questions_actual": questions, "score_rows_actual": rows}


# ``attach_cross_encoder_scores`` and ``fit_item12_gbm`` (formerly
# ``_attach_scores`` / ``_fit_supervised`` here) live in
# ``fuzzy_context.experiments.transfer_models``: one place fits the GBM, and
# Item 13 re-fits through that same place.


def _evaluate_group(
    group: RerankerGroup,
    test_pools: Sequence[CachedPool],
    score_values: Mapping[str, Mapping[str, float]],
    *,
    supervised: Item12GbmChunkScorer | None = None,
) -> list[dict[str, object]]:
    budget = ContextBudget(max_tokens=group.budget_tokens)
    rows: list[dict[str, object]] = []
    for cached in test_pools:
        # Attaching the score to every arm makes missing pairs fail identically,
        # before any selector has a chance to invent a fallback.
        pool = attach_cross_encoder_scores(cached, budget, score_values[cached.question_id])
        if group.arm == TOPK_ARM:
            score_map = relevance_scores(pool)
        elif group.arm == RERANKER_ARM:
            score_map = dict(score_values[cached.question_id])
        elif group.arm == ORACLE_ARM:
            score_map = oracle_scores_for_pool(pool, cached.gold_chunk_ids, budget)
        elif group.arm == SUPERVISED_ARM:
            if supervised is None:
                raise ValueError("supervised Item-12 group requires its fitted GBM")
            score_map = supervised.score_chunks(pool, budget, question=cached.question)
        else:  # pragma: no cover - RerankerGroup already enforces this
            raise ValueError(f"unknown Item-12 arm {group.arm!r}")
        trace = greedy_admit(
            selector=group.arm,
            candidates=pool,
            budget=budget,
            score_fn=lookup_score_fn(score_map, budget),
        )
        if trace.total_tokens > budget.max_tokens:
            raise ValueError("selector exceeded the hard token budget")
        rows.append(
            {
                "arm": group.arm,
                "budget_tokens": group.budget_tokens,
                "in_family": int(group.in_family),
                "question_id": cached.question_id,
                "gold_recall": gold_recall(
                    cached.gold_chunk_ids, trace.selected_chunk_ids
                ),
                "selected_tokens": trace.total_tokens,
                "n_selected": len(trace.selected_chunk_ids),
            }
        )
    return rows


def _validate_oracle_dominance(curve_path: Path) -> None:
    values: dict[tuple[int, str], dict[str, float]] = {}
    with curve_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["budget_tokens"]), row["question_id"])
            values.setdefault(key, {})[row["arm"]] = float(row["gold_recall"])
    for key, by_arm in values.items():
        if set(by_arm) != set(ARMS):
            raise ValueError(f"curve lacks an arm for budget/question {key!r}")
        ceiling = by_arm[ORACLE_ARM]
        for arm, value in by_arm.items():
            if value > ceiling + 1e-12:
                raise ValueError(
                    f"oracle ceiling violated for {key!r}: {arm}={value} > {ceiling}"
                )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--cache-manifest", default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--splits", default=DEFAULT_SPLITS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    scorer_factory: Callable[[], object] | None = None,
    repository: Path | None = None,
    environment_factory: Callable[[], dict[str, object]] = snapshot_environment_at_start,
    snapshot_resolver: Callable[[str, str], Path] = _resolve_snapshot,
    runtime_versions_factory: Callable[[], Mapping[str, object]] = _runtime_versions,
    tracked_dirty_checker: Callable[[Path], bool] = _tracked_dirty,
    expected_census: RunCensus = STANDARD_CENSUS,
    expected_model_hashes: Mapping[str, str] = DEFAULT_MODEL_HASHES,
    fault_hook: FaultHook | None = None,
    head_commit_resolver: Callable[[Path], str] | None = None,
) -> int:
    """Execute or resume Item 12; injections exist only for offline tests.

    ``head_commit_resolver=None`` checks the recorded commit against
    ``git rev-parse HEAD`` run inside ``repository`` whenever the real
    environment snapshot is used (the CLI path). A test that injects a
    synthetic environment opts in by injecting a resolver as well.
    """

    args = _parse_args(argv)
    repository = repository or Path(__file__).resolve().parents[1]
    repository = repository.resolve()
    out_dir = Path(args.out)
    cache_path = Path(args.cache)
    cache_manifest_path = Path(args.cache_manifest)
    splits_path = Path(args.splits)
    manifest_path = out_dir / "manifest.json"
    scores_path = out_dir / "reranker_scores.csv"
    curve_path = out_dir / "curve.csv"
    hook = fault_hook or (lambda _event, _key: None)

    environment = environment_factory()
    tracked_dirty = bool(tracked_dirty_checker(repository))
    environment["git_tracked_dirty"] = tracked_dirty
    if tracked_dirty:
        raise SystemExit("refusing Item-12 real run: tracked working tree is dirty")
    if head_commit_resolver is None and environment_factory is snapshot_environment_at_start:
        head_commit_resolver = _git_head
    if head_commit_resolver is not None:
        _verify_commit(environment, repository, head_commit_resolver)
    environment["git_commit_verified_against_head"] = head_commit_resolver is not None

    previous: dict[str, object] | None = None
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"refusing resume: unreadable manifest: {error}") from error
        if previous.get("status") == "completed":
            raise SystemExit("refusing to overwrite a completed Item-12 run")
    elif scores_path.exists() or curve_path.exists():
        raise SystemExit("refusing resume: output CSV exists without manifest.json")

    for path, label in (
        (cache_path, "base feature cache"),
        (cache_manifest_path, "base cache manifest"),
        (splits_path, "frozen split manifest"),
    ):
        if not path.is_file():
            raise SystemExit(f"missing {label}: {path}")

    cache_sha256 = sha256_file(cache_path)
    cache_manifest = _read_cache_manifest(cache_manifest_path, cache_path, cache_sha256)
    train_pools, test_pools, split_info = _load_and_validate_pools(
        cache_path, splits_path, expected_census
    )
    scorer = (scorer_factory or TransformerCrossEncoderScorer)()
    model = _model_identity(
        scorer,
        snapshot_resolver=snapshot_resolver,
        expected_hashes=expected_model_hashes,
        runtime_versions_factory=runtime_versions_factory,
    )
    normative_documents = _normative_hashes(repository)
    code = _code_hashes(repository)
    matrix = _matrix(expected_census)
    schemas = _schemas()
    arm_identities = _arm_identities(model, expected_census)
    question_sets = {
        TRAINING_SPLIT: {
            "count": len(train_pools),
            "sha256": _question_set_sha256([pool.question_id for pool in train_pools]),
        },
        EVALUATION_SPLIT: {
            "count": len(test_pools),
            "sha256": _question_set_sha256([pool.question_id for pool in test_pools]),
        },
    }
    immutable: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "environment_at_start": environment,
        "text_hash_method": TEXT_HASH_METHOD,
        "code": code,
        "normative_documents": normative_documents,
        "cache": {
            "path": str(cache_path.resolve()),
            "sha256": cache_sha256,
            "manifest": cache_manifest,
        },
        "splits": split_info,
        "model": model,
        "matrix": matrix,
        "schemas": schemas,
        "question_sets": question_sets,
        "arm_identities": arm_identities,
    }
    if previous is not None:
        _validate_resume(previous, immutable)

    started_clock = time.time()
    started_at = (
        str(previous.get("started_at"))
        if previous is not None and previous.get("started_at")
        else _utc_now()
    )
    gbm_fits = (
        dict(previous.get("gbm_fits", {}))
        if previous is not None and isinstance(previous.get("gbm_fits"), Mapping)
        else {}
    )
    manifest: dict[str, object] = {
        **immutable,
        "experiment": "item 12 - pinned cross-encoder reranker",
        "metric": "gold-paragraph recall. NOT task accuracy. No generative LLM was called.",
        "status": "running",
        "started_at": started_at,
        "finished_at": None,
        "resumed_at": _utc_now() if previous is not None else None,
        "gbm_fits": gbm_fits,
        "counts": {
            "score_questions_expected": expected_census.score_questions,
            "score_questions_actual": 0,
            "score_rows_expected": expected_census.score_rows,
            "score_rows_actual": 0,
            "curve_groups_expected": len(groups()),
            "curve_groups_actual": 0,
            "curve_rows_expected": expected_census.curve_rows,
            "curve_rows_actual": 0,
        },
        "dev_rows_read": 0,
        "outputs": {},
    }
    _write_json_atomic(manifest, manifest_path)

    score_checkpoint: ScoreCheckpoint | None = None
    curve_checkpoint: CurveCheckpoint | None = None
    try:
        hook("after_manifest", None)
        all_pools = (*train_pools, *test_pools)
        score_checkpoint = ScoreCheckpoint(scores_path, all_pools)
        manifest["checkpoint_repairs"] = {
            "scores": sorted(score_checkpoint.repaired),
            "curve": [],
        }
        manifest["counts"] = {**manifest["counts"], **_score_counts(score_checkpoint)}
        _write_json_atomic(manifest, manifest_path)

        for index, pool in enumerate(all_pools, start=1):
            if pool.question_id in score_checkpoint.done:
                continue
            logits, scores = scorer.score_with_logits(pool.question, pool.texts)
            if len(logits) != len(pool.chunk_ids) or len(scores) != len(pool.chunk_ids):
                raise ValueError(
                    f"cross-encoder returned wrong pool length for {pool.question_id!r}"
                )
            rows = []
            for pool_index, (chunk_id, logit, score) in enumerate(
                zip(pool.chunk_ids, logits, scores, strict=True)
            ):
                if not math.isfinite(float(logit)) or not math.isfinite(float(score)):
                    raise ValueError("cross-encoder returned a non-finite value")
                rows.append(
                    {
                        "question_id": pool.question_id,
                        "split": pool.split,
                        "chunk_id": chunk_id,
                        "pool_index": pool_index,
                        "logit": float(logit),
                        "cross_encoder_score": float(score),
                    }
                )
            score_checkpoint.append_question(pool.question_id, rows)
            hook("after_score_question", pool.question_id)
            if index % 25 == 0 or index == len(all_pools):
                manifest["counts"] = {
                    **manifest["counts"],
                    **_score_counts(score_checkpoint),
                }
                _write_json_atomic(manifest, manifest_path)

        tokenizer_class = _loaded_tokenizer_class(scorer)
        if tokenizer_class is not None:
            manifest["cross_encoder_tokenizer_class"] = tokenizer_class
        score_values = score_checkpoint.values(require_complete=True)
        score_counts = _score_counts(score_checkpoint)
        if score_counts != {
            "score_questions_actual": expected_census.score_questions,
            "score_rows_actual": expected_census.score_rows,
        }:
            raise ValueError(f"reranker score census mismatch: {score_counts}")
        if set(score_values) != {pool.question_id for pool in all_pools}:
            raise ValueError("reranker score cache is not bijective by question")

        plan = groups()
        test_question_ids = [pool.question_id for pool in test_pools]
        curve_checkpoint = CurveCheckpoint(curve_path, plan, test_question_ids)
        repairs = manifest.get("checkpoint_repairs", {})
        if isinstance(repairs, dict):
            repairs["curve"] = sorted(curve_checkpoint.repaired)
        # A completed supervised group without its fit identity is not a valid
        # checkpoint. Recompute it instead of publishing a provenance hole.
        for group in plan:
            fit_key = str(group.budget_tokens)
            if (
                group.arm == SUPERVISED_ARM
                and group.key in curve_checkpoint.done
                and fit_key not in gbm_fits
            ):
                curve_checkpoint.invalidate(group.key)

        manifest["counts"] = {
            **manifest["counts"],
            **score_counts,
            "curve_groups_actual": len(curve_checkpoint.done),
            "curve_rows_actual": len(curve_checkpoint.done) * len(test_pools),
        }
        _write_json_atomic(manifest, manifest_path)

        for budget_tokens in ALL_BUDGETS:
            budget = ContextBudget(max_tokens=budget_tokens)
            fitted: Item12GbmChunkScorer | None = None
            for group in (item for item in plan if item.budget_tokens == budget_tokens):
                if group.key in curve_checkpoint.done:
                    continue
                if group.arm == SUPERVISED_ARM:
                    fitted, fit_identity = fit_item12_gbm(train_pools, score_values, budget)
                    gbm_fits[str(budget_tokens)] = fit_identity
                    manifest["gbm_fits"] = gbm_fits
                    _write_json_atomic(manifest, manifest_path)
                rows = _evaluate_group(
                    group,
                    test_pools,
                    score_values,
                    supervised=fitted,
                )
                curve_checkpoint.append_group(group, rows)
                hook("after_curve_group", group.key)
                manifest["counts"] = {
                    **manifest["counts"],
                    "curve_groups_actual": len(curve_checkpoint.done),
                    "curve_rows_actual": len(curve_checkpoint.done) * len(test_pools),
                }
                _write_json_atomic(manifest, manifest_path)

        curve_counts = curve_checkpoint.validate_complete()
        if curve_counts["actual_rows"] != expected_census.curve_rows:
            raise ValueError(f"curve row census mismatch: {curve_counts}")
        _validate_oracle_dominance(curve_path)
        if set(gbm_fits) != {str(value) for value in ALL_BUDGETS}:
            raise ValueError("GBM fit identities do not cover all four budgets")

        manifest.update(
            {
                "status": "completed",
                "finished_at": _utc_now(),
                "elapsed_seconds_this_attempt": round(time.time() - started_clock, 3),
                "gbm_fits": gbm_fits,
                "counts": {
                    **manifest["counts"],
                    **score_counts,
                    "curve_groups_actual": curve_counts["actual_groups"],
                    "curve_rows_actual": curve_counts["actual_rows"],
                },
                "outputs": {
                    "reranker_scores.csv": {
                        "path": str(scores_path.resolve()),
                        "sha256": sha256_file(scores_path),
                    },
                    "curve.csv": {
                        "path": str(curve_path.resolve()),
                        "sha256": sha256_file(curve_path),
                    },
                },
            }
        )
        manifest.pop("failure", None)
        _write_json_atomic(manifest, manifest_path)
        print(
            json.dumps(
                {
                    "scores": expected_census.score_rows,
                    "curve_rows": expected_census.curve_rows,
                    "status": "completed",
                },
                indent=2,
            )
        )
        return 0
    except BaseException as error:
        if score_checkpoint is not None:
            manifest["counts"] = {
                **manifest["counts"],
                **_score_counts(score_checkpoint),
            }
        if curve_checkpoint is not None:
            manifest["counts"] = {
                **manifest["counts"],
                "curve_groups_actual": len(curve_checkpoint.done),
                "curve_rows_actual": len(curve_checkpoint.done) * len(test_pools),
            }
        manifest.update(
            {
                "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "finished_at": _utc_now(),
                "elapsed_seconds_this_attempt": round(time.time() - started_clock, 3),
                "gbm_fits": gbm_fits,
                "failure": {"type": type(error).__name__, "message": str(error)},
                "outputs": {},
            }
        )
        try:
            _write_json_atomic(manifest, manifest_path)
        except Exception:  # noqa: BLE001 - preserve the original failure
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
