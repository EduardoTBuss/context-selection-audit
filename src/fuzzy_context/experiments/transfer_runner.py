"""Item 13 raw zero-shot transfer run. No MuSiQue model fitting or analysis."""

from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from fuzzy_context.analysis.ablation import CountingEngine
from fuzzy_context.analysis.theorem_dead_rules import theorem_dead_rules
from fuzzy_context.data.cross_encoder_provider import TransformerCrossEncoderScorer, stable_sigmoid
from fuzzy_context.data.musique import question_id as musique_question_id
from fuzzy_context.data.musique_source import MUSIQUE_REVISION, eval_file_sha256, iter_eval_rows
from fuzzy_context.evaluation.musique_eval import load_eval_manifest
from fuzzy_context.experiments.budget_view import BudgetView
from fuzzy_context.experiments.data_efficiency import FULL_TRAIN_N
from fuzzy_context.experiments.feature_cache import CachedPool, load_pools
from fuzzy_context.experiments.provenance import (
    code_hashes, normative_hashes, tracked_dirty, verify_commit,
)
from fuzzy_context.experiments.reranker_cache import (
    CurveCheckpoint, ScoreCheckpoint, _atomic_write_csv,
)
from fuzzy_context.experiments.runtime import (
    sha256_file, snapshot_environment_at_start,
)
from fuzzy_context.experiments.scoring import (
    lookup_score_fn, oracle_scores_for_pool, relevance_scores,
)
from fuzzy_context.experiments.transfer_contract import (
    BUDGETS, CENSUS_FILENAME, CURVE_COLUMNS, CURVE_FILENAME, EVALUATION_SPLIT,
    FUZZY_ARM, GBM_ARM, GBM_FULL_SEED, HOPS_COLUMNS, HOPS_FILENAME,
    IN_FAMILY_BUDGETS, LOGISTIC_ARM, MANIFEST_FILENAME, MIN_EVAL_QUESTIONS,
    NORMATIVE_DOCUMENTS, ORACLE_ARM, RERANKER_ARM, RULE_IDS, SMOKE_SPLIT,
    SUPERVISED_ARM, T_NORMS, TOPK_ARM, curve_cells, expected_curve_rows,
    format_seed, parse_activation_census,
)
from fuzzy_context.experiments.transfer_models import (
    attach_cross_encoder_scores, fit_item11_scorer, fit_item12_gbm,
    predict_score_maps,
)
from fuzzy_context.engine.fuzzy_rules import FuzzyInferenceEngine
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors._common import greedy_admit
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector


DEFAULT_HOTPOTQA_CACHE = "artifacts/cache/hotpotqa_feature_cache.csv"
DEFAULT_HOTPOTQA_MANIFEST = "artifacts/cache/manifest.json"
DEFAULT_HOTPOTQA_SCORES = "artifacts/reranker/reranker_scores.csv"
DEFAULT_HOTPOTQA_RERANKER_MANIFEST = "artifacts/reranker/manifest.json"
DEFAULT_MUSIQUE_CACHE = "artifacts/cache/musique_feature_cache.csv"
DEFAULT_MUSIQUE_MANIFEST = "artifacts/cache/musique_manifest.json"
DEFAULT_EVAL_MANIFEST = "artifacts/musique_eval/manifest.json"
DEFAULT_OUT = "artifacts/musique_transfer"
SCORE_FILENAME = "reranker_scores.csv"
SCRIPT_CODE_PATHS = (
    "scripts/run_item13_transfer.py", "scripts/run_data_efficiency.py",
    "scripts/run_item12_reranker.py", "scripts/verify_transfer_refit.py",
)
_code_hashes = partial(code_hashes, script_paths=SCRIPT_CODE_PATHS, run_label="Item-13")
_normative_hashes = partial(normative_hashes, normative_documents=NORMATIVE_DOCUMENTS)
_tracked_dirty = partial(
    tracked_dirty, script_paths=SCRIPT_CODE_PATHS,
    normative_documents=NORMATIVE_DOCUMENTS, run_label="Item-13",
)
_verify_commit = partial(verify_commit, run_label="Item-13")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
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


def _check_hash_manifest(path: Path, artifact: Path, label: str) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual = sha256_file(artifact)
    if payload["sha256"][artifact.name] != actual:
        raise ValueError(f"{label} SHA-256 differs from {path}")
    return {"path": str(artifact.resolve()), "sha256": actual,
            "manifest_path": str(path.resolve()), "manifest_sha256": sha256_file(path)}


def _hotpotqa_scores(path: Path, manifest_path: Path, train: Sequence[CachedPool]) -> dict[str, dict[str, float]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload["outputs"][path.name]["sha256"] != sha256_file(path):
        raise ValueError("HotpotQA reranker scores hash mismatch")
    wanted = {pool.question_id: pool for pool in train}
    values: dict[str, dict[str, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            qid = row["question_id"]
            if qid in wanted:
                if row["split"] != "train" or row["chunk_id"] in values.get(qid, {}):
                    raise ValueError("HotpotQA training scores have a duplicate or wrong split")
                values.setdefault(qid, {})[row["chunk_id"]] = float(row["cross_encoder_score"])
    for qid, pool in wanted.items():
        if set(values.get(qid, {})) != set(pool.chunk_ids):
            raise ValueError(f"HotpotQA training scores are incomplete for {qid}")
    return values


def _score_rows(pool: CachedPool, provider: object) -> list[dict[str, object]]:
    logits, scores = provider.score_with_logits(pool.question, pool.texts)
    if len(logits) != len(pool.chunk_ids) or len(scores) != len(pool.chunk_ids):
        raise ValueError("cross-encoder returned a wrong number of scores")
    rows = []
    for index, (chunk_id, logit, score) in enumerate(zip(pool.chunk_ids, logits, scores)):
        if score != stable_sigmoid(logit):
            raise ValueError("cross-encoder score does not match its logit")
        rows.append({"question_id": pool.question_id, "split": pool.split,
                     "chunk_id": chunk_id, "pool_index": index,
                     "logit": logit, "cross_encoder_score": score})
    return rows


def _cell_key(cell: tuple[str, int | None, int]) -> str:
    arm, seed, budget = cell
    return f"{arm}:{format_seed(seed)}:{budget}"


def _row_cell(row: Mapping[str, object]) -> tuple[str, int | None, int]:
    seed = str(row["seed"])
    return str(row["arm"]), int(seed) if seed else None, int(row["budget_tokens"])


@dataclass(frozen=True, slots=True)
class TransferGroup:
    cell: tuple[str, int | None, int]

    @property
    def key(self) -> str:
        return _cell_key(self.cell)


def _transfer_row_group_key(row: Mapping[str, object]) -> str:
    try:
        return _cell_key(_row_cell(row))
    except (KeyError, ValueError, TypeError):
        return ""


def _transfer_curve_row_valid(
    row: Mapping[str, object], group: TransferGroup, qid: str
) -> bool:
    arm, seed, budget = group.cell
    try:
        recall = float(row["gold_recall"])
        return (
            str(row["arm"]) == arm and str(row["seed"]) == format_seed(seed)
            and int(row["budget_tokens"]) == budget
            and int(row["in_family"]) == int(budget in IN_FAMILY_BUDGETS)
            and row["question_id"] == qid and 0 <= recall <= 1
            and 0 <= int(row["selected_tokens"]) <= budget
            and int(row["n_selected"]) >= 0
        )
    except (KeyError, ValueError, TypeError):
        return False


def _empty_census() -> dict[str, dict[str, dict[str, object]]]:
    return {norm: {str(b): {"events": 0, "rule_firings": {rule: 0 for rule in RULE_IDS}}
                   for b in BUDGETS} for norm in T_NORMS}


def _counting_cell(counter: CountingEngine) -> dict[str, object]:
    return {"events": counter.events,
            "rule_firings": {rule: counter.rule_firings[rule] for rule in RULE_IDS}}


def _gold_recall(gold: frozenset[str], selected: Sequence[str]) -> float:
    return len(gold.intersection(selected)) / len(gold)


def _evaluate_cell(
    cell: tuple[str, int | None, int], pools: Sequence[CachedPool],
    score_values: Mapping[str, Mapping[str, float]], model: object | None,
    predictions: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]] | None]:
    arm, seed, tokens = cell
    budget = ContextBudget(max_tokens=tokens)
    counts: dict[str, CountingEngine] = {}
    if arm == FUZZY_ARM:
        counts = {norm: CountingEngine(base=FuzzyInferenceEngine(t_norm=norm)) for norm in T_NORMS}
        selectors = {norm: AdaptiveFuzzySelector(engine=counts[norm]) for norm in T_NORMS}
    rows = []
    for cached in pools:
        pool = attach_cross_encoder_scores(cached, budget, score_values[cached.question_id])
        if arm == FUZZY_ARM:
            trace = selectors["product"].select(pool, budget)
            selectors["minimum"].select(pool, budget)  # census only
        else:
            if arm == TOPK_ARM:
                score_map = relevance_scores(pool)
            elif arm == ORACLE_ARM:
                score_map = oracle_scores_for_pool(pool, cached.gold_chunk_ids, budget)
            elif arm == RERANKER_ARM:
                score_map = dict(score_values[cached.question_id])
            elif arm in {LOGISTIC_ARM, GBM_ARM}:
                if predictions is None:
                    raise ValueError(f"{arm} requires predicted scores")
                score_map = dict(predictions[cached.question_id])
            elif arm == SUPERVISED_ARM:
                if model is None:
                    raise ValueError("supervised arm requires a fitted model")
                score_map = model.score_chunks(pool, budget, question=cached.question)
            else:
                raise ValueError(f"unknown arm {arm}")
            trace = greedy_admit(selector=arm, candidates=pool, budget=budget,
                                 score_fn=lookup_score_fn(score_map, budget))
        if trace.total_tokens > tokens:
            raise ValueError("selector exceeded its token budget")
        rows.append({"arm": arm, "seed": format_seed(seed), "budget_tokens": tokens,
                     "in_family": int(tokens in IN_FAMILY_BUDGETS), "question_id": cached.question_id,
                     "gold_recall": _gold_recall(cached.gold_chunk_ids, trace.selected_chunk_ids),
                     "selected_tokens": trace.total_tokens,
                     "n_selected": len(trace.selected_chunk_ids)})
    return rows, ({norm: _counting_cell(counter) for norm, counter in counts.items()} if counts else None)


def _write_hops(
    path: Path, eval_file: Path, source_sha: str,
    pools: Sequence[CachedPool], discarded_ids: Sequence[str],
) -> None:
    """Validate evaluator-side labels and stop before the next split's row.

    The MuSiQue adapter includes every source paragraph in its pool; its
    ``NoSupportingParagraph`` discard therefore means zero supporting source
    paragraphs, rather than a supporting paragraph omitted from the pool.
    """
    wanted = {pool.question_id: pool for pool in pools}
    discarded = set(discarded_ids)
    if not wanted:
        raise ValueError("MuSiQue evaluation has no cached questions")
    hops: dict[str, int] = {}
    seen_discarded: set[str] = set()
    for row in iter_eval_rows(eval_file, expected_sha256=source_sha):
        qid = musique_question_id(row)
        if qid in wanted:
            if qid in hops:
                raise ValueError(f"duplicate MuSiQue source question {qid}")
            paragraphs = row["paragraphs"]
            pool = wanted[qid]
            if len(paragraphs) != len(pool.chunk_ids):
                raise ValueError(f"MuSiQue paragraph count disagrees for {qid}")
            source_gold = frozenset(
                pool.chunk_ids[index] for index, paragraph in enumerate(paragraphs)
                if bool(paragraph["is_supporting"])
            )
            if source_gold != pool.gold_chunk_ids:
                raise ValueError(f"MuSiQue gold paragraphs disagree with cache for {qid}")
            hops[qid] = len(row["question_decomposition"])
        elif qid in discarded:
            if qid in seen_discarded or any(bool(p["is_supporting"]) for p in row["paragraphs"]):
                raise ValueError(f"discarded MuSiQue question {qid} has gold or is duplicated")
            seen_discarded.add(qid)
        if len(hops) == len(wanted) and len(seen_discarded) == len(discarded):
            break
    if set(hops) != set(wanted) or seen_discarded != discarded:
        raise ValueError("MuSiQue source lacks evaluated question IDs")
    _atomic_write_csv(path, HOPS_COLUMNS,
                      ({"question_id": qid, "hops": hops[qid]} for qid in sorted(wanted)))


def run(
    *, repository: Path, out: Path, refit_golden: Path, hotpotqa_cache: Path,
    hotpotqa_cache_manifest: Path, hotpotqa_reranker_scores: Path,
    hotpotqa_reranker_manifest: Path, musique_cache: Path,
    musique_cache_manifest: Path, musique_eval_manifest: Path, musique_file: Path,
    smoke_dev: bool = False, provider_factory: Callable[[], object] = TransformerCrossEncoderScorer,
    min_eval_questions: int = MIN_EVAL_QUESTIONS,
    tracked_dirty_checker: Callable[[Path], bool] = _tracked_dirty,
    environment_factory: Callable[[], dict[str, object]] = snapshot_environment_at_start,
    model_identity_factory: Callable[[object], Mapping[str, object]] | None = None,
    fit_item11: Callable = fit_item11_scorer, fit_item12: Callable = fit_item12_gbm,
    logistic_n: int = 10, gbm_n: int = FULL_TRAIN_N,
    fault_hook: Callable[[str, str | None], None] | None = None,
) -> int:
    """Execute or resume the raw run. Injection points keep tests fully offline."""
    repository, out = repository.resolve(), out.resolve()
    started_clock = time.monotonic()
    environment = environment_factory()  # first measurement, before data or model
    if tracked_dirty_checker(repository):
        raise SystemExit("refusing Item-13: tracked working tree is dirty")
    _verify_commit(environment, repository)
    code = _code_hashes(repository)
    normative = _normative_hashes(repository)
    split = SMOKE_SPLIT if smoke_dev else EVALUATION_SPLIT
    if smoke_dev and (out == repository / "artifacts" or (repository / "artifacts") in out.parents):
        raise SystemExit("--smoke-dev requires --out outside artifacts/")
    if not refit_golden.is_file() or json.loads(refit_golden.read_text(encoding="utf-8")).get("PASS") is not True:
        raise SystemExit("refusing Item-13: --refit-golden must be a PASS JSON")
    golden_sha = sha256_file(refit_golden)
    hotpot_info = _check_hash_manifest(hotpotqa_cache_manifest, hotpotqa_cache, "HotpotQA cache")
    musique_info = _check_hash_manifest(musique_cache_manifest, musique_cache, "MuSiQue cache")
    train = load_pools(hotpotqa_cache, splits=["train"])
    if len(train) < gbm_n or len({pool.question_id for pool in train}) != len(train) or any(
        pool.dataset_id != "hotpotqa" for pool in train
    ):
        raise ValueError("HotpotQA training cache is empty or has wrong dataset IDs")
    hotpot_scores = _hotpotqa_scores(hotpotqa_reranker_scores, hotpotqa_reranker_manifest, train)
    eval_manifest = load_eval_manifest(musique_eval_manifest)
    if eval_manifest.dataset_revision != MUSIQUE_REVISION:
        raise ValueError("MuSiQue dataset revision differs from the frozen revision")
    if eval_manifest.source_sha256 != eval_file_sha256(musique_file):
        raise ValueError("MuSiQue source file hash mismatch")
    cache_meta = json.loads(musique_cache_manifest.read_text(encoding="utf-8"))
    if cache_meta["splits_manifest"]["digest_sha256"] != eval_manifest.digest:
        raise ValueError("MuSiQue cache and evaluation manifest disagree")
    if cache_meta.get("only_split") != split:
        raise ValueError(f"MuSiQue cache must declare only_split={split!r}")
    pools = load_pools(musique_cache, splits=[split])
    if len({pool.question_id for pool in pools}) != len(pools):
        raise ValueError("MuSiQue cache has duplicate question IDs")
    for pool in pools:
        if pool.dataset_id != "musique" or eval_manifest.split_of(pool.question_id) != split or not pool.gold_chunk_ids:
            raise ValueError(f"MuSiQue pool {pool.question_id} has wrong split, dataset or gold")
    expected_ids = set(eval_manifest.question_ids(split))
    actual_ids = {pool.question_id for pool in pools}
    if not actual_ids <= expected_ids:
        raise ValueError("MuSiQue cache contains an undeclared question")
    discarded = sorted(expected_ids - actual_ids)
    if cache_meta.get("limit") is not None or cache_meta.get("manifest_questions_absent_from_source") != 0:
        raise ValueError("MuSiQue cache is limited or incomplete")
    if cache_meta.get("only_split") == split and len(discarded) != cache_meta.get("skipped_gold_not_in_pool"):
        raise ValueError("MuSiQue discarded-question census disagrees with cache manifest")
    pools = tuple(sorted(pools, key=lambda pool: pool.question_id))
    n = len(pools)
    manifest_path = out / MANIFEST_FILENAME
    immutable: dict[str, object] = {
        "schema_version": 1, "evaluation_split": split, "smoke": smoke_dev,
        "n_questions": n, "environment_at_start": environment,
        "code": code, "normative_documents": normative,
        "refit_golden_sha256": golden_sha, "hotpotqa_cache": hotpot_info,
        "musique_cache": musique_info,
        "hotpotqa_reranker_scores_sha256": sha256_file(hotpotqa_reranker_scores),
        "hotpotqa_reranker_manifest_sha256": sha256_file(hotpotqa_reranker_manifest),
        "musique_eval_manifest_sha256": sha256_file(musique_eval_manifest),
        "musique_eval_digest_sha256": eval_manifest.digest,
        "musique_source": {"revision": eval_manifest.dataset_revision,
                           "file": eval_manifest.source_file, "sha256": eval_manifest.source_sha256},
        "question_ids": [pool.question_id for pool in pools],
        "excluded_question_ids": list(eval_manifest.excluded_question_ids),
        "discarded_gold_not_in_pool_ids": discarded,
        "theorem_dead_set": sorted(theorem_dead_rules()),
    }
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if previous is not None:
        if previous.get("status") == "completed":
            raise SystemExit("refusing overwrite of completed Item-13 run")
        for key, value in immutable.items():
            if key != "environment_at_start" and previous.get(key) != value:
                raise SystemExit(f"refusing incompatible Item-13 resume: {key}")
        if previous["environment_at_start"].get("git_commit") != environment.get("git_commit"):
            raise SystemExit("refusing resume across commits")
    elif any((out / name).exists() for name in (CURVE_FILENAME, SCORE_FILENAME, CENSUS_FILENAME, HOPS_FILENAME)):
        raise SystemExit("refusing orphaned Item-13 output without manifest")
    if previous is not None:
        immutable["environment_at_start"] = previous["environment_at_start"]
    manifest: dict[str, object] = {
        **immutable, "status": "running", "started_at": previous.get("started_at", _now()) if previous else _now(),
        "outputs": {}, "counts": {"n_expected_split": len(expected_ids), "n_evaluated": n,
                                "n_discarded_gold_not_in_pool": len(discarded),
                                "gold_chunks_census": dict(sorted(Counter(str(len(pool.gold_chunk_ids)) for pool in pools).items()))},
        "model_fits": dict(previous.get("model_fits", {})) if previous else {},
    }
    _atomic_json(manifest_path, manifest)
    if n < min_eval_questions and not smoke_dev:
        manifest.update(status="stopped_below_floor", environment_at_end=snapshot_environment_at_start(),
                        elapsed_seconds=round(time.monotonic() - started_clock, 3))
        _atomic_json(manifest_path, manifest)
        return 2
    hook = fault_hook or (lambda _event, _key: None)
    try:
        provider = provider_factory()
        if model_identity_factory is None:
            from scripts.run_item12_reranker import (
                _model_identity, _resolve_snapshot, _runtime_versions, DEFAULT_MODEL_HASHES,
            )
            model = _model_identity(provider, snapshot_resolver=_resolve_snapshot,
                                    expected_hashes=DEFAULT_MODEL_HASHES,
                                    runtime_versions_factory=_runtime_versions)
        else:
            model = dict(model_identity_factory(provider))
        if previous and previous.get("reranker_model") is not None and previous["reranker_model"] != model:
            raise ValueError("reranker model identity changed on resume")
        manifest["reranker_model"] = model
        _atomic_json(manifest_path, manifest)
        scores = ScoreCheckpoint(out / SCORE_FILENAME, pools, allow_dev=smoke_dev)
        manifest["score_checkpoint_repairs"] = sorted(scores.repaired)
        _atomic_json(manifest_path, manifest)
        for pool in pools:
            if pool.question_id not in scores.done:
                scores.append_question(pool.question_id, _score_rows(pool, provider))
                hook("after_score_question", pool.question_id)
        score_values = scores.values()
        plan = tuple(TransferGroup(cell) for cell in curve_cells())
        curve = CurveCheckpoint(
            out / CURVE_FILENAME, plan, [pool.question_id for pool in pools],
            columns=CURVE_COLUMNS, row_group_key=_transfer_row_group_key,
            row_validator=_transfer_curve_row_valid,
        )
        manifest["curve_checkpoint_repairs"] = sorted(curve.repaired)
        census = _empty_census()
        if (out / CENSUS_FILENAME).exists():
            census = json.loads((out / CENSUS_FILENAME).read_text(encoding="utf-8"))
            parse_activation_census(census)
        fit_identities: dict[str, object] = manifest["model_fits"]  # type: ignore[assignment]
        for budget_tokens in BUDGETS:
            budget = ContextBudget(max_tokens=budget_tokens)
            train_view: BudgetView | None = None
            eval_view: BudgetView | None = None
            for group in (candidate for candidate in plan if candidate.cell[2] == budget_tokens):
                cell = group.cell
                arm, seed, _ = cell
                key = group.key
                if key in curve.done and arm in {LOGISTIC_ARM, GBM_ARM, SUPERVISED_ARM} and key not in fit_identities:
                    raise ValueError(f"completed supervised group lacks fit identity {key}")
                if key in curve.done and (arm != FUZZY_ARM or census["product"][str(budget_tokens)]["events"]):
                    continue
                fitted = None
                if arm in {LOGISTIC_ARM, GBM_ARM}:
                    if train_view is None:
                        train_view = BudgetView(train, budget)
                    fitted, identity = fit_item11("logistic_n" if arm == LOGISTIC_ARM else "gbm_n",
                                                  logistic_n if arm == LOGISTIC_ARM else gbm_n,
                                                  seed if seed is not None else GBM_FULL_SEED, train_view)
                    fit_identities[key] = identity
                elif arm == SUPERVISED_ARM:
                    fitted, identity = fit_item12(train, hotpot_scores, budget)
                    fit_identities[key] = identity
                if fitted is not None:
                    _atomic_json(manifest_path, manifest)
                predictions = None
                if arm in {LOGISTIC_ARM, GBM_ARM}:
                    if eval_view is None:
                        eval_view = BudgetView(pools, budget)
                    predictions = dict(zip(eval_view.question_ids, predict_score_maps(fitted, eval_view)))
                rows, counts = _evaluate_cell(cell, pools, score_values, fitted, predictions)
                if counts is not None:
                    for norm in T_NORMS:
                        census[norm][str(budget_tokens)] = counts[norm]
                    parse_activation_census(census)
                    _atomic_json(out / CENSUS_FILENAME, census)
                if key not in curve.done:
                    curve.append_group(group, rows)
                hook("after_curve_group", key)
                manifest["counts"]["curve_groups_actual"] = len(curve.done)  # type: ignore[index]
                _atomic_json(manifest_path, manifest)
        curve.validate_complete()
        parse_activation_census(census)
        _atomic_json(out / CENSUS_FILENAME, census)
        _write_hops(out / HOPS_FILENAME, musique_file, eval_manifest.source_sha256,
                    pools, discarded)
        from fuzzy_context.experiments.transfer_validation import (
            oracle_dominance_gate, parse_curve, parse_hops, theorem_gate,
        )
        with (out / CURVE_FILENAME).open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            validated_curve, _ = parse_curve(reader.fieldnames, reader, expected_questions=n)
        with (out / HOPS_FILENAME).open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            parse_hops(reader.fieldnames, reader, validated_curve.questions)
        if not oracle_dominance_gate(validated_curve)["passed"]:
            raise ValueError("Item-13 oracle dominance gate failed")
        if not theorem_gate(parse_activation_census(census), manifest["theorem_dead_set"])["passed"]:
            raise ValueError("Item-13 theorem-dead-rules gate failed")
        if expected_curve_rows(n) != len(curve_cells()) * n:
            raise AssertionError("frozen curve matrix changed unexpectedly")
        _verify_commit(environment, repository)
        if tracked_dirty_checker(repository) or _code_hashes(repository) != code or _normative_hashes(repository) != normative:
            raise ValueError("Item-13 pipeline or normative files changed during the run")
        outputs = {name: {"sha256": sha256_file(out / name)} for name in
                   (CURVE_FILENAME, CENSUS_FILENAME, HOPS_FILENAME, SCORE_FILENAME)}
        manifest.update(status="completed", outputs=outputs,
                        environment_at_end=snapshot_environment_at_start(),
                        elapsed_seconds=round(time.monotonic() - started_clock, 3))
        manifest["counts"].update(curve_rows_actual=expected_curve_rows(n),
                                  curve_groups_actual=len(curve_cells()),
                                  score_questions_actual=len(scores.done),
                                  score_rows_actual=sum(len(pool.chunk_ids) for pool in pools))  # type: ignore[union-attr]
        _atomic_json(manifest_path, manifest)
        return 0
    except BaseException as error:
        manifest.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        failure={"type": type(error).__name__, "message": str(error)},
                        environment_at_end=snapshot_environment_at_start(),
                        elapsed_seconds=round(time.monotonic() - started_clock, 3))
        _atomic_json(manifest_path, manifest)
        raise
