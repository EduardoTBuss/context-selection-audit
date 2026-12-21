"""Run item 11: the data-efficiency curve, as pre-registered.

Pre-registration: ``docs/preregistro/item11_curva_eficiencia_dado.md``.
Implementation decisions D1-D10: ``docs/preregistro/item11_decisoes_implementacao.md``.
Analysis plan: ``docs/reviews/stats_item11_plano_2026-09-19.md``.
All three were dated and committed BEFORE this script ever ran, and none of them
may be edited after seeing an output.

Metric: gold-paragraph recall. NOT task accuracy. No LLM call anywhere here.

    python scripts/build_feature_cache.py --out artifacts/cache     # once
    python scripts/run_data_efficiency.py --out artifacts/data_efficiency

WHY THE BUDGET IS THE OUTER LOOP

Nine values of n, five seeds, two supervised arms, three reference arms, four
budgets. Materialising every test pool at every budget at once would hold about
150k candidate objects in memory, and this machine has already killed a process
under memory pressure. Looping budgets on the outside means one budget's pools
exist at a time, and the checkpoint key carries the budget, so an interrupted
run resumes inside the budget it was in.

TRAIN IS FOR TRAINING, TEST IS FOR MEASURING, DEV IS SPENT

The dev split was consumed by items 2, 3 and 6. This script REFUSES to evaluate
on it - an error on the command line, not a warning in a log nobody reads.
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
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from fuzzy_context.experiments import CONTROL_BUDGETS, FAMILY_BUDGETS
from fuzzy_context.experiments.data_efficiency import (
    ARMS,
    N_GRID,
    REFERENCE_ARMS,
    SEEDS,
    Cell,
    cells,
)
from fuzzy_context.experiments.budget_view import BudgetView
from fuzzy_context.experiments.feature_cache import CachedPool, load_pools
from fuzzy_context.experiments.runtime import (
    sha256_file,
    snapshot_environment_at_start,
)
from fuzzy_context.experiments.scoring import (
    lookup_score_fn,
    oracle_scores_for_pool,
    relevance_scores,
)
from fuzzy_context.experiments.transfer_models import (
    fit_item11_scorer,
    predict_score_maps,
    scorer_for,  # noqa: F401 - re-exported: the runner's historical public name
)
from fuzzy_context.models.supervised import UntrainedConstantScorer
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors._common import greedy_admit
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector

DEFAULT_CACHE = "artifacts/cache/hotpotqa_feature_cache.csv"
DEFAULT_OUT = "artifacts/data_efficiency"
ALL_BUDGETS = (*FAMILY_BUDGETS, *CONTROL_BUDGETS)
EVALUATION_SPLIT = "test"
TRAINING_SPLIT = "train"
FORBIDDEN_SPLIT = "dev"

CURVE_COLUMNS = (
    "cell_id",
    "arm",
    "n",
    "seed",
    "budget_tokens",
    "in_family",
    "question_id",
    "gold_recall",
    "selected_tokens",
    "n_selected",
)
NORMATIVE_DOCUMENTS = (
    "docs/preregistro/item11_curva_eficiencia_dado.md",
    "docs/preregistro/item11_decisoes_implementacao.md",
    "docs/reviews/stats_item11_plano_2026-09-19.md",
    "docs/reviews/stats_item11_adendo_pre_run_2026-09-20.md",
)
MANIFEST_SCHEMA_VERSION = 2


# ---------------------------------------------------------------------------
# Materialisation
# ---------------------------------------------------------------------------
#
# ``BudgetView`` lives in ``fuzzy_context.experiments.budget_view`` (single
# source, shared with the Item-13 transfer pipeline) and is re-exported here.


def gold_recall(gold: frozenset[str], selected_ids: Sequence[str]) -> float:
    """Fraction of gold paragraphs kept. Gold is read HERE, after selection."""
    if not gold:
        raise ValueError("a question with no gold cannot have a recall")
    return sum(1 for chunk_id in selected_ids if chunk_id in gold) / len(gold)


# ---------------------------------------------------------------------------
# The arms
# ---------------------------------------------------------------------------


# ``scorer_for`` (D1/D4) and the supervised fit live in
# ``fuzzy_context.experiments.transfer_models``: one place fits each model, and
# Item 13 re-fits through that same place. ``scorer_for`` is re-exported here.


def static_scores_for_cell(
    cell: Cell,
    view: BudgetView,
    train_view: BudgetView | None,
) -> tuple[list[dict[str, float]], dict[str, object]]:
    """Scores per question for an arm whose score ignores what was admitted.

    Returns the per-question score maps plus the identity of whatever produced
    them, which goes verbatim into the manifest.
    """
    if cell.arm == "topk_relevance":
        return [relevance_scores(pool) for pool in view.pools], {
            "name": "topk_relevance",
            "score": "the relevance feature, unchanged",
            "labels_consumed": 0,
        }

    if cell.arm == "oracle_ceiling":
        maps = [
            oracle_scores_for_pool(pool, gold, view.budget)
            for pool, gold in zip(view.pools, view.gold)
        ]
        return maps, {
            "name": "oracle_ceiling",
            "score": "D5: gold first, cheapest gold first",
            "is_a_ceiling_not_a_method": True,
        }

    # Supervised arms, including the n = 0 floor of D1.
    if cell.n == 0:
        floor = UntrainedConstantScorer()
        maps = [
            floor.score_chunks(pool, view.budget, question="") for pool in view.pools
        ]
        identity = floor.identity()
        identity["labels_consumed"] = 0
        return maps, identity

    assert train_view is not None and cell.seed is not None and cell.n is not None
    scorer, identity = fit_item11_scorer(cell.arm, cell.n, cell.seed, train_view)
    maps = predict_score_maps(scorer, view)
    return maps, identity


def evaluate_cell(
    cell: Cell,
    view: BudgetView,
    train_view: BudgetView | None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """One row per question for this (arm, n, seed, budget).

    Every arm goes through ``greedy_admit`` - the single source of the admission
    procedure (D6). The dynamic fuzzy arm supplies its own score function; the
    static arms supply a lookup over precomputed scores. The loop is literally
    the same code in both cases, which is the only reason the comparison
    isolates the scoring function.
    """
    budget = view.budget
    rows: list[dict[str, object]] = []

    if cell.arm == "fuzzy_20rules":
        selector = AdaptiveFuzzySelector()
        identity: dict[str, object] = {
            "name": "fuzzy_20rules",
            "score": "the 20-rule hand-written base over CORE5",
            "labels_consumed": 0,
            "dynamic_score": True,
        }
        traces = (selector.select(pool, budget) for pool in view.pools)
    else:
        maps, identity = static_scores_for_cell(cell, view, train_view)
        traces = (
            greedy_admit(
                selector=cell.arm,
                candidates=pool,
                budget=budget,
                score_fn=lookup_score_fn(score_map, budget),
            )
            for pool, score_map in zip(view.pools, maps)
        )

    for question_id, gold, trace in zip(view.question_ids, view.gold, traces):
        rows.append(
            {
                "arm": cell.arm,
                "n": "" if cell.n is None else cell.n,
                "seed": "" if cell.seed is None else cell.seed,
                "budget_tokens": budget.max_tokens,
                "in_family": int(budget.max_tokens in FAMILY_BUDGETS),
                "question_id": question_id,
                "gold_recall": gold_recall(gold, trace.selected_chunk_ids),
                "selected_tokens": trace.total_tokens,
                "n_selected": len(trace.selected_chunk_ids),
            }
        )
    return rows, identity


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


class CheckpointedCsv:
    """Append cells efficiently; repair any torn cell before resuming.

    A process can die between any two CSV writes.  Therefore a cell is complete
    only when it contains every expected question exactly once.  On resume the
    whole fragment of any incomplete/duplicated/unknown cell is removed before
    work continues.  This gives cell-level transactional semantics without an
    O(total rows) rewrite after each of the 308 normal appends.
    """

    def __init__(
        self,
        path: Path,
        header: Sequence[str],
        *,
        expected_cells: Mapping[str, tuple[Cell, int]],
        expected_question_ids: Sequence[str],
    ) -> None:
        self.path = path
        self.header = list(header)
        self.done: set[str] = set()
        self.repaired: set[str] = set()
        self.expected_cells = dict(expected_cells)
        self.expected_keys = set(expected_cells)
        self.expected_question_ids = set(expected_question_ids)
        self.question_index = {
            question_id: index for index, question_id in enumerate(expected_question_ids)
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames != self.header:
                    raise ValueError(
                        f"checkpoint header mismatch: {reader.fieldnames!r} != {self.header!r}"
                    )
                stats = self._scan(reader)
            self.done = {
                key for key, (count, unique, valid, _seen) in stats.items()
                if key in self.expected_keys
                and count == len(self.expected_question_ids)
                and unique == len(self.expected_question_ids)
                and valid
            }
            self.repaired = set(stats) - self.done
            if self.repaired:
                self._rewrite_filtered(self.done)
        else:
            self._rewrite([])

    def _scan(
        self, rows: Iterable[Mapping[str, str]]
    ) -> dict[str, tuple[int, int, bool, bytearray]]:
        stats: dict[str, tuple[int, int, bool, bytearray]] = {}
        for row in rows:
            key = row.get("cell_id", "")
            count, unique, valid, seen = stats.get(
                key, (0, 0, True, bytearray(len(self.question_index)))
            )
            count += 1
            question_index = self.question_index.get(row.get("question_id", ""))
            if question_index is None or seen[question_index]:
                valid = False
            else:
                seen[question_index] = 1
                unique += 1
            expected = self.expected_cells.get(key)
            if expected is None or not _row_matches_cell(row, *expected):
                valid = False
            stats[key] = (count, unique, valid, seen)
        return stats

    def _rewrite(self, rows: Iterable[Mapping[str, object]]) -> None:
        temporary = self.path.with_name(f".{self.path.name}.repair-{os.getpid()}.tmp")
        try:
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.header)
                writer.writeheader()
                writer.writerows(rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def _rewrite_filtered(self, kept_keys: set[str]) -> None:
        temporary = self.path.with_name(f".{self.path.name}.repair-{os.getpid()}.tmp")
        try:
            with (
                self.path.open("r", newline="", encoding="utf-8") as source,
                temporary.open("w", newline="", encoding="utf-8") as target,
            ):
                reader = csv.DictReader(source)
                writer = csv.DictWriter(target, fieldnames=self.header)
                writer.writeheader()
                writer.writerows(
                    row for row in reader if row.get("cell_id") in kept_keys
                )
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def invalidate(self, cell_id: str) -> None:
        self._rewrite_filtered(self.done - {cell_id})
        self.done.discard(cell_id)
        self.repaired.add(cell_id)

    def append(self, cell_id: str, rows: Sequence[Mapping[str, object]]) -> None:
        question_ids = [str(row.get("question_id", "")) for row in rows]
        expected_cell = self.expected_cells.get(cell_id)
        if (
            expected_cell is None
            or len(rows) != len(self.expected_question_ids)
            or len(set(question_ids)) != len(question_ids)
            or set(question_ids) != self.expected_question_ids
            or any(not _row_matches_cell(row, *expected_cell) for row in rows)
        ):
            raise ValueError(f"cell {cell_id!r} does not contain the exact question set")
        if cell_id in self.done:
            raise ValueError(f"cell {cell_id!r} is already complete")
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.header)
            for row in rows:
                writer.writerow({**row, "cell_id": cell_id})
            handle.flush()
            os.fsync(handle.fileno())
        self.done.add(cell_id)


def cell_key(cell: Cell, budget_tokens: int) -> str:
    return f"{cell.cell_id}:budget={budget_tokens}"


def _row_matches_cell(row: Mapping[str, object], cell: Cell, budget: int) -> bool:
    """Validate identity and parse every metric, catching torn final rows."""
    try:
        recall = float(row["gold_recall"])
        selected_tokens = int(row["selected_tokens"])
        n_selected = int(row["n_selected"])
        expected_n = "" if cell.n is None else str(cell.n)
        expected_seed = "" if cell.seed is None else str(cell.seed)
        return (
            str(row["arm"]) == cell.arm
            and str(row["n"]) == expected_n
            and str(row["seed"]) == expected_seed
            and str(row["budget_tokens"]) == str(budget)
            and str(row["in_family"]) == str(int(budget in FAMILY_BUDGETS))
            and math.isfinite(recall)
            and 0.0 <= recall <= 1.0
            and 0 <= selected_tokens <= budget
            and n_selected >= 0
        )
    except (KeyError, TypeError, ValueError):
        return False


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


def _gold_census(pools: Sequence[CachedPool]) -> dict[str, object]:
    counts = [len(pool.gold_chunk_ids) for pool in pools]
    histogram = {
        str(count): counts.count(count) for count in sorted(set(counts))
    }
    return {
        "questions": len(pools),
        "questions_with_gold": sum(count > 0 for count in counts),
        "gold_paragraphs": sum(counts),
        "min_gold_per_question": min(counts),
        "max_gold_per_question": max(counts),
        "by_gold_chunks": histogram,
    }


def _normative_hashes(repository: Path) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for relative in NORMATIVE_DOCUMENTS:
        path = repository / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing normative document: {path}")
        result[relative] = {"sha256": sha256_file(path)}
    return result


def _code_hashes(repository: Path) -> dict[str, str]:
    paths = [
        repository / "scripts" / "run_data_efficiency.py",
        repository / "pyproject.toml",
        *(repository / "src" / "fuzzy_context").rglob("*.py"),
    ]
    digest = hashlib.sha256()
    for path in sorted(paths):
        relative = path.relative_to(repository).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "runner_sha256": sha256_file(repository / "scripts" / "run_data_efficiency.py"),
        "source_tree_sha256": digest.hexdigest(),
    }


def _environment_signature(environment: Mapping[str, object]) -> dict[str, object]:
    return {
        key: environment.get(key)
        for key in (
            "python",
            "platform",
            "packages",
            "scikit_learn",
            "git_commit",
            "git_dirty",
        )
    }


def _validate_resume(
    previous: Mapping[str, object],
    *,
    environment: Mapping[str, object],
    cache_sha256: str,
    normative_documents: Mapping[str, object],
    code: Mapping[str, str],
    matrix: Mapping[str, object],
) -> None:
    if previous.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise SystemExit("refusing resume: manifest schema is incompatible")
    previous_environment = previous.get("environment_at_start")
    previous_commit = (
        previous_environment.get("git_commit")
        if isinstance(previous_environment, Mapping)
        else None
    )
    if previous_commit != environment.get("git_commit"):
        raise SystemExit("refusing resume: git commit is incompatible")
    if _environment_signature(previous_environment) != _environment_signature(environment):
        raise SystemExit("refusing resume: runtime environment is incompatible")
    if previous.get("code") != code:
        raise SystemExit("refusing resume: source-code fingerprint is incompatible")
    previous_cache = previous.get("cache")
    previous_cache_hash = (
        previous_cache.get("sha256") if isinstance(previous_cache, Mapping) else None
    )
    if previous_cache_hash != cache_sha256:
        raise SystemExit("refusing resume: cache hash is incompatible")
    if previous.get("normative_documents") != normative_documents:
        raise SystemExit("refusing resume: normative document hashes are incompatible")
    if previous.get("matrix") != matrix:
        raise SystemExit("refusing resume: effective matrix is incompatible")


def _validate_complete_curve(
    path: Path,
    *,
    plan: Sequence[Cell],
    budgets: Sequence[int],
    expected_question_ids: Sequence[str],
) -> dict[str, int]:
    question_index = {
        question_id: index for index, question_id in enumerate(expected_question_ids)
    }
    expected: dict[str, tuple[Cell, int]] = {
        cell_key(cell, budget): (cell, budget) for budget in budgets for cell in plan
    }
    stats: dict[str, tuple[int, int, bool, bytearray]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(CURVE_COLUMNS):
            raise ValueError("curve.csv has an incompatible header")
        for row in reader:
            key = row.get("cell_id", "")
            count, unique, valid, seen = stats.get(
                key, (0, 0, True, bytearray(len(question_index)))
            )
            count += 1
            index = question_index.get(row.get("question_id", ""))
            if index is None or seen[index]:
                valid = False
            else:
                seen[index] = 1
                unique += 1
            expected_cell = expected.get(key)
            if expected_cell is None or not _row_matches_cell(row, *expected_cell):
                valid = False
            stats[key] = (count, unique, valid, seen)
    if set(stats) != set(expected):
        raise ValueError("curve.csv does not contain exactly the expected groups")
    for key, (count, unique, valid, _seen) in stats.items():
        if (
            count != len(question_index)
            or unique != len(question_index)
            or not valid
        ):
            raise ValueError(f"group {key!r} does not contain the exact question set")
    actual_rows = sum(count for count, _unique, _valid, _seen in stats.values())
    expected_rows = len(expected) * len(question_index)
    if actual_rows != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, found {actual_rows}")
    return {
        "expected_groups": len(expected),
        "actual_groups": len(stats),
        "expected_questions_per_group": len(question_index),
        "expected_rows": expected_rows,
        "actual_rows": actual_rows,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def ceiling_from_curve(path: Path) -> dict[str, object]:
    """Read the ceiling back OUT of the artefact that was written.

    Not accumulated in memory during the run, on purpose: a resumed run skips
    the cells it already has, so an in-memory accumulator would silently produce
    a ceiling computed from only the cells of the last attempt. Deriving it from
    the CSV means the published ceiling and the published rows cannot disagree.
    """
    totals: dict[str, list[float]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["arm"] != "oracle_ceiling":
                continue
            totals.setdefault(row["budget_tokens"], []).append(float(row["gold_recall"]))
    return {
        budget: {
            "mean_gold_recall": sum(values) / len(values),
            "n_questions": len(values),
            "reading": "a CEILING, never a method (pre-registration, section 5)",
        }
        for budget, values in sorted(totals.items(), key=lambda item: int(item[0]))
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(ALL_BUDGETS))
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--n-grid", type=int, nargs="+", default=list(N_GRID))
    parser.add_argument("--limit-test", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument(
        "--evaluation-split",
        default=EVALUATION_SPLIT,
        help="test, and nothing else. Present so the refusal is explicit, not implicit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    # FIRST line of work. A manifest written at the end records the commit of the
    # end, and a long run moves the commit under it - that happened here on
    # 2026-09-19 and pointed a real artefact at code that did not produce it.
    environment = snapshot_environment_at_start()
    environment["scikit_learn"] = version("scikit-learn")
    args = parse_args(argv)
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if args.evaluation_split == FORBIDDEN_SPLIT:
        raise SystemExit(
            "refusing to evaluate on dev: it was spent on items 2, 3 and 6, and "
            "reusing it would make this curve a second look at data already seen. "
            "The pre-registration says test, once."
        )
    if args.evaluation_split != EVALUATION_SPLIT:
        raise SystemExit(f"unknown evaluation split {args.evaluation_split!r}")

    out_dir = Path(args.out)
    cache_path = Path(args.cache)
    if not cache_path.exists():
        raise SystemExit(
            f"no feature cache at {cache_path}. Build it first:\n"
            "    python scripts/build_feature_cache.py --out artifacts/cache"
        )

    budgets = sorted(args.budgets)
    if (
        not budgets
        or len(set(budgets)) != len(budgets)
        or not set(budgets) <= set(ALL_BUDGETS)
    ):
        raise SystemExit(f"budgets must be a non-empty unique subset of {ALL_BUDGETS}")
    try:
        plan = cells(
            arms=tuple(args.arms), seeds=tuple(args.seeds), n_grid=tuple(args.n_grid)
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    repository = Path(__file__).resolve().parents[1]
    cache_sha256 = sha256_file(cache_path)
    normative_documents = _normative_hashes(repository)
    code = _code_hashes(repository)
    effective_arms = [arm for arm in ARMS if arm in args.arms]
    effective_seeds = sorted(args.seeds)
    effective_n_grid = [n for n in N_GRID if n in args.n_grid]

    print("loading cached pools...", file=sys.stderr, flush=True)
    test_pools = load_pools(cache_path, splits=[EVALUATION_SPLIT], limit=args.limit_test)
    train_pools = load_pools(cache_path, splits=[TRAINING_SPLIT], limit=args.limit_train)
    if not test_pools or not train_pools:
        raise SystemExit("the cache carries no train or no test questions")
    print(
        f"  train {len(train_pools)} questions, test {len(test_pools)} questions",
        file=sys.stderr,
        flush=True,
    )

    test_question_ids = [pool.question_id for pool in test_pools]
    train_question_ids = [pool.question_id for pool in train_pools]
    if len(set(test_question_ids)) != len(test_question_ids):
        raise SystemExit("test cache contains duplicate question IDs")
    if len(set(train_question_ids)) != len(train_question_ids):
        raise SystemExit("train cache contains duplicate question IDs")

    expected_groups = len(plan) * len(budgets)
    expected_rows = expected_groups * len(test_pools)
    matrix = {
        "budgets": budgets,
        "arms": effective_arms,
        "seeds": effective_seeds,
        "n_grid": effective_n_grid,
        "cell_ids": [cell.cell_id for cell in plan],
        "expected_groups": expected_groups,
        "expected_questions_per_group": len(test_pools),
        "expected_rows": expected_rows,
        "limit_test": args.limit_test,
        "limit_train": args.limit_train,
        "test_question_set_sha256": _question_set_sha256(test_question_ids),
        "train_question_set_sha256": _question_set_sha256(train_question_ids),
    }

    is_standard = (
        tuple(budgets) == tuple(sorted(ALL_BUDGETS))
        and tuple(effective_arms) == tuple(ARMS)
        and tuple(effective_seeds) == tuple(SEEDS)
        and tuple(effective_n_grid) == tuple(N_GRID)
        and args.limit_test is None
        and args.limit_train is None
    )
    if is_standard and (
        len(plan) != 77
        or len(budgets) != 4
        or len(train_pools) != 1488
        or len(test_pools) != 3689
        or expected_groups != 308
        or expected_rows != 1_136_212
    ):
        raise SystemExit(
            "standard matrix census mismatch: expected exactly "
            "77 cells x 4 budgets x 3689 questions = 1,136,212 rows"
        )

    cache_build_manifest: dict[str, object] | None = None
    if is_standard:
        cache_manifest_path = cache_path.parent / "manifest.json"
        try:
            cache_manifest_payload = json.loads(
                cache_manifest_path.read_text(encoding="utf-8")
            )
            recorded_hash = cache_manifest_payload["sha256"][cache_path.name]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
            raise SystemExit(
                f"standard run requires a readable cache manifest: {error}"
            ) from error
        if recorded_hash != cache_sha256:
            raise SystemExit(
                "standard run cache hash differs from the frozen cache manifest"
            )
        cache_build_manifest = {
            "path": str(cache_manifest_path.resolve()),
            "sha256": sha256_file(cache_manifest_path),
            "recorded_cache_sha256": recorded_hash,
        }

    manifest_path = out_dir / "manifest.json"
    curve_path = out_dir / "curve.csv"
    previous: dict[str, object] | None = None
    if manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SystemExit(f"refusing resume: unreadable manifest: {error}") from error
        _validate_resume(
            previous,
            environment=environment,
            cache_sha256=cache_sha256,
            normative_documents=normative_documents,
            code=code,
            matrix=matrix,
        )
    elif curve_path.exists() and curve_path.stat().st_size:
        raise SystemExit("refusing resume: curve.csv exists without a compatible manifest")

    started = time.time()
    previous_elapsed = (
        float(previous.get("elapsed_seconds", 0.0)) if previous is not None else 0.0
    )
    identities: dict[str, object] = {}
    if previous is not None and isinstance(previous.get("arm_identities"), Mapping):
        identities.update(previous["arm_identities"])
    started_at = (
        str(previous.get("started_at_utc"))
        if previous is not None and previous.get("started_at_utc")
        else _utc_now()
    )
    current_command = {
        "argv": [sys.executable, str(Path(__file__).resolve()), *raw_argv],
        "args": vars(args),
        "effective_args": {
            **vars(args),
            "budgets": budgets,
            "arms": effective_arms,
            "seeds": effective_seeds,
            "n_grid": effective_n_grid,
        },
    }
    resume_history = (
        list(previous.get("resume_history", [])) if previous is not None else []
    )
    if previous is not None:
        resume_history.append({"at_utc": _utc_now(), "command": current_command})
    manifest: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment": "item 11 - data-efficiency curve",
        "metric": "gold-paragraph recall. NOT task accuracy. No LLM was called.",
        "preregistration": [
            "docs/preregistro/item11_curva_eficiencia_dado.md",
            "docs/preregistro/item11_decisoes_implementacao.md",
        ],
        "analysis_plan": [
            "docs/reviews/stats_item11_plano_2026-09-19.md",
            "docs/reviews/stats_item11_adendo_pre_run_2026-09-20.md",
        ],
        "normative_documents": normative_documents,
        "code": code,
        "state": "running",
        "started_at_utc": started_at,
        "resumed_at_utc": _utc_now() if previous is not None else None,
        "ended_at_utc": None,
        "exit_code": None,
        "environment_at_start": (
            previous.get("environment_at_start") if previous is not None else environment
        ),
        "resume_environment": environment if previous is not None else None,
        "command": previous.get("command") if previous is not None else current_command,
        "resume_history": resume_history,
        "cwd": str(Path.cwd().resolve()),
        "cache": {
            "path": str(cache_path.resolve()),
            "sha256": cache_sha256,
            "build_manifest": cache_build_manifest,
        },
        "evaluation_split": EVALUATION_SPLIT,
        "training_split": TRAINING_SPLIT,
        "refused_split": FORBIDDEN_SPLIT,
        "n_test_questions": len(test_pools),
        "n_train_questions": len(train_pools),
        "gold_chunks_census": {
            "test": _gold_census(test_pools),
            "train": _gold_census(train_pools),
        },
        "matrix": matrix,
        "budgets": {
            "effective": budgets,
            "family": [value for value in budgets if value in FAMILY_BUDGETS],
            "control": [value for value in budgets if value in CONTROL_BUDGETS],
        },
        "arms": effective_arms,
        "seeds": effective_seeds,
        "n_grid": effective_n_grid,
        "reference_arms": [arm for arm in REFERENCE_ARMS if arm in effective_arms],
        "cells": [cell.cell_id for cell in plan],
        "arm_identities": identities,
        "counts": {
            "expected_groups": expected_groups,
            "actual_groups": 0,
            "expected_questions_per_group": len(test_pools),
            "expected_rows": expected_rows,
            "actual_rows": 0,
        },
    }
    # This is deliberately before CheckpointedCsv and, critically, before the
    # first evaluate_cell call.  A killed first cell still leaves provenance.
    _write_json_atomic(manifest, manifest_path)

    try:
        expected_cells = {
            cell_key(cell, budget): (cell, budget)
            for budget in budgets
            for cell in plan
        }
        expected_keys = list(expected_cells)
        curve = CheckpointedCsv(
            curve_path,
            CURVE_COLUMNS,
            expected_cells=expected_cells,
            expected_question_ids=test_question_ids,
        )
        # A complete CSV cell without its fitted-model identity is not a complete
        # checkpoint. Recompute it rather than publishing a provenance hole.
        for key in tuple(curve.done):
            if key not in identities:
                curve.invalidate(key)
        identities = {key: value for key, value in identities.items() if key in curve.done}
        manifest["arm_identities"] = identities
        manifest["checkpoint_repairs"] = sorted(curve.repaired)
        manifest["counts"] = {
            **manifest["counts"],
            "actual_groups": len(curve.done),
            "actual_rows": len(curve.done) * len(test_pools),
        }
        _write_json_atomic(manifest, manifest_path)

        total = expected_groups
        position = 0
        for budget_tokens in budgets:
            budget = ContextBudget(max_tokens=budget_tokens)
            print(
                f"budget {budget_tokens}: materialising pools...",
                file=sys.stderr,
                flush=True,
            )
            test_view = BudgetView(test_pools, budget)
            train_view = BudgetView(train_pools, budget)

            for cell in plan:
                key = cell_key(cell, budget_tokens)
                position += 1
                if key in curve.done:
                    continue
                rows, identity = evaluate_cell(cell, test_view, train_view)
                curve.append(key, rows)
                identities[key] = identity
                manifest["arm_identities"] = identities
                manifest["counts"] = {
                    **manifest["counts"],
                    "actual_groups": len(curve.done),
                    "actual_rows": len(curve.done) * len(test_pools),
                }
                attempt_elapsed = time.time() - started
                manifest["elapsed_seconds_this_attempt"] = round(attempt_elapsed, 1)
                manifest["elapsed_seconds"] = round(previous_elapsed + attempt_elapsed, 1)
                _write_json_atomic(manifest, manifest_path)
                elapsed = time.time() - started
                print(
                    f"  [{position}/{total}] {key} ({elapsed:.0f}s elapsed)",
                    file=sys.stderr,
                    flush=True,
                )

            del test_view, train_view

        counts = _validate_complete_curve(
            curve.path,
            plan=plan,
            budgets=budgets,
            expected_question_ids=test_question_ids,
        )
        if set(identities) != set(expected_keys):
            raise ValueError("arm identities do not cover every completed cell")
        oracle_path = out_dir / "oracle_ceiling.json"
        _write_json_atomic(
            {
                "experiment": "item 11 - oracle ceiling on the frozen test split",
                "metric": "gold-paragraph recall. NOT task accuracy.",
                "reading": "an upper bound on what ANY selector can reach at this budget",
                "by_budget": ceiling_from_curve(curve.path),
            },
            oracle_path,
        )
        manifest.update(
            {
                "state": "completed",
                "ended_at_utc": _utc_now(),
                "exit_code": 0,
                "counts": counts,
                "arm_identities": identities,
                "elapsed_seconds_this_attempt": round(time.time() - started, 1),
                "elapsed_seconds": round(previous_elapsed + time.time() - started, 1),
                "sha256": {
                    "curve.csv": sha256_file(curve.path),
                    "oracle_ceiling.json": sha256_file(oracle_path),
                },
            }
        )
        manifest.pop("failure", None)
        _write_json_atomic(manifest, manifest_path)
        print(json.dumps({"cells": len(plan), "budgets": len(budgets)}, indent=2))
        return 0
    except BaseException as error:
        manifest.update(
            {
                "state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "ended_at_utc": _utc_now(),
                "exit_code": 130 if isinstance(error, KeyboardInterrupt) else 1,
                "elapsed_seconds_this_attempt": round(time.time() - started, 1),
                "elapsed_seconds": round(previous_elapsed + time.time() - started, 1),
                "arm_identities": identities,
                "failure": {"type": type(error).__name__, "message": str(error)},
            }
        )
        manifest.pop("sha256", None)
        try:
            _write_json_atomic(manifest, manifest_path)
        except Exception:  # noqa: BLE001 - preserve the original failure
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
