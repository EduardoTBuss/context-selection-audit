"""Item 13, gate 6: the deterministic re-fit reproduces the published HotpotQA curves.

Pre-registration ``docs/preregistro/item13_transferencia_musique.md`` section 3.4
and pre-run plan ``docs/reviews/stats_item13_plano_pre_run_2026-09-23.md``
section 13 (gate 6). The runners of Items 11 and 12 never persisted a model, so
the model Item 13 transfers to MuSiQue is a deterministic RE-FIT. This script is
the proof that the re-fit IS the published model: it re-fits, from the frozen
HotpotQA ``train`` split and through ``fuzzy_context.experiments.transfer_models``
(the single place that fits these models),

* ``logistic_n``, n = 10, seeds 11-15            (Item 11, D2 nested draws),
* ``gbm_n``,      n = 1488, seed 11              (Item 11, D10 single cell),
* the 11-column GBM ``reranker_plus_supervised`` (Item 12, seed 11),

one model per budget (256/512/1024/2048, D9), re-selects every HotpotQA ``test``
question through ``greedy_admit`` and compares, row by row
(``question_id``, ``budget_tokens`` -> ``gold_recall``, ``selected_tokens``,
``n_selected``), with ``artifacts/data_efficiency/curve.csv`` and
``artifacts/reranker/curve.csv``. It also compares each re-fitted model's identity
(hyperparameters, sample size, ``n_iter_``, ...) with the one the run recorded.

Before anything is fitted, the SHA-256 of every input is checked against the
manifests; a mismatch is a refusal, not a warning. The 110 MB Item-11 curve is
streamed with ``csv`` and filtered by cell; it is never held in memory whole.

Exit 0 if and only if everything is identical. Nothing under ``artifacts/`` is
written unless ``--out`` points there. No MuSiQue file is read.

    python scripts/verify_transfer_refit.py --out <tmp>/refit_golden.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from fuzzy_context.experiments.budget_view import BudgetView
from fuzzy_context.experiments.data_efficiency import (
    FULL_TRAIN_N,
    FULL_TRAIN_SEED,
    SEEDS,
    Cell,
)
from fuzzy_context.experiments.feature_cache import CachedPool, load_pools
from fuzzy_context.experiments.reranker import (
    ALL_BUDGETS,
    CURVE_COLUMNS as ITEM12_CURVE_COLUMNS,
    EVALUATION_SPLIT,
    SCORE_COLUMNS,
    SUPERVISED_ARM,
    TRAINING_SPLIT,
)
from fuzzy_context.experiments.runtime import (
    sha256_file,
    sha256_file_eol_normalized,
    snapshot_environment_at_start,
)
from fuzzy_context.experiments.scoring import lookup_score_fn
from fuzzy_context.experiments.transfer_models import (
    attach_cross_encoder_scores,
    fit_item11_scorer,
    fit_item12_gbm,
    predict_score_maps,
)
from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors._common import greedy_admit

try:  # Importable both as ``scripts.verify_transfer_refit`` and as a script file.
    from scripts.run_data_efficiency import (
        CURVE_COLUMNS as ITEM11_CURVE_COLUMNS,
        cell_key,
        gold_recall,
    )
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use
    from run_data_efficiency import (
        CURVE_COLUMNS as ITEM11_CURVE_COLUMNS,
        cell_key,
        gold_recall,
    )

DEFAULT_CACHE = "artifacts/cache/hotpotqa_feature_cache.csv"
DEFAULT_CACHE_MANIFEST = "artifacts/cache/manifest.json"
DEFAULT_ITEM11_CURVE = "artifacts/data_efficiency/curve.csv"
DEFAULT_ITEM11_MANIFEST = "artifacts/data_efficiency/manifest.json"
DEFAULT_ITEM12_CURVE = "artifacts/reranker/curve.csv"
DEFAULT_ITEM12_MANIFEST = "artifacts/reranker/manifest.json"
DEFAULT_RERANKER_SCORES = "artifacts/reranker/reranker_scores.csv"
DEFAULT_OUT = "artifacts/musique_transfer/refit_golden.json"

# Pre-registration Item 13, section 3.3: the transferred supervised arms.
TRANSFER_N = 10
ITEM11_CELLS: tuple[Cell, ...] = (
    *(Cell("logistic_n", TRANSFER_N, seed) for seed in SEEDS),
    Cell("gbm_n", FULL_TRAIN_N, FULL_TRAIN_SEED),
)
COMPARED_FIELDS = ("gold_recall", "selected_tokens", "n_selected")
MAX_EXAMPLES = 5

# (gold_recall, selected_tokens, n_selected) exactly as the CSV stores them.
RecordedRow = tuple[str, str, str]
Recomputed = tuple[float, int, int]


# ---------------------------------------------------------------------------
# Input provenance
# ---------------------------------------------------------------------------


def _read_json(path: Path, label: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"refusing gate 6: unreadable {label} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise SystemExit(f"refusing gate 6: {label} {path} is not a JSON object")
    return payload


def _recorded(payload: Mapping[str, object], *keys: str) -> object:
    value: object = payload
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def verify_inputs(
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, object]], dict[str, object], dict[str, object]]:
    """SHA-256 of every input vs. its manifest; any mismatch refuses the gate.

    Returns the provenance report plus the two run manifests (Item 11, Item 12).
    """
    cache_manifest = _read_json(Path(args.cache_manifest), "cache manifest")
    item11 = _read_json(Path(args.item11_manifest), "Item-11 manifest")
    item12 = _read_json(Path(args.item12_manifest), "Item-12 manifest")
    if item11.get("state") != "completed":
        raise SystemExit("refusing gate 6: the Item-11 manifest is not 'completed'")
    if item12.get("status") != "completed":
        raise SystemExit("refusing gate 6: the Item-12 manifest is not 'completed'")

    cache = Path(args.cache)
    # (label, path, [(manifest label, recorded hash), ...])
    checks: list[tuple[str, Path, list[tuple[str, object]]]] = [
        (
            "cache",
            cache,
            [
                ("cache manifest", _recorded(cache_manifest, "sha256", cache.name)),
                ("Item-11 manifest", _recorded(item11, "cache", "sha256")),
                ("Item-12 manifest", _recorded(item12, "cache", "sha256")),
            ],
        ),
        (
            "item11_curve",
            Path(args.item11_curve),
            [("Item-11 manifest", _recorded(item11, "sha256", "curve.csv"))],
        ),
        (
            "item12_curve",
            Path(args.item12_curve),
            [("Item-12 manifest", _recorded(item12, "outputs", "curve.csv", "sha256"))],
        ),
        (
            "reranker_scores",
            Path(args.reranker_scores),
            [
                (
                    "Item-12 manifest",
                    _recorded(item12, "outputs", "reranker_scores.csv", "sha256"),
                )
            ],
        ),
    ]
    report: dict[str, dict[str, object]] = {}
    for label, path, recorded in checks:
        if not path.is_file():
            raise SystemExit(f"refusing gate 6: missing input {label}: {path}")
        actual = sha256_file(path)
        for manifest_label, expected in recorded:
            if not isinstance(expected, str):
                raise SystemExit(
                    f"refusing gate 6: {manifest_label} records no SHA-256 for {label}"
                )
            if expected != actual:
                raise SystemExit(
                    f"refusing gate 6: {label} {path} has SHA-256 {actual}, "
                    f"but the {manifest_label} records {expected}"
                )
        report[label] = {
            "path": str(path.resolve()),
            "sha256": actual,
            "matches": [manifest_label for manifest_label, _ in recorded],
        }
    for label, path in (
        ("cache_manifest", Path(args.cache_manifest)),
        ("item11_manifest", Path(args.item11_manifest)),
        ("item12_manifest", Path(args.item12_manifest)),
    ):
        report[label] = {"path": str(path.resolve()), "sha256": sha256_file(path)}
    return report, item11, item12


# ---------------------------------------------------------------------------
# Streaming readers
# ---------------------------------------------------------------------------


def read_recorded(
    path: Path,
    header: Sequence[str],
    group_of: Callable[[Mapping[str, str]], str | None],
) -> tuple[dict[str, dict[str, RecordedRow]], dict[str, int]]:
    """Stream a curve, keeping only the rows whose ``group_of`` is not None.

    Returns ``{group: {question_id: (gold_recall, selected_tokens, n_selected)}}``
    and ``{group: duplicated rows}``. Memory is O(kept rows), never O(file).
    """
    recorded: dict[str, dict[str, RecordedRow]] = {}
    duplicates: dict[str, int] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(header):
            raise SystemExit(f"refusing gate 6: {path} has header {reader.fieldnames!r}")
        for row in reader:
            group = group_of(row)
            if group is None:
                continue
            rows = recorded.setdefault(group, {})
            question_id = row["question_id"]
            if question_id in rows:
                duplicates[group] = duplicates.get(group, 0) + 1
                continue
            rows[question_id] = (row["gold_recall"], row["selected_tokens"], row["n_selected"])
    return recorded, duplicates


def read_reranker_scores(
    path: Path, pools: Sequence[CachedPool]
) -> dict[str, dict[str, float]]:
    """``question_id -> chunk_id -> cross_encoder_score``; READ-ONLY.

    ``ScoreCheckpoint`` is deliberately not used: it repairs (rewrites) a torn
    file, and this gate must never write to the frozen run it is checking.
    Bijectivity per pool is enforced later by ``attach_cross_encoder_scores``.
    """
    wanted = {pool.question_id for pool in pools}
    values: dict[str, dict[str, float]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(SCORE_COLUMNS):
            raise SystemExit(f"refusing gate 6: {path} has header {reader.fieldnames!r}")
        for row in reader:
            if row["question_id"] in wanted:
                values.setdefault(row["question_id"], {})[row["chunk_id"]] = float(
                    row["cross_encoder_score"]
                )
    missing = wanted - set(values)
    if missing:
        raise SystemExit(
            f"refusing gate 6: reranker scores lack {len(missing)} train/test questions"
        )
    return values


# ---------------------------------------------------------------------------
# Re-selection and comparison
# ---------------------------------------------------------------------------


def select(
    arm: str,
    pool: Sequence[CandidateChunk],
    score_map: Mapping[str, float],
    budget: ContextBudget,
    gold: frozenset[str],
) -> Recomputed:
    """The admission every arm of Items 11/12/13 goes through (D6)."""
    trace = greedy_admit(
        selector=arm,
        candidates=pool,
        budget=budget,
        score_fn=lookup_score_fn(score_map, budget),
    )
    return (
        gold_recall(gold, trace.selected_chunk_ids),
        trace.total_tokens,
        len(trace.selected_chunk_ids),
    )


def _same(recorded: RecordedRow, recomputed: Recomputed) -> bool:
    try:
        # repr() round-trips a float exactly, so == is a bit-for-bit comparison.
        return (
            float(recorded[0]) == recomputed[0]
            and int(recorded[1]) == recomputed[1]
            and int(recorded[2]) == recomputed[2]
        )
    except ValueError:
        return False


def compare_group(
    group: str,
    budget_tokens: int,
    recorded: Mapping[str, RecordedRow],
    recomputed: Mapping[str, Recomputed],
    *,
    duplicates: int,
    recorded_identity: object,
    identity: Mapping[str, object],
) -> dict[str, object]:
    examples: list[dict[str, object]] = []
    divergent = 0
    for question_id in sorted(set(recorded) | set(recomputed)):
        old, new = recorded.get(question_id), recomputed.get(question_id)
        if old is not None and new is not None and _same(old, new):
            continue
        divergent += 1
        if len(examples) < MAX_EXAMPLES:
            examples.append(
                {
                    "question_id": question_id,
                    "recorded": None if old is None else dict(zip(COMPARED_FIELDS, old)),
                    "recomputed": None if new is None else dict(zip(COMPARED_FIELDS, new)),
                }
            )
    # JSON round trip: the manifests stored the identity through json.dump.
    identity_matches = json.loads(json.dumps(identity)) == recorded_identity
    return {
        "group": group,
        "budget_tokens": budget_tokens,
        "n_compared": len(set(recorded) & set(recomputed)),
        "n_recorded": len(recorded),
        "n_recomputed": len(recomputed),
        "n_divergent": divergent,
        "n_missing_in_curve": len(set(recomputed) - set(recorded)),
        "n_unexpected_in_curve": len(set(recorded) - set(recomputed)),
        "n_duplicated_in_curve": duplicates,
        "identity_matches_manifest": identity_matches,
        "examples": examples,
        "pass": divergent == 0 and duplicates == 0 and identity_matches,
    }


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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--cache-manifest", default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--item11-curve", default=DEFAULT_ITEM11_CURVE)
    parser.add_argument("--item11-manifest", default=DEFAULT_ITEM11_MANIFEST)
    parser.add_argument("--item12-curve", default=DEFAULT_ITEM12_CURVE)
    parser.add_argument("--item12-manifest", default=DEFAULT_ITEM12_MANIFEST)
    parser.add_argument("--reranker-scores", default=DEFAULT_RERANKER_SCORES)
    parser.add_argument("--out", default=DEFAULT_OUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    environment = snapshot_environment_at_start()
    started = time.time()
    args = parse_args(argv)

    inputs, item11_manifest, item12_manifest = verify_inputs(args)
    item11_identities = _recorded(item11_manifest, "arm_identities")
    item12_identities = _recorded(item12_manifest, "gbm_fits")
    if not isinstance(item11_identities, Mapping) or not isinstance(
        item12_identities, Mapping
    ):
        raise SystemExit("refusing gate 6: a run manifest records no model identities")

    print("loading cached pools (train + test)...", file=sys.stderr, flush=True)
    pools = load_pools(Path(args.cache), splits=[TRAINING_SPLIT, EVALUATION_SPLIT])
    train = tuple(pool for pool in pools if pool.split == TRAINING_SPLIT)
    test = tuple(pool for pool in pools if pool.split == EVALUATION_SPLIT)
    del pools
    if len(train) != FULL_TRAIN_N:
        raise SystemExit(
            f"refusing gate 6: {len(train)} train questions; gbm_n n={FULL_TRAIN_N} "
            "is the whole frozen train split (D3/D10)"
        )

    item11_groups = {
        cell_key(cell, budget): (cell, budget) for budget in ALL_BUDGETS for cell in ITEM11_CELLS
    }
    print("streaming the Item-11 curve...", file=sys.stderr, flush=True)
    recorded11, duplicates11 = read_recorded(
        Path(args.item11_curve),
        ITEM11_CURVE_COLUMNS,
        lambda row: row["cell_id"] if row["cell_id"] in item11_groups else None,
    )
    recorded12, duplicates12 = read_recorded(
        Path(args.item12_curve),
        ITEM12_CURVE_COLUMNS,
        lambda row: (
            f"{SUPERVISED_ARM}:budget={row['budget_tokens']}"
            if row["arm"] == SUPERVISED_ARM
            else None
        ),
    )
    scores = read_reranker_scores(Path(args.reranker_scores), (*train, *test))

    groups: list[dict[str, object]] = []
    for budget_tokens in ALL_BUDGETS:
        budget = ContextBudget(max_tokens=budget_tokens)
        print(f"budget {budget_tokens}: re-fitting...", file=sys.stderr, flush=True)
        train_view, test_view = BudgetView(train, budget), BudgetView(test, budget)
        for cell in ITEM11_CELLS:
            key = cell_key(cell, budget_tokens)
            assert cell.n is not None and cell.seed is not None
            scorer, identity = fit_item11_scorer(cell.arm, cell.n, cell.seed, train_view)
            maps = predict_score_maps(scorer, test_view)
            recomputed = {
                question_id: select(cell.arm, pool, score_map, budget, gold)
                for question_id, pool, score_map, gold in zip(
                    test_view.question_ids, test_view.pools, maps, test_view.gold
                )
            }
            groups.append(
                compare_group(
                    key,
                    budget_tokens,
                    recorded11.get(key, {}),
                    recomputed,
                    duplicates=duplicates11.get(key, 0),
                    recorded_identity=item11_identities.get(key),
                    identity=identity,
                )
            )
        del train_view, test_view

        gbm, identity = fit_item12_gbm(train, scores, budget)
        recomputed = {}
        for cached in test:
            pool = attach_cross_encoder_scores(cached, budget, scores[cached.question_id])
            score_map = gbm.score_chunks(pool, budget, question=cached.question)
            recomputed[cached.question_id] = select(
                SUPERVISED_ARM, pool, score_map, budget, cached.gold_chunk_ids
            )
        key = f"{SUPERVISED_ARM}:budget={budget_tokens}"
        groups.append(
            compare_group(
                key,
                budget_tokens,
                recorded12.get(key, {}),
                recomputed,
                duplicates=duplicates12.get(key, 0),
                recorded_identity=item12_identities.get(str(budget_tokens)),
                identity=identity,
            )
        )

    passed = all(bool(group["pass"]) for group in groups)
    payload = {
        "gate": "item 13 - gate 6: deterministic re-fit reproduces the HotpotQA curves",
        "preregistration": "docs/preregistro/item13_transferencia_musique.md section 3.4",
        "analysis_plan": "docs/reviews/stats_item13_plano_pre_run_2026-09-23.md section 13",
        "PASS": passed,
        "environment_at_start": environment,
        "script_sha256": sha256_file_eol_normalized(Path(__file__)),
        "inputs": inputs,
        "census": {"train_questions": len(train), "test_questions": len(test)},
        "comparison_key": ["question_id", "budget_tokens"],
        "compared_fields": list(COMPARED_FIELDS),
        "totals": {
            "groups": len(groups),
            "groups_passed": sum(bool(group["pass"]) for group in groups),
            "rows_compared": sum(int(group["n_compared"]) for group in groups),
            "rows_divergent": sum(int(group["n_divergent"]) for group in groups),
        },
        "groups": groups,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    _write_json_atomic(payload, Path(args.out))
    print(
        json.dumps({"PASS": passed, **payload["totals"], "out": str(args.out)}, indent=2)
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
