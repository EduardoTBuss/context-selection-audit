"""M4/M5 of Item 13: the models are fitted in ONE place, and moving them changed nothing.

The golden below is a FROZEN COPY of the code as it stood in the runners
before the extraction (commit 7126c32: ``scripts/run_data_efficiency.py``
``BudgetView`` + the supervised branch of ``static_scores_for_cell``, and
``scripts/run_item12_reranker.py`` ``_attach_scores`` / ``_fit_supervised``).
Do not "fix" it: its only job is to be what produced the published curves.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import synthetic_cache
from fuzzy_context.experiments.budget_view import BudgetView
from fuzzy_context.experiments.data_efficiency import training_sample
from fuzzy_context.experiments.feature_cache import CachedPool, load_pools
from fuzzy_context.experiments.transfer_models import (
    attach_cross_encoder_scores,
    fit_item11_scorer,
    fit_item12_gbm,
    predict_score_maps,
    scorer_for,
)
from fuzzy_context.models.features import FEATURE_NAMES
from fuzzy_context.models.reranker import Item12GbmChunkScorer, item12_feature_matrix
from fuzzy_context.models.supervised import GbmChunkScorer, LogisticChunkScorer
from fuzzy_context.schemas import CandidateChunk, ContextBudget

REPOSITORY = Path(__file__).resolve().parents[1]
BUDGETS = (256, 512, 1024, 2048)


# ---------------------------------------------------------------------------
# Frozen golden: the pre-extraction code, verbatim modulo names
# ---------------------------------------------------------------------------


class _FrozenBudgetView:
    def __init__(self, pools: Sequence[CachedPool], budget: ContextBudget) -> None:
        self.budget = budget
        self.question_ids: list[str] = []
        self.pools: list[tuple[CandidateChunk, ...]] = []
        self.gold: list[frozenset[str]] = []
        rows: list[list[float]] = []
        self.slices: list[tuple[int, int]] = []
        for cached in pools:
            pool = cached.pool_at(budget)
            start = len(rows)
            rows.extend([chunk.feature(name) for name in FEATURE_NAMES] for chunk in pool)
            self.slices.append((start, len(rows)))
            self.question_ids.append(cached.question_id)
            self.pools.append(pool)
            self.gold.append(cached.gold_chunk_ids)
        self.matrix = np.asarray(rows, dtype=float).reshape((-1, len(FEATURE_NAMES)))

    def labels(self) -> np.ndarray:
        out = np.zeros(len(self.matrix), dtype=int)
        for (start, stop), pool, gold in zip(self.slices, self.pools, self.gold):
            for offset, chunk in enumerate(pool):
                out[start + offset] = int(chunk.chunk_id in gold)
        return out

    def subset(self, question_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        wanted = set(question_ids)
        labels = self.labels()
        keep: list[int] = []
        for (start, stop), question_id in zip(self.slices, self.question_ids):
            if question_id in wanted:
                keep.extend(range(start, stop))
        index = np.asarray(keep, dtype=int)
        return self.matrix[index], labels[index]


def _frozen_scorer_for(arm: str, seed: int | None):
    if arm == "logistic_n":
        return LogisticChunkScorer(seed=seed)
    if arm == "gbm_n":
        return GbmChunkScorer(seed=seed)
    raise ValueError(f"{arm!r} is not a supervised arm")


def _frozen_item11(arm: str, n: int, seed: int, view, train_view):
    sample = training_sample(train_view.question_ids, n, seed)
    X, y = train_view.subset(sample)
    scorer = _frozen_scorer_for(arm, seed)
    scorer.fit(X, y)

    probabilities = scorer.estimator.predict_proba(view.matrix)[
        :, list(scorer.estimator.classes_).index(1)
    ]
    maps = [
        {chunk.chunk_id: float(probabilities[start + offset]) for offset, chunk in enumerate(pool)}
        for (start, _), pool in zip(view.slices, view.pools)
    ]
    identity = scorer.identity()
    identity.update(
        {
            "labels_consumed_questions": n,
            "labels_consumed_paragraphs": int(len(y)),
            "positive_rate_in_training": float(y.mean()),
            "sample_seed": seed,
        }
    )
    if arm == "gbm_n":
        identity.update(
            {
                "n_training_paragraphs": int(len(y)),
                "early_stopping_auto_threshold_crossed": bool(len(y) > 10_000),
                "do_early_stopping_": bool(
                    getattr(scorer.estimator, "do_early_stopping_", False)
                ),
                "n_iter_": int(scorer.estimator.n_iter_),
                "validation_fraction": scorer.estimator.validation_fraction,
            }
        )
    return maps, identity


def _frozen_attach_scores(
    pool: CachedPool, budget: ContextBudget, scores: Mapping[str, float]
) -> tuple[CandidateChunk, ...]:
    if set(scores) != set(pool.chunk_ids):
        missing = sorted(set(pool.chunk_ids) - set(scores))
        extra = sorted(set(scores) - set(pool.chunk_ids))
        raise ValueError(
            f"reranker score mapping is not bijective for {pool.question_id!r}; "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )
    return tuple(
        replace(
            chunk,
            features={**dict(chunk.features), "cross_encoder": float(scores[chunk.chunk_id])},
        )
        for chunk in pool.pool_at(budget)
    )


def _frozen_fit_supervised(train_pools, score_values, budget):
    matrices: list[np.ndarray] = []
    labels: list[int] = []
    for cached in train_pools:
        pool = _frozen_attach_scores(cached, budget, score_values[cached.question_id])
        matrices.append(item12_feature_matrix(pool, budget, question=cached.question))
        labels.extend(int(chunk.chunk_id in cached.gold_chunk_ids) for chunk in pool)
    X = np.vstack(matrices)
    y = np.asarray(labels, dtype=int)
    scorer = Item12GbmChunkScorer(seed=11).fit(X, y)
    identity = scorer.identity()
    identity.update(
        {
            "budget_tokens": budget.max_tokens,
            "labels_consumed_questions": len(train_pools),
            "labels_consumed_paragraphs": int(len(y)),
            "positive_labels": int(y.sum()),
            "positive_rate_in_training": float(y.mean()),
            "dev_questions_consumed": 0,
            "n_training_paragraphs": int(len(y)),
            "early_stopping_auto_threshold_crossed": bool(len(y) > 10_000),
            "do_early_stopping_": bool(
                getattr(scorer.estimator, "do_early_stopping_", False)
            ),
            "n_iter_": int(scorer.estimator.n_iter_),
            "validation_fraction": scorer.estimator.validation_fraction,
        }
    )
    return scorer, identity


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pools(tmp_path_factory) -> tuple[tuple[CachedPool, ...], tuple[CachedPool, ...]]:
    path = synthetic_cache(
        tmp_path_factory.mktemp("item13_models") / "cache.csv", n_train=16, n_test=6
    )
    return (
        load_pools(path, splits=["train"]),
        load_pools(path, splits=["test"]),
    )


def _fake_cross_encoder(pools: Sequence[CachedPool]) -> dict[str, dict[str, float]]:
    """A deterministic stand-in for the frozen reranker scores, in [0, 1]."""
    values: dict[str, dict[str, float]] = {}
    for pool in pools:
        values[pool.question_id] = {
            chunk_id: int(hashlib.sha256(chunk_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            for chunk_id in pool.chunk_ids
        }
    return values


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True)


# ---------------------------------------------------------------------------
# M4: BudgetView
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget_tokens", [256, 2048])
def test_budget_view_is_the_frozen_budget_view(pools, budget_tokens: int) -> None:
    train, _test = pools
    budget = ContextBudget(max_tokens=budget_tokens)
    new, old = BudgetView(train, budget), _FrozenBudgetView(train, budget)
    assert np.array_equal(new.matrix, old.matrix)
    assert np.array_equal(new.labels(), old.labels())
    assert new.slices == old.slices and new.question_ids == old.question_ids
    assert new.gold == old.gold
    sample = training_sample(new.question_ids, 10, 13)
    for a, b in zip(new.subset(sample), old.subset(sample)):
        assert np.array_equal(a, b)


def test_there_is_exactly_one_budget_view() -> None:
    """FONTE ÚNICA: the Item-11 runner re-exports, it does not redefine."""
    import scripts.run_data_efficiency as runner

    assert runner.BudgetView is BudgetView
    assert runner.scorer_for is scorer_for
    definitions = [
        path.relative_to(REPOSITORY).as_posix()
        for root in ("src", "scripts")
        for path in (REPOSITORY / root).rglob("*.py")
        if "class BudgetView" in path.read_text(encoding="utf-8")
    ]
    assert definitions == ["src/fuzzy_context/experiments/budget_view.py"]


def test_the_runners_no_longer_fit_models_themselves() -> None:
    """FONTE ÚNICA: estimator construction and .fit live in transfer_models only."""
    for relative in ("scripts/run_data_efficiency.py", "scripts/run_item12_reranker.py"):
        source = (REPOSITORY / relative).read_text(encoding="utf-8")
        assert ".fit(" not in source, relative
        assert "predict_proba" not in source, relative
        assert "def _fit_supervised" not in source and "def _attach_scores" not in source


# ---------------------------------------------------------------------------
# M5: Item 11
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["logistic_n", "gbm_n"])
@pytest.mark.parametrize("seed", [11, 12, 15])
def test_item11_fit_equals_the_frozen_path(pools, arm: str, seed: int) -> None:
    train, test = pools
    for budget_tokens in (256, 1024):
        budget = ContextBudget(max_tokens=budget_tokens)
        train_view, test_view = BudgetView(train, budget), BudgetView(test, budget)
        old_maps, old_identity = _frozen_item11(arm, 10, seed, test_view, train_view)
        scorer, identity = fit_item11_scorer(arm, 10, seed, train_view)
        maps = predict_score_maps(scorer, test_view)
        # Exact float equality, not allclose: the gate compares selections bit for bit.
        assert maps == old_maps
        assert _json(identity) == _json(old_identity)


@pytest.mark.parametrize("arm", ["logistic_n", "gbm_n"])
def test_item11_refit_twice_predicts_identically(pools, arm: str) -> None:
    train, test = pools
    budget = ContextBudget(max_tokens=512)
    train_view, test_view = BudgetView(train, budget), BudgetView(test, budget)
    first, first_id = fit_item11_scorer(arm, 10, 14, train_view)
    second, second_id = fit_item11_scorer(arm, 10, 14, BudgetView(train, budget))
    assert predict_score_maps(first, test_view) == predict_score_maps(second, test_view)
    assert _json(first_id) == _json(second_id)


def test_item11_refuses_a_non_supervised_arm(pools) -> None:
    train, _test = pools
    view = BudgetView(train, ContextBudget(max_tokens=256))
    with pytest.raises(ValueError, match="not a supervised arm"):
        fit_item11_scorer("topk_relevance", 10, 11, view)


# ---------------------------------------------------------------------------
# M5: Item 12
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget_tokens", BUDGETS)
def test_item12_fit_equals_the_frozen_path(pools, budget_tokens: int) -> None:
    train, test = pools
    scores = _fake_cross_encoder((*train, *test))
    budget = ContextBudget(max_tokens=budget_tokens)
    old_scorer, old_identity = _frozen_fit_supervised(train, scores, budget)
    scorer, identity = fit_item12_gbm(train, scores, budget)
    assert _json(identity) == _json(old_identity)
    for cached in test:
        old_pool = _frozen_attach_scores(cached, budget, scores[cached.question_id])
        pool = attach_cross_encoder_scores(cached, budget, scores[cached.question_id])
        assert pool == old_pool
        assert scorer.score_chunks(pool, budget, question=cached.question) == (
            old_scorer.score_chunks(old_pool, budget, question=cached.question)
        )


def test_item12_refit_twice_predicts_identically(pools) -> None:
    train, test = pools
    scores = _fake_cross_encoder((*train, *test))
    budget = ContextBudget(max_tokens=1024)
    first, first_id = fit_item12_gbm(train, scores, budget)
    second, second_id = fit_item12_gbm(train, scores, budget)
    assert _json(first_id) == _json(second_id)
    for cached in test:
        pool = attach_cross_encoder_scores(cached, budget, scores[cached.question_id])
        assert first.score_chunks(pool, budget, question=cached.question) == (
            second.score_chunks(pool, budget, question=cached.question)
        )


def test_attach_refuses_a_non_bijective_score_map_and_carries_no_gold(pools) -> None:
    train, _test = pools
    cached = train[0]
    budget = ContextBudget(max_tokens=512)
    scores = _fake_cross_encoder([cached])[cached.question_id]
    pool = attach_cross_encoder_scores(cached, budget, scores)
    for chunk in pool:
        assert set(chunk.features) == {*FEATURE_NAMES, "cross_encoder"}
    missing = dict(scores)
    missing.pop(cached.chunk_ids[0])
    with pytest.raises(ValueError, match="not bijective"):
        attach_cross_encoder_scores(cached, budget, missing)
    with pytest.raises(ValueError, match="not bijective"):
        attach_cross_encoder_scores(cached, budget, {**scores, "intruder#99": 0.5})
