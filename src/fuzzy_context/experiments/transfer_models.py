"""The single place that fits the supervised models of Items 11, 12 and 13.

Item 13 (zero-shot transfer to MuSiQue) re-fits, deterministically, the models
Items 11 and 12 fitted on the HotpotQA ``train`` split: the runners of those
items never persisted a model (pre-registration Item 13, section 3.4). For the
re-fit to BE the model that produced the published curves, there must be one
fitting code path, not a copy. The logic below was MOVED out of
``scripts/run_data_efficiency.py`` (``static_scores_for_cell``) and
``scripts/run_item12_reranker.py`` (``_attach_scores`` / ``_fit_supervised``);
both runners now call it. Nothing was changed on the way: same sample, same
estimator, same row order, same identity dictionary.

Pure functions: no file is read or written here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from fuzzy_context.experiments.budget_view import BudgetView
from fuzzy_context.experiments.data_efficiency import training_sample
from fuzzy_context.experiments.feature_cache import CachedPool
from fuzzy_context.experiments.reranker import GBM_SEED
from fuzzy_context.models.reranker import Item12GbmChunkScorer, item12_feature_matrix
from fuzzy_context.models.supervised import GbmChunkScorer, LogisticChunkScorer
from fuzzy_context.schemas import CandidateChunk, ContextBudget

Item11Scorer = LogisticChunkScorer | GbmChunkScorer

# Above this many training paragraphs scikit-learn's ``early_stopping="auto"``
# switches on (and carves a seeded validation split out of the training set).
# Recorded in the identity so a reader can see which regime a fit ran in.
_EARLY_STOPPING_AUTO_THRESHOLD = 10_000


# ---------------------------------------------------------------------------
# Item 11: logistic_n / gbm_n over the ten-column vector
# ---------------------------------------------------------------------------


def scorer_for(arm: str, seed: int | None) -> Item11Scorer:
    """D1/D4: the fitted object of a supervised arm, or the floor."""
    if arm == "logistic_n":
        return LogisticChunkScorer(seed=seed)
    if arm == "gbm_n":
        return GbmChunkScorer(seed=seed)
    raise ValueError(f"{arm!r} is not a supervised arm")


def fit_item11_scorer(
    arm: str, n: int, seed: int, train_view: BudgetView
) -> tuple[Item11Scorer, dict[str, object]]:
    """Fit one Item-11 supervised cell on ``n`` train questions drawn by ``seed``.

    Returns the fitted scorer and its identity dictionary, key for key the one
    the Item-11 runner writes into ``manifest.json["arm_identities"]``.
    ``train_view`` must be the HotpotQA ``train`` split at the cell's budget.
    """
    sample = training_sample(train_view.question_ids, n, seed)
    X, y = train_view.subset(sample)
    scorer = scorer_for(arm, seed)
    scorer.fit(X, y)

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
                "early_stopping_auto_threshold_crossed": bool(
                    len(y) > _EARLY_STOPPING_AUTO_THRESHOLD
                ),
                "do_early_stopping_": bool(
                    getattr(scorer.estimator, "do_early_stopping_", False)
                ),
                "n_iter_": int(scorer.estimator.n_iter_),
                "validation_fraction": scorer.estimator.validation_fraction,
            }
        )
    return scorer, identity


def predict_score_maps(scorer: Item11Scorer, view: BudgetView) -> list[dict[str, float]]:
    """P(gold) per chunk, one ``{chunk_id: score}`` map per question of ``view``.

    One ``predict_proba`` over the whole stacked matrix, exactly as the Item-11
    runner did. Keep it that way: a per-question call would change the BLAS
    blocking of the logistic dot product and is not guaranteed to be
    bit-identical to the published run.
    """
    probabilities = scorer.estimator.predict_proba(view.matrix)[
        :, list(scorer.estimator.classes_).index(1)
    ]
    return [
        {chunk.chunk_id: float(probabilities[start + offset]) for offset, chunk in enumerate(pool)}
        for (start, _), pool in zip(view.slices, view.pools)
    ]


# ---------------------------------------------------------------------------
# Item 12: reranker_plus_supervised over the eleven-column vector
# ---------------------------------------------------------------------------


def attach_cross_encoder_scores(
    pool: CachedPool,
    budget: ContextBudget,
    scores: Mapping[str, float],
) -> tuple[CandidateChunk, ...]:
    """The pool at ``budget`` with the frozen cross-encoder probability attached.

    ``scores`` must be a bijection onto the pool's chunk IDs; anything else
    raises before any selector can invent a fallback.
    """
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


def fit_item12_gbm(
    train_pools: Sequence[CachedPool],
    score_values: Mapping[str, Mapping[str, float]],
    budget: ContextBudget,
) -> tuple[Item12GbmChunkScorer, dict[str, object]]:
    """Fit the Item-12 eleven-column GBM (seed 11) for ONE budget (D9).

    ``train_pools`` in cache order (it is the row order of X); ``score_values``
    maps question_id -> chunk_id -> cross-encoder probability. Returns the
    fitted scorer and the identity the Item-12 runner writes into
    ``manifest.json["gbm_fits"][budget]``.
    """
    matrices: list[np.ndarray] = []
    labels: list[int] = []
    for cached in train_pools:
        pool = attach_cross_encoder_scores(cached, budget, score_values[cached.question_id])
        matrices.append(item12_feature_matrix(pool, budget, question=cached.question))
        labels.extend(int(chunk.chunk_id in cached.gold_chunk_ids) for chunk in pool)
    X = np.vstack(matrices)
    y = np.asarray(labels, dtype=int)
    scorer = Item12GbmChunkScorer(seed=GBM_SEED).fit(X, y)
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
            "early_stopping_auto_threshold_crossed": bool(
                len(y) > _EARLY_STOPPING_AUTO_THRESHOLD
            ),
            "do_early_stopping_": bool(
                getattr(scorer.estimator, "do_early_stopping_", False)
            ),
            "n_iter_": int(scorer.estimator.n_iter_),
            "validation_fraction": scorer.estimator.validation_fraction,
        }
    )
    return scorer, identity


__all__ = [
    "Item11Scorer",
    "attach_cross_encoder_scores",
    "fit_item11_scorer",
    "fit_item12_gbm",
    "predict_score_maps",
    "scorer_for",
]
