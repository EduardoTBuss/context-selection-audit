from __future__ import annotations

import numpy as np
import pytest

from conftest import make_record
from fuzzy_context.features import CROSS_ENCODER_SCORE_EXTRA, DENSE_SCORE_EXTRA
from fuzzy_context.models.features import FEATURE_NAMES
from fuzzy_context.models.reranker import (
    ITEM12_FEATURE_NAMES,
    Item12GbmChunkScorer,
    item12_feature_matrix,
)
from fuzzy_context.schemas import ContextBudget


def record():
    return make_record(
        feature_names=ITEM12_FEATURE_NAMES,
        extras={
            DENSE_SCORE_EXTRA: [0.1, 0.2, 0.3, 0.4, 0.5],
            CROSS_ENCODER_SCORE_EXTRA: [0.9, 0.2, 0.7, 0.1, 0.4],
        },
    )


def test_item11_vector_is_unchanged_and_item12_appends_one_column() -> None:
    assert len(FEATURE_NAMES) == 10
    assert ITEM12_FEATURE_NAMES == FEATURE_NAMES + ("cross_encoder",)
    matrix = item12_feature_matrix(record().pool, ContextBudget(512), question=record().question)
    assert matrix.shape == (5, 11)
    assert matrix[:, -1].tolist() == [0.9, 0.2, 0.7, 0.1, 0.4]


def test_only_token_cost_moves_between_budgets() -> None:
    value = record()
    tight = item12_feature_matrix(value.pool, ContextBudget(256), question=value.question)
    loose = item12_feature_matrix(value.pool, ContextBudget(1024), question=value.question)
    differing = {
        ITEM12_FEATURE_NAMES[i] for i in range(11)
        if not np.array_equal(tight[:, i], loose[:, i])
    }
    assert differing == {"token_cost"}


def test_item12_gbm_is_the_frozen_shallow_item11_winner() -> None:
    scorer = Item12GbmChunkScorer(seed=11)
    params = scorer.estimator.get_params(deep=False)
    assert params["max_depth"] == 3
    assert params["random_state"] == 11
    assert scorer.identity()["features"] == list(ITEM12_FEATURE_NAMES)
    with pytest.raises(ValueError, match="random_state=11"):
        Item12GbmChunkScorer(seed=12)


def test_fit_and_score_use_all_eleven_columns() -> None:
    value = record()
    X = item12_feature_matrix(value.pool, ContextBudget(512), question=value.question)
    y = np.asarray([1, 0, 1, 0, 0])
    scorer = Item12GbmChunkScorer().fit(X, y)
    scores = scorer.score_chunks(value.pool, ContextBudget(512), question=value.question)
    assert set(scores) == {chunk.chunk_id for chunk in value.pool}
    assert all(0.0 <= score <= 1.0 for score in scores.values())
