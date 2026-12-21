"""D1/D4/D9: frozen estimators, no tuning, and the floor that is not a model.

The supervised arms of item 11 are only an honest comparison if they were never
tuned: a hyperparameter search on the supervised side and none on the fuzzy side
would answer a different question from the pre-registered one. So what is pinned
here is not accuracy, it is ABSTINENCE -

D4  ``max_iter=1000`` and ``max_depth=3`` are the declared values, everything
    else is the library default, the features are NOT scaled, the class
    imbalance is NOT rebalanced, and no module under ``models/`` contains a
    hyperparameter search at all;
D1  ``n = 0`` is the pool-order FLOOR, distinct from top-k, and it refuses to be
    fitted - P1 ("with n = 0 nothing beats top-k") is only falsifiable if the
    floor is a different object from top-k;
D9  the ten-column vector is budget-specific, which is the whole reason one
    model is fitted per budget.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import sklearn

from conftest import ten_feature_record
from fuzzy_context.experiments.scoring import lookup_score_fn, relevance_scores
from fuzzy_context.models import (
    GbmChunkScorer,
    LogisticChunkScorer,
    UntrainedConstantScorer,
)
from fuzzy_context.models.features import (
    FEATURE_NAMES,
    STATIC_FEATURE_NAMES,
    feature_matrix,
    pool_at_budget,
)
from fuzzy_context.models.supervised import (
    GBM_MAX_DEPTH,
    LOGISTIC_MAX_ITER,
    UNTRAINED_SCORE,
)
from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors._common import greedy_admit

BUDGET = ContextBudget(max_tokens=256)
QUESTION = "who named the alpha particle emitted in decay"

# Anything that would mean a hyperparameter was CHOSEN by looking at data.
TUNING_WORDS = re.compile(
    r"GridSearch|RandomizedSearch|HalvingGrid|HalvingRandom|BayesSearch|optuna|hyperopt"
    r"|cross_val|cross_validate|param_grid|param_distributions|best_params_"
    r"|StandardScaler|MinMaxScaler|RobustScaler|class_weight",
    re.IGNORECASE,
)
MODEL_SOURCES = sorted(Path("src/fuzzy_context/models").glob("*.py"))


@lru_cache(maxsize=None)
def training_data(n_questions: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """A real ten-column matrix with both classes, built offline (cached)."""
    rows: list[list[float]] = []
    labels: list[int] = []
    for index in range(n_questions):
        gold = ("Alpha Particle", "Ernest Rutherford") if index % 2 else ("Beta Decay",)
        record = ten_feature_record(row_id=f"t{index}", split="train", gold_titles=gold)
        rows.extend(
            [chunk.feature(name) for name in FEATURE_NAMES] for chunk in record.pool
        )
        labels.extend(int(record.is_gold(chunk.chunk_id)) for chunk in record.pool)
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int)


# ---------------------------------------------------------------------------
# D4. The frozen specification
# ---------------------------------------------------------------------------


def test_the_declared_hyperparameters_are_the_preregistered_ones() -> None:
    """D4: these two numbers were written down before any model was fitted."""
    assert LOGISTIC_MAX_ITER == 1000
    assert GBM_MAX_DEPTH == 3


def test_the_logistic_arm_changes_only_the_convergence_cap() -> None:
    """D4: max_iter is not performance tuning, it is convergence; nothing else moves."""
    params = LogisticChunkScorer(seed=11).estimator.get_params(deep=False)
    from sklearn.linear_model import LogisticRegression

    defaults = LogisticRegression().get_params(deep=False)
    moved = {k: params[k] for k in params if params[k] != defaults[k]}
    assert moved == {"max_iter": 1000, "random_state": 11}
    assert params["class_weight"] is None  # D4: the imbalance stays as it is


def test_the_gbm_arm_changes_only_the_depth() -> None:
    """D4: 'shallow boosting' read literally, everything else left alone."""
    params = GbmChunkScorer(seed=12).estimator.get_params(deep=False)
    from sklearn.ensemble import HistGradientBoostingClassifier

    defaults = HistGradientBoostingClassifier().get_params(deep=False)
    moved = {k: params[k] for k in params if params[k] != defaults[k]}
    assert moved == {"max_depth": 3, "random_state": 12}
    assert params["class_weight"] is None


@pytest.mark.parametrize(
    "scorer, frozen",
    [
        (LogisticChunkScorer(seed=11), {"max_iter": LOGISTIC_MAX_ITER}),
        (GbmChunkScorer(seed=11), {"max_depth": GBM_MAX_DEPTH}),
    ],
    ids=["logistic", "gbm"],
)
def test_identity_reports_the_hyperparameters_next_to_the_library_version(
    scorer: object, frozen: dict[str, int]
) -> None:
    """D4: a frozen hyperparameter is only frozen if the manifest can prove it."""
    identity = scorer.identity()
    assert identity["sklearn_version"] == sklearn.__version__
    assert identity["features"] == list(FEATURE_NAMES)
    assert identity["estimator"] == type(scorer.estimator).__name__
    assert identity["name"] == scorer.name
    hyperparameters = identity["hyperparameters"]
    assert hyperparameters["random_state"] == 11
    # The declared value is reported verbatim, next to the library that read it.
    # (``max_iter`` means boosting rounds on the GBM and Newton steps on the
    # logistic: the frozen value is per arm, which is why the table is per arm.)
    for name, value in frozen.items():
        assert hyperparameters[name] == value


@pytest.mark.parametrize("path", MODEL_SOURCES, ids=lambda p: p.name)
def test_no_model_module_contains_a_hyperparameter_search(path: Path) -> None:
    """D4: the pre-registration forbids a search; this is the search never existing."""
    source = path.read_text(encoding="utf-8")
    # Comments explaining the decision are allowed; code is not.
    code = "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith("#")
    )
    found = TUNING_WORDS.findall(code)
    assert not found, f"{path.name} mentions {found}"


def test_the_runner_and_the_design_contain_no_search_either() -> None:
    """D4: a search hidden in the script would be a search all the same."""
    for path in (
        Path("scripts/run_data_efficiency.py"),
        Path("src/fuzzy_context/experiments/data_efficiency.py"),
    ):
        code = "\n".join(
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        )
        assert not TUNING_WORDS.findall(code), path


# ---------------------------------------------------------------------------
# D1. The floor is not a model
# ---------------------------------------------------------------------------


def test_the_pool_order_floor_refuses_to_be_fitted() -> None:
    """D1: n = 0 means NO model was fitted, not 'a model fitted on nothing'."""
    X, y = training_data(2)
    with pytest.raises(ValueError, match="never be fitted"):
        UntrainedConstantScorer().fit(X, y)


def test_the_floor_scores_every_chunk_identically() -> None:
    """D1: equal scores push the tie-break into greedy_admit's pool order."""
    record = ten_feature_record(row_id="a", split="test")
    scores = UntrainedConstantScorer().score_chunks(record.pool, BUDGET, question=QUESTION)
    assert set(scores) == {chunk.chunk_id for chunk in record.pool}
    assert set(scores.values()) == {UNTRAINED_SCORE}
    assert UntrainedConstantScorer().score_chunks((), BUDGET, question=QUESTION) == {}


def test_the_floor_identity_says_it_was_never_fitted() -> None:
    """D1: the manifest must never present the floor as 'the model with n = 0'."""
    identity = UntrainedConstantScorer().identity()
    assert identity["name"] == "pool_order_floor"
    assert identity["fitted"] is False


def test_the_floor_admits_the_pool_in_order_and_differs_from_topk() -> None:
    """D1: P1 is only falsifiable if the floor is a DIFFERENT arm from top-k."""
    pool = tuple(
        CandidateChunk(
            chunk_id=f"c{index}",
            text=f"paragraph {index}",
            token_count=tokens,
            features={"relevance": relevance, "redundancy": 0.1},
            question_id="hotpotqa:q1",
            dataset_id="hotpotqa",
        )
        # Pool order is the REVERSE of relevance order, so the two arms must split.
        for index, (relevance, tokens) in enumerate(
            ((0.1, 40), (0.5, 40), (0.9, 40))
        )
    )
    budget = ContextBudget(max_tokens=80)
    floor_scores = UntrainedConstantScorer().score_chunks(pool, budget, question=QUESTION)

    floor = greedy_admit(
        selector="logistic_n",
        candidates=pool,
        budget=budget,
        score_fn=lookup_score_fn(floor_scores, budget),
    )
    topk = greedy_admit(
        selector="topk_relevance",
        candidates=pool,
        budget=budget,
        score_fn=lookup_score_fn(relevance_scores(pool), budget),
    )
    assert floor.selected_chunk_ids == ("c0", "c1")
    assert topk.selected_chunk_ids == ("c1", "c2")


# ---------------------------------------------------------------------------
# Fitting: what a supervised arm refuses
# ---------------------------------------------------------------------------


def test_a_fitted_logistic_scores_every_chunk_of_a_pool_in_the_unit_interval() -> None:
    """The score feeds greedy_admit, which rejects anything outside [0, 1]."""
    X, y = training_data(10)
    scorer = LogisticChunkScorer(seed=11).fit(X, y)
    record = ten_feature_record(row_id="eval", split="test")
    scores = scorer.score_chunks(record.pool, BUDGET, question=record.question)

    assert set(scores) == {chunk.chunk_id for chunk in record.pool}
    assert all(0.0 <= value <= 1.0 for value in scores.values())
    assert scorer.score_chunks((), BUDGET, question=record.question) == {}


def test_two_fits_with_the_same_seed_and_data_give_the_same_scores() -> None:
    """Determinism: a re-run of a cell must reproduce the number, not approach it."""
    X, y = training_data(10)
    record = ten_feature_record(row_id="eval", split="test")
    first = LogisticChunkScorer(seed=11).fit(X, y).score_chunks(
        record.pool, BUDGET, question=record.question
    )
    second = LogisticChunkScorer(seed=11).fit(X, y).score_chunks(
        record.pool, BUDGET, question=record.question
    )
    assert first == second


def test_the_gbm_arm_fits_and_scores_the_same_ten_columns() -> None:
    """The second supervised arm must read the identical vector (P5 depends on it)."""
    X, y = training_data(10)
    scorer = GbmChunkScorer(seed=11).fit(X, y)
    record = ten_feature_record(row_id="eval", split="test")
    scores = scorer.score_chunks(record.pool, BUDGET, question=record.question)
    assert all(0.0 <= value <= 1.0 for value in scores.values())
    assert scorer.identity()["features"] == list(FEATURE_NAMES)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda X, y: (X[:, :5], y), "ten-feature matrix"),
        (lambda X, y: (X[:0], y[:0]), "ten-feature matrix"),
        (lambda X, y: (X[0], y), "ten-feature matrix"),
        (lambda X, y: (X, y[:-1]), "aligned binary labels"),
        (lambda X, y: (X, np.zeros_like(y)), "aligned binary labels"),
        (lambda X, y: (X + 2.0, y), "finite and in"),
        (lambda X, y: (X * np.nan, y), "finite and in"),
    ],
    ids=[
        "five_columns",
        "empty_matrix",
        "one_dimensional",
        "labels_misaligned",
        "only_one_class",
        "features_out_of_range",
        "features_not_finite",
    ],
)
def test_fitting_refuses_a_training_set_that_is_not_the_declared_one(
    mutate, message: str
) -> None:
    """A silently accepted bad matrix would publish a curve fitted on garbage."""
    X, y = training_data(4)
    bad_X, bad_y = mutate(X, y)
    with pytest.raises(ValueError, match=message):
        LogisticChunkScorer(seed=11).fit(bad_X, bad_y)


# ---------------------------------------------------------------------------
# D9. The inference vector is budget-specific
# ---------------------------------------------------------------------------


def test_the_feature_matrix_moves_with_the_budget_in_exactly_one_column() -> None:
    """D9: why one model is fitted per budget instead of one for all four."""
    record = ten_feature_record(row_id="a", split="test")
    tight = feature_matrix(record.pool, ContextBudget(256), question=record.question)
    loose = feature_matrix(record.pool, ContextBudget(1024), question=record.question)

    assert tight.shape == (len(record.pool), 10)
    differing = {
        FEATURE_NAMES[column]
        for column in range(tight.shape[1])
        if not np.array_equal(tight[:, column], loose[:, column])
    }
    assert differing == {"token_cost"}


def test_projecting_a_pool_keeps_identity_and_the_nine_static_features() -> None:
    """D7: the projection recomputes cost and touches nothing else."""
    record = ten_feature_record(row_id="a", split="test")
    projected = pool_at_budget(record.pool, ContextBudget(512), question=record.question)

    assert [c.chunk_id for c in projected] == [c.chunk_id for c in record.pool]
    assert [c.token_count for c in projected] == [c.token_count for c in record.pool]
    for name in STATIC_FEATURE_NAMES:
        assert [c.feature(name) for c in projected] == [
            c.feature(name) for c in record.pool
        ]
    assert set(projected[0].features) == set(FEATURE_NAMES)


def test_projecting_an_empty_pool_is_empty_and_a_zero_budget_raises() -> None:
    """Edges: no candidates is not an error; a zero budget is."""
    record = ten_feature_record(row_id="a", split="test")
    assert pool_at_budget((), ContextBudget(256), question=QUESTION) == ()
    assert feature_matrix((), ContextBudget(256), question=QUESTION).shape == (0, 10)
    with pytest.raises(ValueError, match="positive token budget"):
        pool_at_budget(record.pool, ContextBudget(0), question=record.question)
