"""The frozen item-11 grid: nested sampling (D2/D3) and the single cells (D10).

The design lives in ``experiments.data_efficiency`` precisely so it can be
pinned offline, in milliseconds, without fitting anything. What is pinned here
is not "the code works", it is "the code still runs the experiment that was
pre-registered on 2026-09-19":

  D2  the sampling unit is the QUESTION and the samples are NESTED per seed;
  D3  the seeds are (11, 12, 13, 14, 15) and n = 1488 is the whole train split;
  D10 n = 0 and n = 1488 are ONE cell each, for opposite reasons, so the figure
      never shows a dispersion of exactly zero next to a real one.
"""

from __future__ import annotations

import random

import pytest

from fuzzy_context.experiments.data_efficiency import (
    ARMS,
    FLOOR_SEED,
    FULL_TRAIN_N,
    FULL_TRAIN_SEED,
    N_GRID,
    REFERENCE_ARMS,
    SEEDS,
    SUPERVISED_ARMS,
    Cell,
    cells,
    training_sample,
)

TRAIN_IDS = tuple(f"hotpotqa:q{i:05d}" for i in range(200))


# ---------------------------------------------------------------------------
# D3. The declared constants themselves
# ---------------------------------------------------------------------------


def test_the_preregistered_seeds_and_grid_are_the_ones_in_the_code() -> None:
    """D3: seeds and n-grid were written down before any model was fitted."""
    assert SEEDS == (11, 12, 13, 14, 15)
    assert N_GRID == (0, 10, 25, 50, 100, 250, 500, 1000, 1488)
    assert FULL_TRAIN_N == 1488
    assert REFERENCE_ARMS == ("topk_relevance", "fuzzy_20rules", "oracle_ceiling")
    assert SUPERVISED_ARMS == ("logistic_n", "gbm_n")
    assert ARMS == (*REFERENCE_ARMS, *SUPERVISED_ARMS)


# ---------------------------------------------------------------------------
# D2. Nested samples over whole questions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_every_sample_size_is_a_prefix_of_the_next_for_the_same_seed(seed: int) -> None:
    """D2: a learning curve over ONE annotation stream, not nine draws."""
    sizes = (0, 10, 25, 50, 100)
    samples = {n: training_sample(TRAIN_IDS, n, seed) for n in sizes}
    for smaller, larger in zip(sizes, sizes[1:]):
        assert samples[larger][: len(samples[smaller])] == samples[smaller]
        assert set(samples[smaller]) < set(samples[larger])


def test_a_sample_is_a_duplicate_free_subset_of_the_training_questions() -> None:
    """D2: the annotation budget buys whole questions, each one at most once."""
    sample = training_sample(TRAIN_IDS, 50, 11)
    assert len(sample) == 50
    assert len(set(sample)) == 50
    assert set(sample) <= set(TRAIN_IDS)


def test_different_seeds_give_different_samples() -> None:
    """D3: five seeds must be five draws, otherwise the dispersion is fake."""
    drawn = {seed: training_sample(TRAIN_IDS, 25, seed) for seed in SEEDS}
    assert len({tuple(sample) for sample in drawn.values()}) == len(SEEDS)
    # Not merely reordered: the SETS differ too.
    assert len({frozenset(sample) for sample in drawn.values()}) == len(SEEDS)


def test_the_input_order_of_the_training_ids_cannot_move_the_sample() -> None:
    """D2: sorting first keeps cache row order out of the sampling identity."""
    shuffled = list(TRAIN_IDS)
    random.Random(999).shuffle(shuffled)
    assert shuffled != list(TRAIN_IDS)

    for n in (10, 25, 100):
        assert training_sample(shuffled, n, 12) == training_sample(TRAIN_IDS, n, 12)
    assert training_sample(tuple(reversed(TRAIN_IDS)), 25, 12) == training_sample(
        TRAIN_IDS, 25, 12
    )


def test_sampling_is_reproducible_and_leaves_the_global_rng_untouched() -> None:
    """Determinism: a sample must not depend on whatever ran before it."""
    random.seed(4242)
    before = [random.random() for _ in range(3)]
    random.seed(4242)
    first = training_sample(TRAIN_IDS, 25, 13)
    after = [random.random() for _ in range(3)]
    assert after == before, "training_sample consumed the global random stream"
    assert first == training_sample(TRAIN_IDS, 25, 13)


def test_the_whole_split_is_a_permutation_and_the_empty_sample_is_empty() -> None:
    """D1/D3: n = 0 buys no labels; n = len(train) buys all of them."""
    assert training_sample(TRAIN_IDS, 0, 11) == ()
    everything = training_sample(TRAIN_IDS, len(TRAIN_IDS), 11)
    assert set(everything) == set(TRAIN_IDS)
    assert len(everything) == len(TRAIN_IDS)


@pytest.mark.parametrize(
    "n",
    [-1, 201, 1.0, "10", None, True, False],
    ids=["negative", "beyond_the_split", "float", "string", "none", "true", "false"],
)
def test_an_impossible_sample_size_raises_instead_of_silently_truncating(n: object) -> None:
    """A slice would silently return fewer questions than the curve claims."""
    with pytest.raises(ValueError, match="n must be an integer"):
        training_sample(TRAIN_IDS, n, 11)  # type: ignore[arg-type]


def test_duplicate_training_ids_raise_because_a_question_cannot_be_bought_twice() -> None:
    """D2: a duplicated question would inflate n without buying annotation."""
    with pytest.raises(ValueError, match="unique"):
        training_sample(("a", "b", "a"), 2, 11)


# ---------------------------------------------------------------------------
# D10. One cell for n = 0, one cell for n = 1488
# ---------------------------------------------------------------------------


def test_the_full_grid_is_seventy_seven_cells() -> None:
    """D10: 3 reference + 2 x (1 floor + 7 x 5 seeds + 1 full train) = 77."""
    plan = cells()
    assert len(plan) == 77
    assert len({cell.cell_id for cell in plan}) == 77


@pytest.mark.parametrize("arm", SUPERVISED_ARMS)
def test_the_floor_and_the_full_train_point_are_single_cells(arm: str) -> None:
    """D10: five identical cells would put a zero dispersion on the figure."""
    by_n: dict[int | None, list[Cell]] = {}
    for cell in cells(arms=(arm,)):
        by_n.setdefault(cell.n, []).append(cell)

    assert [c.seed for c in by_n[0]] == [FLOOR_SEED]
    assert [c.seed for c in by_n[FULL_TRAIN_N]] == [FULL_TRAIN_SEED]
    for n in N_GRID[1:-1]:
        assert sorted(c.seed for c in by_n[n]) == list(SEEDS), n
    assert set(by_n) == set(N_GRID)


def test_the_single_cells_keep_their_seed_even_when_other_seeds_are_requested() -> None:
    """D10: nothing in the floor or the full-train point consumes randomness."""
    plan = cells(arms=("logistic_n",), seeds=(13, 14))
    assert [c.seed for c in plan if c.n == 0] == [FLOOR_SEED]
    assert [c.seed for c in plan if c.n == FULL_TRAIN_N] == [FULL_TRAIN_SEED]
    assert sorted(c.seed for c in plan if c.n == 25) == [13, 14]


def test_each_reference_arm_is_one_cell_with_no_n_and_no_seed() -> None:
    """The label-free arms consume zero labels, so n and seed do not apply."""
    plan = [cell for cell in cells() if cell.arm in REFERENCE_ARMS]
    assert len(plan) == len(REFERENCE_ARMS)
    assert all(cell.n is None and cell.seed is None for cell in plan)
    assert [cell.arm for cell in plan] == list(REFERENCE_ARMS)


def test_the_cell_plan_is_deterministic_and_ordered_by_declared_arm() -> None:
    """A resumed run matches checkpoints by cell_id: the ids cannot drift."""
    assert cells() == cells()
    assert [cell.arm for cell in cells()][: len(REFERENCE_ARMS)] == list(REFERENCE_ARMS)
    # Requesting the arms in a different order does not reorder the plan.
    assert cells(arms=("gbm_n", "topk_relevance")) == cells(
        arms=("topk_relevance", "gbm_n")
    )


def test_a_cell_id_names_the_arm_the_sample_size_and_the_seed() -> None:
    """The checkpoint key is the cell_id; it has to identify the cell fully."""
    assert Cell("logistic_n", 25, 13).cell_id == "logistic_n:n=25:seed=13"
    assert Cell("oracle_ceiling", None, None).cell_id == "oracle_ceiling:n=None:seed=None"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arms": ()},
        {"arms": ("logistic_n", "logistic_n")},
        {"arms": ("anfis_n",)},
        {"seeds": ()},
        {"seeds": (11, 11)},
        {"seeds": (7,)},
        {"n_grid": ()},
        {"n_grid": (10, 10)},
        {"n_grid": (17,)},
    ],
    ids=[
        "no_arm",
        "repeated_arm",
        "unregistered_arm",
        "no_seed",
        "repeated_seed",
        "undeclared_seed",
        "no_n",
        "repeated_n",
        "undeclared_n",
    ],
)
def test_the_grid_refuses_anything_that_was_not_preregistered(kwargs: dict) -> None:
    """A smoke run may take a SUBSET; it may not invent a cell after the fact."""
    with pytest.raises(ValueError):
        cells(**kwargs)
