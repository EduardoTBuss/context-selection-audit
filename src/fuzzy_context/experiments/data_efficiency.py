"""Frozen item-11 cell design; no dataset loading or model fitting here."""

from collections.abc import Sequence
from dataclasses import dataclass
import random

SEEDS = (11, 12, 13, 14, 15)
N_GRID = (0, 10, 25, 50, 100, 250, 500, 1000, 1488)
FULL_TRAIN_N = N_GRID[-1]
# D3 removes resampling, not sklearn's random_state. Fix it to the first D3 seed.
FULL_TRAIN_SEED = SEEDS[0]
# D10: the floor is deterministic, so it carries the first seed as a label
# only - nothing in it consumes randomness.
FLOOR_SEED = SEEDS[0]
REFERENCE_ARMS = ("topk_relevance", "fuzzy_20rules", "oracle_ceiling")
SUPERVISED_ARMS = ("logistic_n", "gbm_n")
ARMS = (*REFERENCE_ARMS, *SUPERVISED_ARMS)


@dataclass(frozen=True, slots=True)
class Cell:
    arm: str
    n: int | None
    seed: int | None

    @property
    def cell_id(self) -> str:
        return f"{self.arm}:n={self.n}:seed={self.seed}"


def training_sample(train_ids: Sequence[str], n: int, seed: int) -> tuple[str, ...]:
    """One permutation of sorted question IDs per seed; all sizes are prefixes.

    Sorting removes incidental cache row order from the sampling identity.
    Every paragraph of each returned question belongs to the annotation budget.
    """
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("training question IDs must be unique")
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= len(train_ids):
        raise ValueError("n must be an integer within the available training questions")
    ids = sorted(train_ids)
    random.Random(seed).shuffle(ids)
    return tuple(ids[:n])


def _seeds_for(n: int, seeds: Sequence[int]) -> tuple[int, ...]:
    """How many times a point of the curve has to be resampled, and why.

    Two of the nine values of ``N_GRID`` are NOT sampled, for opposite reasons,
    and collapsing them to a single cell is not an optimisation - reporting five
    identical cells as five draws would invent a dispersion of exactly zero and
    put it on a figure next to real dispersions.

    ``n = 0`` is the pool-order floor of D1: no model is fitted, so there is
    nothing for a seed to move. ``n = 1488`` is the whole frozen train split of
    D3: there is nothing left to draw from. Every ``n`` in between is drawn
    ``len(seeds)`` times, nested by seed as D2 requires.
    """
    if n == 0:
        return (FLOOR_SEED,)
    if n == FULL_TRAIN_N:
        return (FULL_TRAIN_SEED,)
    return tuple(sorted(seeds))


def cells(
    arms: Sequence[str] = ARMS, *, seeds: Sequence[int] = SEEDS,
    n_grid: Sequence[int] = N_GRID,
) -> tuple[Cell, ...]:
    """Subsets support bounded smoke runs without inventing new experimental arms."""
    for values, allowed, name in ((arms, ARMS, "arms"), (seeds, SEEDS, "seeds"), (n_grid, N_GRID, "n_grid")):
        if not values or len(set(values)) != len(values) or not set(values) <= set(allowed):
            raise ValueError(f"{name} must be a non-empty unique subset of {allowed}")
    result = []
    for arm in ARMS:
        if arm not in arms:
            continue
        if arm in REFERENCE_ARMS:
            result.append(Cell(arm, None, None))
            continue
        for n in N_GRID:
            if n not in n_grid:
                continue
            for seed in _seeds_for(n, seeds):
                result.append(Cell(arm, n, seed))
    return tuple(result)
