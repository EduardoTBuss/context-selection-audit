"""The two confound-control series of section 6.3, as pure cell generators.

No I/O, no dataset, no CSV. This module says WHICH cells exist and WHY; the
script that runs them says where the numbers land. Keeping the design separate
from the run is what lets the design be unit-tested offline in milliseconds.

Series A - same information, rule count varies
    Features fixed at the core five. Rule base = the covering core R01-R09 plus
    k drawn modifiers, k = 0..11. Isolates "more rules".

Series B - same rule complexity, information varies
    Rule complexity fixed at ZERO (a rule-free aggregator). Feature sets are
    nested prefixes of randomized orders, sizes 1..n. Isolates "more information".

Read the pre-registration before changing anything here:
``docs/preregistro/item6_controles_confundimento.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fuzzy_context.engine.rule_subsets import (
    DEFAULT_DRAWS_PER_SIZE,
    DEFAULT_SEED,
    RuleDraw,
    rule_count_series,
)
from fuzzy_context.features import CORE5, FeatureSubset, randomized_orders
from fuzzy_context.selectors.aggregate_selector import UNDECLARED_POLARITY

# Budgets of the testing family. 2048 is computed and reported OUTSIDE the
# family, as a loose-budget control: the statistical review found only 24
# discordant pairs there in 7405 questions, so including it spends alpha for
# nothing. Both lists are here, named, so neither is a magic number in a script.
FAMILY_BUDGETS: tuple[int, ...] = (256, 512, 1024)
CONTROL_BUDGETS: tuple[int, ...] = (2048,)


@dataclass(frozen=True, slots=True)
class SeriesACell:
    """One rule-count cell: fixed features, a drawn rule base."""

    draw: RuleDraw
    feature_names: tuple[str, ...] = CORE5.names

    @property
    def cell_id(self) -> str:
        return f"A:k{self.draw.n_modifiers:02d}:d{self.draw.draw_index:02d}"

    def describe(self) -> dict[str, object]:
        return {"cell_id": self.cell_id, "series": "A", "features": list(self.feature_names), **self.draw.describe()}


@dataclass(frozen=True, slots=True)
class SeriesBCell:
    """One feature-set cell: fixed (zero) rule complexity, a feature prefix."""

    subset: FeatureSubset
    polarity: tuple[tuple[str, int], ...]
    """Explicit polarity for the features that have no declared direction.

    Stored as a sorted pair tuple rather than a dict so the cell stays hashable
    and two runs with the same polarity produce the same cell id.
    """

    @property
    def cell_id(self) -> str:
        signs = "".join(f"{name}{'+' if sign > 0 else '-'}" for name, sign in self.polarity)
        return f"B:{self.subset.name}:n{len(self.subset):02d}" + (f":{signs}" if signs else "")

    def describe(self) -> dict[str, object]:
        return {
            "cell_id": self.cell_id,
            "series": "B",
            "n_features": len(self.subset),
            "explicit_polarity": {name: sign for name, sign in self.polarity},
            **self.subset.describe(),
        }


def series_a_cells(
    *, n_draws: int = DEFAULT_DRAWS_PER_SIZE, seed: int = DEFAULT_SEED
) -> tuple[SeriesACell, ...]:
    """Every cell of series A, anchored at both ends.

    k = 0 is the covering core alone (9 rules) and k = 11 is the published
    20-rule base, so the series contains the configuration whose numbers are
    already registered in items 2 and 3 and can be checked against them.
    """
    return tuple(SeriesACell(draw) for draw in rule_count_series(n_draws=n_draws, seed=seed))


def _polarity_combinations(names: Sequence[str]) -> tuple[tuple[tuple[str, int], ...], ...]:
    """Both signs for every feature whose direction this project cannot declare.

    A feature with no defensible a priori direction is run BOTH ways and the
    report carries the range. Picking one would be choosing the result.
    """
    undeclared = tuple(sorted(set(names) & UNDECLARED_POLARITY))
    if not undeclared:
        return ((),)
    combinations: list[tuple[tuple[str, int], ...]] = [()]
    for feature in undeclared:
        combinations = [
            existing + ((feature, sign),) for existing in combinations for sign in (+1, -1)
        ]
    return tuple(combinations)


def series_b_cells(
    feature_names: Sequence[str],
    *,
    n_orders: int = DEFAULT_DRAWS_PER_SIZE,
    seed: int = DEFAULT_SEED,
    sizes: Sequence[int] | None = None,
) -> tuple[SeriesBCell, ...]:
    """Nested prefixes of randomized orders, times the polarity sensitivity.

    Randomized rather than a declared ranking: a declared criterion has to be
    computed on the TRAINING split, and the frozen split is item 9. Which of the
    two to use for the published curve is Eduardo's decision (section 8.3);
    ``declared_ranking_order`` stays wired for when he takes it, and switching
    requires a new dated pre-registration.
    """
    names = tuple(feature_names)
    if not names:
        raise ValueError("series B needs at least one feature")
    wanted = tuple(sizes) if sizes is not None else tuple(range(1, len(names) + 1))
    cells: list[SeriesBCell] = []
    for order in randomized_orders(names, n_orders=n_orders, seed=seed):
        order.require_admissible()  # belt and braces: inventory order is refused
        for size in wanted:
            if size > len(order):
                continue
            prefix = order.prefix(size)
            for polarity in _polarity_combinations(prefix.names):
                cells.append(SeriesBCell(subset=prefix, polarity=polarity))
    return tuple(cells)
