"""Seeded subsets of the APPROVED rule base, for the rule-count series (item 6).

Section 6.3 needs a series that varies the NUMBER of rules while the feature set
stays fixed, so that "more rules" can be told apart from "more information".
Section 6.5 forbids an agent from inventing rules. Both hold at once only if the
variation is SELECTION from the approved base, which is what this module does.

Two decisions are load-bearing and are here rather than in a script:

* **R01-R09 are always in.** Not convenience: they span the complete
  ``relevance x reliability`` plane, and without them some input vector fires no
  rule at all and the engine raises. A draw without them is not a smaller
  controller, it is a broken one.
* **The modifiers are DRAWN, not taken in rule_id order.** R10, R11, R12 ... is
  the order a human wrote them in. Walking it would repeat, for rules, exactly
  the sin section 6.3 forbids for features: the result would have been chosen
  rather than measured.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import combinations

from .fuzzy_rules import COVERING_RULES, MODIFIER_RULES, FuzzyRule

# Declared in the pre-registration of item 6, not a magic number.
DEFAULT_DRAWS_PER_SIZE = 10
DEFAULT_SEED = 20260919


@dataclass(frozen=True, slots=True)
class RuleDraw:
    """One cell of the rule-count series."""

    n_modifiers: int
    draw_index: int
    rules: tuple[FuzzyRule, ...]
    exhaustive: bool
    """True when every subset of this size was enumerated instead of sampled.

    It changes how the spread over draws must be read - an exhaustive cell has no
    sampling error and a sampled one does - so it travels with the data instead
    of living in a footnote.
    """

    @property
    def n_rules(self) -> int:
        return len(self.rules)

    @property
    def modifier_ids(self) -> tuple[str, ...]:
        covering = {rule.rule_id for rule in COVERING_RULES}
        return tuple(r.rule_id for r in self.rules if r.rule_id not in covering)

    def describe(self) -> dict[str, object]:
        return {
            "n_modifiers": self.n_modifiers,
            "draw_index": self.draw_index,
            "n_rules": self.n_rules,
            "rule_ids": [rule.rule_id for rule in self.rules],
            "modifier_ids": list(self.modifier_ids),
            "exhaustive": self.exhaustive,
        }


def _canonical(modifiers: tuple[FuzzyRule, ...]) -> tuple[FuzzyRule, ...]:
    """Covering core first, then modifiers in the base's own order.

    Two draws with the same rule SET must be the same engine, so the order a
    draw happened to emit cannot survive into the run.
    """
    chosen = {rule.rule_id for rule in modifiers}
    return COVERING_RULES + tuple(r for r in MODIFIER_RULES if r.rule_id in chosen)


def draws_for_size(
    n_modifiers: int,
    *,
    n_draws: int = DEFAULT_DRAWS_PER_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[RuleDraw, ...]:
    """Distinct rule bases with ``n_modifiers`` modifiers on top of the core.

    When there are at most ``n_draws`` subsets of that size, all of them are
    enumerated: sampling 10 of the 11 singletons and pretending it was a sample
    would add noise to a cell that has none.
    """
    total = len(MODIFIER_RULES)
    if not 0 <= n_modifiers <= total:
        raise ValueError(f"n_modifiers must be in 0..{total}")
    if n_draws < 1:
        raise ValueError("n_draws must be positive")

    population = list(combinations(MODIFIER_RULES, n_modifiers))
    if len(population) <= n_draws:
        return tuple(
            RuleDraw(n_modifiers, index, _canonical(subset), exhaustive=True)
            for index, subset in enumerate(population)
        )

    # A string seed keyed on the size keeps the draws for size 4 independent of
    # how many draws size 3 consumed, so changing n_draws for one size does not
    # silently change the rule bases of another.
    rng = random.Random(f"{seed}:modifiers:{n_modifiers}")
    seen: set[tuple[str, ...]] = set()
    drawn: list[RuleDraw] = []
    while len(drawn) < n_draws:
        subset = tuple(rng.sample(MODIFIER_RULES, n_modifiers))
        key = tuple(sorted(rule.rule_id for rule in subset))
        if key in seen:
            continue
        seen.add(key)
        drawn.append(RuleDraw(n_modifiers, len(drawn), _canonical(subset), exhaustive=False))
    return tuple(drawn)


def rule_count_series(
    *,
    n_draws: int = DEFAULT_DRAWS_PER_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[RuleDraw, ...]:
    """Every cell of series A: 0..11 modifiers, several draws each.

    Rule-base sizes therefore run from 9 (the covering core alone) to 20 (the
    full approved base), and the size-11 cell IS the published 20-rule base, so
    the series is anchored to the numbers already registered in items 2 and 3.
    """
    return tuple(
        draw
        for n_modifiers in range(len(MODIFIER_RULES) + 1)
        for draw in draws_for_size(n_modifiers, n_draws=n_draws, seed=seed)
    )
