"""Named feature subsets and the ORDER in which features enter.

Section 6.3 is blunt about this: the entry order of features may not be the order
of the inventory table "by convenience", because then the result was chosen and
not measured. Two orderings are therefore admissible, and this module refuses
anything else:

  1. a DECLARED criterion computed on TRAINING DATA ONLY - for example ranking
     features by their individual discriminative power - recorded with its
     provenance so a reader can check it was not fitted on test;
  2. RANDOMIZED orders, several of them, from a fixed seed, so the claim is about
     the average over orders rather than about one lucky sequence.

Inventory order is available for documentation and is explicitly NOT admissible
as the entry order of a dimensionality experiment. ``FeatureSubset`` enforces that.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# The ladder of the dimensionality axis (section 6.4). Built complete even though
# ICAART will report only the slice that fits.
DIMENSION_LADDER: tuple[int, ...] = (5, 7, 10, 15)

_ADMISSIBLE_CRITERIA = frozenset({"declared_ranking", "randomized"})
_DOCUMENTATION_ONLY = frozenset({"inventory"})


@dataclass(frozen=True, slots=True)
class FeatureSubset:
    """An ordered, named set of features plus the reason it is in that order."""

    name: str
    names: tuple[str, ...]
    ordering_criterion: str
    provenance: str
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.names:
            raise ValueError("a feature subset must not be empty")
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"duplicate features in subset {self.name!r}: {self.names}")
        known = _ADMISSIBLE_CRITERIA | _DOCUMENTATION_ONLY
        if self.ordering_criterion not in known:
            raise ValueError(f"ordering_criterion must be one of {sorted(known)}")
        if len(self.provenance.strip()) < 10:
            raise ValueError(
                f"subset {self.name!r} must record WHERE its order came from; "
                "an undocumented order is an order chosen by convenience"
            )
        if self.ordering_criterion == "randomized" and self.seed is None:
            raise ValueError("a randomized order must record its seed")

    def __len__(self) -> int:
        return len(self.names)

    @property
    def admissible_for_experiment(self) -> bool:
        """Inventory order documents; it does not measure."""
        return self.ordering_criterion in _ADMISSIBLE_CRITERIA

    def require_admissible(self) -> None:
        if not self.admissible_for_experiment:
            raise ValueError(
                f"subset {self.name!r} uses ordering_criterion={self.ordering_criterion!r}, "
                "which is documentation only. Section 6.3 requires a declared criterion or "
                "randomized orders; using the inventory table order would mean the result "
                "was chosen, not measured."
            )

    def prefix(self, size: int) -> "FeatureSubset":
        """The first ``size`` features of this order - one rung of the ladder.

        Nested prefixes are what make the dimensionality curve interpretable:
        going from 5 to 7 features ADDS two, it does not swap the set.
        """
        if not 1 <= size <= len(self.names):
            raise ValueError(f"size {size} outside 1..{len(self.names)} for {self.name!r}")
        return FeatureSubset(
            name=f"{self.name}[:{size}]",
            names=self.names[:size],
            ordering_criterion=self.ordering_criterion,
            provenance=self.provenance,
            seed=self.seed,
        )

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "features": list(self.names),
            "size": len(self.names),
            "ordering_criterion": self.ordering_criterion,
            "provenance": self.provenance,
            "seed": self.seed,
            "admissible_for_experiment": self.admissible_for_experiment,
        }


def inventory_order(names: Sequence[str]) -> FeatureSubset:
    """Documentation only. Rejected by ``require_admissible``."""
    return FeatureSubset(
        name="inventory",
        names=tuple(names),
        ordering_criterion="inventory",
        provenance="order of the section 6.2 inventory table; documentation only",
    )


def declared_ranking_order(
    names: Sequence[str],
    ranking: Mapping[str, float],
    *,
    provenance: str,
    subset_name: str = "declared_ranking",
) -> FeatureSubset:
    """Order by a criterion measured on TRAINING DATA ONLY.

    ``ranking`` maps feature name to a score, higher entering first. It must be
    supplied by the caller, computed on the training split, and ``provenance``
    must say so - this module cannot verify the split discipline itself, so it
    forces the claim to be written down where a reviewer will see it.
    """
    missing = set(names) - set(ranking)
    if missing:
        raise ValueError(f"no ranking score for {sorted(missing)}")
    # Word boundary, not substring: "constrained" contains "train", so a
    # substring check accepted "ranked on the constrained TEST split" as training.
    if not re.search(r"\btrain(ing)?\b", provenance.lower()):
        raise ValueError(
            "provenance must state that the ranking was computed on the training split; "
            "ranking features on test data is the leak of section 38.7"
        )
    ordered = tuple(sorted(names, key=lambda n: (-ranking[n], n)))
    return FeatureSubset(
        name=subset_name,
        names=ordered,
        ordering_criterion="declared_ranking",
        provenance=provenance,
    )


def randomized_orders(
    names: Sequence[str], *, n_orders: int, seed: int
) -> tuple[FeatureSubset, ...]:
    """Several seeded permutations, so no single order carries the claim."""
    if n_orders < 1:
        raise ValueError("n_orders must be positive")
    pool = list(names)
    subsets = []
    for index in range(n_orders):
        rng = random.Random(f"{seed}:{index}")  # str seed: reproducible and collision-free
        shuffled = pool[:]
        rng.shuffle(shuffled)
        subsets.append(
            FeatureSubset(
                name=f"randomized_{index:02d}",
                names=tuple(shuffled),
                ordering_criterion="randomized",
                provenance=f"seeded permutation {index} of base seed {seed}",
                seed=seed,
            )
        )
    return tuple(subsets)


def ladder(subset: FeatureSubset, sizes: Sequence[int] = DIMENSION_LADDER) -> tuple[FeatureSubset, ...]:
    """Nested prefixes at the declared ladder sizes that this order can reach."""
    subset.require_admissible()
    return tuple(subset.prefix(size) for size in sizes if size <= len(subset))


# The five original features, as an ordered subset for the code that predates the
# registry. Its order is the historical one and is marked documentation-only, so
# it cannot silently become the entry order of a dimensionality experiment.
CORE5 = FeatureSubset(
    name="core5",
    names=("relevance", "reliability", "recency", "redundancy", "token_cost"),
    ordering_criterion="inventory",
    provenance="the five signals fixed in section 38.2; historical order of the P1 engine",
)
