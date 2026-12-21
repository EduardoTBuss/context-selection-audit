"""The feature registry: a feature is a DECLARED unit, not a column.

Section 6.2 of the design note says it plainly: *inventing a feature to fill a
count is how this paper gets rejected*. So a feature cannot exist here without
a written justification, a declared source dataset and an inventory number that
ties it to the reviewed inventory. ``FeatureSpec`` refuses to be built without
them.

Extraction is POOL-LEVEL by necessity: BM25 is min-max scaled within a pool,
redundancy is defined against the other candidates, position is an index in the
pool. A per-chunk signature could not express those.

The gold label cannot reach an extractor. That is structural, not a convention:
``PoolContext`` has no gold field, exactly as ``CandidateChunk`` has none, so an
extractor has nothing to read even if it tried.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

# A pool-level extractor: given everything knowable at inference time, return one
# value in [0, 1] per candidate, in pool order.
Extractor = Callable[["PoolContext"], Sequence[float]]


@dataclass(frozen=True, slots=True)
class PoolContext:
    """Everything an extractor may see. Deliberately excludes the gold set.

    ``extras`` carries optional precomputed signals that need a model or an index
    (dense retrieval scores, answer-type predictions). Keeping them here, rather
    than as hidden globals, means an extractor that needs them fails loudly when
    they are absent instead of silently degrading.
    """

    question: str
    texts: tuple[str, ...]
    token_counts: tuple[int, ...]
    budget_tokens: int
    dataset_id: str
    extras: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be a non-empty string")
        if len(self.texts) != len(self.token_counts):
            raise ValueError("texts and token_counts must have the same length")
        if not self.texts:
            raise ValueError("a pool must have at least one candidate")
        if self.budget_tokens <= 0:
            raise ValueError("budget_tokens must be positive")
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("dataset_id must be a non-empty string")
        object.__setattr__(self, "extras", MappingProxyType(dict(self.extras)))

    @property
    def size(self) -> int:
        return len(self.texts)

    def require_extra(self, key: str, feature_name: str) -> object:
        """Fetch an optional input, naming the feature that needs it."""
        if key not in self.extras:
            raise KeyError(
                f"feature {feature_name!r} needs extras[{key!r}], which this pool does "
                f"not carry; available extras: {sorted(self.extras)}"
            )
        return self.extras[key]


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """One declared feature.

    ``justification`` is not documentation, it is an admission requirement. A
    feature with no stated reason to exist does not get registered.
    ``constant_on`` declares the datasets where this signal has no real source,
    so the degeneracy is stated by the code instead of discovered by a reviewer
    (section 38.2). It replaces the older ``DEGENERATE_SIGNALS`` table.
    """

    name: str
    inventory_id: int
    tier: str
    justification: str
    source_datasets: tuple[str, ...]
    extractor: Extractor
    constant_on: Mapping[str, str] = field(default_factory=dict)
    requires_extras: tuple[str, ...] = ()
    # True when the value depends on the token budget, so the SAME chunk has a
    # different value under a different budget. Any exported table must then
    # carry one row per budget, or it stops matching what the selector reads.
    budget_dependent: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("a feature needs a name")
        if not 1 <= self.inventory_id <= 15:
            raise ValueError(
                f"inventory_id {self.inventory_id} is outside the reviewed inventory 1-15 "
                "of section 6.2; a feature outside the inventory does not get registered"
            )
        if len(self.justification.strip()) < 20:
            raise ValueError(
                f"feature {self.name!r} has no real justification; section 6.2 forbids "
                "inventing features to fill a count"
            )
        if not self.source_datasets:
            raise ValueError(f"feature {self.name!r} must declare where its signal comes from")
        if not callable(self.extractor):
            raise TypeError("extractor must be callable")
        object.__setattr__(self, "constant_on", MappingProxyType(dict(self.constant_on)))

    def is_degenerate_on(self, dataset_id: str) -> bool:
        return dataset_id in self.constant_on

    def extract(self, context: PoolContext) -> tuple[float, ...]:
        """Run the extractor and enforce the output contract."""
        for key in self.requires_extras:
            context.require_extra(key, self.name)
        values = tuple(float(v) for v in self.extractor(context))
        if len(values) != context.size:
            raise ValueError(
                f"feature {self.name!r} returned {len(values)} values for a pool of "
                f"{context.size} candidates"
            )
        for value in values:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"feature {self.name!r} produced {value}, outside [0, 1]")
        return values


class FeatureRegistry:
    """The set of features this project is allowed to use."""

    def __init__(self) -> None:
        self._specs: dict[str, FeatureSpec] = {}

    def register(self, spec: FeatureSpec) -> FeatureSpec:
        if spec.name in self._specs:
            raise ValueError(f"feature {spec.name!r} is already registered")
        clashing = [s.name for s in self._specs.values() if s.inventory_id == spec.inventory_id]
        if clashing:
            raise ValueError(
                f"inventory_id {spec.inventory_id} is already taken by {clashing[0]!r}"
            )
        self._specs[spec.name] = spec
        return spec

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def get(self, name: str) -> FeatureSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(
                f"unknown feature {name!r}; registered: {sorted(self._specs)}"
            ) from None

    def names(self) -> tuple[str, ...]:
        """Registered names in inventory order, which is the declared order."""
        return tuple(
            spec.name for spec in sorted(self._specs.values(), key=lambda s: s.inventory_id)
        )

    def specs(self) -> tuple[FeatureSpec, ...]:
        return tuple(sorted(self._specs.values(), key=lambda s: s.inventory_id))

    def extract_pool(
        self, names: Sequence[str], context: PoolContext
    ) -> tuple[dict[str, float], ...]:
        """Build one feature mapping per candidate, for a NAMED SUBSET only.

        The caller asks for the features it declared. Nothing else is computed,
        so an experiment with seven features cannot accidentally carry a signal
        from the ten-feature run.
        """
        if not names:
            raise ValueError("a feature subset must not be empty")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate feature names in subset: {list(names)}")
        columns = {name: self.get(name).extract(context) for name in names}
        return tuple(
            {name: columns[name][index] for name in names} for index in range(context.size)
        )

    def describe(self, names: Sequence[str] | None = None) -> list[dict[str, object]]:
        """Machine-readable declaration, for manifests and the paper appendix."""
        chosen = self.specs() if names is None else [self.get(name) for name in names]
        return [
            {
                "name": spec.name,
                "inventory_id": spec.inventory_id,
                "tier": spec.tier,
                "justification": spec.justification,
                "source_datasets": list(spec.source_datasets),
                "constant_on": dict(spec.constant_on),
                "requires_extras": list(spec.requires_extras),
                "budget_dependent": spec.budget_dependent,
            }
            for spec in chosen
        ]
