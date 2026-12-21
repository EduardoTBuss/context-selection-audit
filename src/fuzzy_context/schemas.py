"""Validated, dependency-free schemas used by selectors and experiments."""

from __future__ import annotations

import re
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping

# Names that would mean a label reached the selector. Rejected structurally, not
# by convention: section 35.2 makes this data-structure discipline, not etiquette.
_FORBIDDEN_FEATURE_NAMES = frozenset(
    {"isgold", "gold", "label", "y", "target", "correct", "answer", "goldanswer",
     "groundtruth", "truth", "relevant"}
)


def _normalized_feature_name(name: str) -> str:
    """Fold case, spacing and separators before checking the label blocklist.

    Exact-string matching let ``IS_GOLD``, ``isGold`` and ``" gold "`` through,
    which defeats the point: section 35.2 wants a structural barrier, not one a
    different spelling walks around.
    """
    return re.sub(r"[^a-z0-9]+", "", name.casefold())


class FrozenFeatures(dict):
    """An immutable feature mapping that still serialises like a dict.

    A ``MappingProxyType`` would also be immutable, but it cannot be pickled or
    deep-copied, which breaks ``dataclasses.asdict`` on any trace that contains a
    candidate - and the audit trail is the point of the trace. Subclassing dict
    keeps JSON export and ``asdict`` working while still refusing mutation.
    """

    __slots__ = ()

    def _immutable(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError(
            "CandidateChunk.features is immutable; build a new chunk instead of "
            "mutating one, so a selector cannot rewrite its own inputs"
        )

    __setitem__ = _immutable
    __delitem__ = _immutable
    # dict.__ior__ is implemented in C and bypasses the guards above, so
    # `features |= {...}` mutated in place. Blocked explicitly.
    __ior__ = _immutable
    pop = _immutable
    popitem = _immutable
    clear = _immutable
    update = _immutable
    setdefault = _immutable

    # copy and pickle must REBUILD through the constructor. The default protocol
    # reconstructs a dict by assigning items, which the guards above refuse.
    def __reduce__(self):
        return (self.__class__, (dict(self),))

    def __copy__(self) -> "FrozenFeatures":
        return self

    def __deepcopy__(self, memo: dict) -> "FrozenFeatures":
        return self  # immutable: sharing is safe and cheaper


def _non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _unit_interval(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a real number")
    if not isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{field_name} must be finite and in [0, 1]")


@dataclass(frozen=True, slots=True)
class CandidateChunk:
    """A retrieval candidate carrying only inference-time features.

    ``features`` is a NAMED, VARIABLE-WIDTH mapping, not a fixed set of columns.
    That is what lets one experiment run with five features and another with ten
    without a second schema: the feature set becomes data, declared in
    ``fuzzy_context.features.registry``, instead of being frozen into this class.

    ``token_count`` must come from the tokenizer used by the downstream LLM.
    No gold answer or correctness label is accepted by this schema, and there is
    no metadata escape hatch, so a selector cannot read the answer key through
    its input. The five historical signals remain available as properties for the
    code and rule bases that expect them.
    """

    chunk_id: str
    text: str
    token_count: int
    features: Mapping[str, float]
    question_id: str
    dataset_id: str

    def __post_init__(self) -> None:
        _non_empty(self.chunk_id, "chunk_id")
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        _non_empty(self.question_id, "question_id")
        _non_empty(self.dataset_id, "dataset_id")
        if isinstance(self.token_count, bool) or not isinstance(self.token_count, int):
            raise TypeError("token_count must be an integer")
        if self.token_count < 0:
            raise ValueError("token_count must be non-negative")
        if not isinstance(self.features, MappingABC):
            raise TypeError("features must be a mapping of feature name to value")
        if not self.features:
            raise ValueError("features must not be empty")
        cleaned: dict[str, float] = {}
        for name, value in self.features.items():
            _non_empty(name, "feature name")
            if _normalized_feature_name(name) in _FORBIDDEN_FEATURE_NAMES:
                raise ValueError(
                    f"'{name}' is a label, not an inference-time feature; "
                    "gold lives in QuestionRecord and must never reach a selector"
                )
            _unit_interval(value, name)
            cleaned[name] = float(value)
        object.__setattr__(self, "features", FrozenFeatures(cleaned))

    def __hash__(self) -> int:
        # The mapping is not hashable; identity of a candidate is its id triple.
        return hash((self.chunk_id, self.question_id, self.dataset_id))

    def has(self, name: str) -> bool:
        return name in self.features

    def feature(self, name: str) -> float:
        """Read one feature, failing loudly instead of silently defaulting."""
        try:
            return self.features[name]
        except KeyError:
            raise KeyError(
                f"chunk {self.chunk_id!r} carries no feature {name!r}; "
                f"available: {sorted(self.features)}"
            ) from None

    @property
    def relevance(self) -> float:
        return self.feature("relevance")

    @property
    def reliability(self) -> float:
        return self.feature("reliability")

    @property
    def recency(self) -> float:
        return self.feature("recency")

    @property
    def redundancy(self) -> float:
        return self.feature("redundancy")

    @property
    def token_cost(self) -> float:
        return self.feature("token_cost")


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """A hard context limit measured by the external model tokenizer."""

    max_tokens: int

    def __post_init__(self) -> None:
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise TypeError("max_tokens must be an integer")
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")


@dataclass(frozen=True, slots=True)
class RuleActivation:
    """One fired rule and its contribution to a zero-order Sugeno score."""

    rule_id: str
    description: str
    strength: float
    consequent: float

    def __post_init__(self) -> None:
        _non_empty(self.rule_id, "rule_id")
        _non_empty(self.description, "description")
        _unit_interval(self.strength, "strength")
        _unit_interval(self.consequent, "consequent")


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A candidate score plus an auditable record of fired fuzzy rules."""

    candidate: CandidateChunk
    score: float
    effective_redundancy: float
    effective_token_cost: float
    fired_rules: tuple[RuleActivation, ...] = ()
    selected: bool = False
    admission_rank: int | None = None

    def __post_init__(self) -> None:
        _unit_interval(self.score, "score")
        _unit_interval(self.effective_redundancy, "effective_redundancy")
        _unit_interval(self.effective_token_cost, "effective_token_cost")
        if not isinstance(self.fired_rules, tuple) or not all(
            isinstance(item, RuleActivation) for item in self.fired_rules
        ):
            raise TypeError("fired_rules must be a tuple of RuleActivation values")
        if self.admission_rank is not None:
            if isinstance(self.admission_rank, bool) or not isinstance(self.admission_rank, int):
                raise TypeError("admission_rank must be an integer or None")
            if self.admission_rank < 1:
                raise ValueError("admission_rank must be positive")
        if self.selected != (self.admission_rank is not None):
            raise ValueError("selected and admission_rank must agree")


@dataclass(frozen=True, slots=True)
class SelectionTrace:
    """Canonical-order result of one selector invocation."""

    selector: str
    question_id: str | None
    dataset_id: str | None
    budget: ContextBudget
    scored_chunks: tuple[ScoredChunk, ...]
    selected_chunk_ids: tuple[str, ...]
    skipped_chunk_ids: tuple[str, ...]
    total_tokens: int

    def __post_init__(self) -> None:
        _non_empty(self.selector, "selector")
        if self.question_id is not None:
            _non_empty(self.question_id, "question_id")
        if self.dataset_id is not None:
            _non_empty(self.dataset_id, "dataset_id")
        if isinstance(self.total_tokens, bool) or not isinstance(self.total_tokens, int):
            raise TypeError("total_tokens must be an integer")
        if self.total_tokens < 0 or self.total_tokens > self.budget.max_tokens:
            raise ValueError("total_tokens violates the hard context budget")

        ids = tuple(item.candidate.chunk_id for item in self.scored_chunks)
        if len(ids) != len(set(ids)):
            raise ValueError("scored chunk ids must be unique")
        selected = tuple(item.candidate.chunk_id for item in self.scored_chunks if item.selected)
        skipped = tuple(item.candidate.chunk_id for item in self.scored_chunks if not item.selected)
        if selected != self.selected_chunk_ids:
            raise ValueError("selected ids do not agree with scored chunks")
        if skipped != self.skipped_chunk_ids:
            raise ValueError("skipped ids do not agree with scored chunks")
        if set(self.selected_chunk_ids).isdisjoint(self.skipped_chunk_ids) is False:
            raise ValueError("selected and skipped ids must be disjoint")
        if set(self.selected_chunk_ids) | set(self.skipped_chunk_ids) != set(ids):
            raise ValueError("selected/skipped ids must partition scored chunks")
        computed_tokens = sum(item.candidate.token_count for item in self.scored_chunks if item.selected)
        if computed_tokens != self.total_tokens:
            raise ValueError("total_tokens does not equal the admitted chunk token count")

    @property
    def selected_chunks(self) -> tuple[ScoredChunk, ...]:
        return tuple(item for item in self.scored_chunks if item.selected)

    @property
    def skipped_chunks(self) -> tuple[ScoredChunk, ...]:
        return tuple(item for item in self.scored_chunks if not item.selected)
