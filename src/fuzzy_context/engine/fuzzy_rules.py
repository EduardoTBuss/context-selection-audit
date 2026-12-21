"""Compact and interpretable zero-order Sugeno fuzzy inference.

The five fixed inputs are normalized to ``[0, 1]``. Defuzzification is the
weighted average of singleton consequents, which is the center of gravity of
the singleton output set. Every rule includes a relevance antecedent. This
keeps the scientific interpretation explicit and creates separated score
bands at the preregistered sanity-test extremes: relevance <= .25 can activate
only consequents <= .30, while relevance and reliability >= .75 can activate
only consequents >= .74.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from fuzzy_context.schemas import CandidateChunk, RuleActivation

FEATURES = ("relevance", "reliability", "recency", "redundancy", "token_cost")
TERMS = ("low", "medium", "high")


def _validated_unit(value: float, name: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return result


def triangular_membership(x: float, a: float, b: float, c: float) -> float:
    """Return a triangular membership with strictly increasing breakpoints."""

    x = _validated_unit(x)
    if not 0.0 <= a < b < c <= 1.0:
        raise ValueError("triangle must satisfy 0 <= a < b < c <= 1")
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    return (x - a) / (b - a) if x < b else (c - x) / (c - b)


def trapezoidal_membership(x: float, a: float, b: float, c: float, d: float) -> float:
    """Return a trapezoid; repeated outer points create left/right shoulders."""

    x = _validated_unit(x)
    if not 0.0 <= a <= b < c <= d <= 1.0:
        raise ValueError("trapezoid must satisfy 0 <= a <= b < c <= d <= 1")
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return 1.0 if a == b else (x - a) / (b - a)
    return 1.0 if c == d else (d - x) / (d - c)


MEMBERSHIP_FUNCTIONS: Mapping[str, Callable[[float], float]] = {
    "low": lambda x: trapezoidal_membership(x, 0.0, 0.0, 0.25, 0.45),
    "medium": lambda x: triangular_membership(x, 0.25, 0.50, 0.75),
    "high": lambda x: trapezoidal_membership(x, 0.55, 0.75, 1.0, 1.0),
}


@dataclass(frozen=True, slots=True)
class FuzzyRule:
    rule_id: str
    description: str
    antecedents: Mapping[str, str]
    consequent: float

    def __post_init__(self) -> None:
        if not self.rule_id or not self.description:
            raise ValueError("rule_id and description must be non-empty")
        if not self.antecedents or "relevance" not in self.antecedents:
            raise ValueError("every rule must have a relevance antecedent")
        unknown = set(self.antecedents) - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown antecedent features: {sorted(unknown)}")
        invalid_terms = set(self.antecedents.values()) - set(TERMS)
        if invalid_terms:
            raise ValueError(f"unknown linguistic terms: {sorted(invalid_terms)}")
        _validated_unit(self.consequent, "consequent")
        object.__setattr__(self, "antecedents", MappingProxyType(dict(self.antecedents)))


def _rule(rule_id: str, description: str, consequent: float, **antecedents: str) -> FuzzyRule:
    return FuzzyRule(rule_id, description, antecedents, consequent)


# Nine base rules cover the complete relevance x reliability plane. They also
# make inference defined even when none of the contextual modifier rules fires.
CENTRAL_RULES: tuple[FuzzyRule, ...] = (
    _rule("R01", "Low relevance and low reliability: reject as weak noise.", .06, relevance="low", reliability="low"),
    _rule("R02", "Low relevance and medium reliability: retain only a low utility.", .14, relevance="low", reliability="medium"),
    _rule("R03", "Low relevance despite high reliability: trustworthy but off-topic.", .24, relevance="low", reliability="high"),
    _rule("R04", "Medium relevance and low reliability: cautious low utility.", .28, relevance="medium", reliability="low"),
    _rule("R05", "Medium relevance and medium reliability: neutral utility.", .50, relevance="medium", reliability="medium"),
    _rule("R06", "Medium relevance and high reliability: useful supporting evidence.", .66, relevance="medium", reliability="high"),
    _rule("R07", "High relevance but low reliability: cap possible counterfactual evidence.", .30, relevance="high", reliability="low"),
    _rule("R08", "High relevance and medium reliability: admit with moderate confidence.", .70, relevance="high", reliability="medium"),
    _rule("R09", "High relevance and high reliability: primary evidence.", .92, relevance="high", reliability="high"),
    # Fresh primary evidence deserves the strongest ordinary preference.
    _rule("R10", "Fresh primary evidence receives a recency bonus.", .98, relevance="high", reliability="high", recency="high"),
    # Old primary evidence remains useful but degrades smoothly.
    _rule("R11", "Stale primary evidence is useful with a recency penalty.", .80, relevance="high", reliability="high", recency="low"),
    # Duplicated content consumes budget without adding equivalent information.
    _rule("R12", "Redundant primary evidence is down-weighted.", .74, relevance="high", reliability="high", redundancy="high"),
    # Expensive chunks can still be selected when their evidence is strong.
    _rule("R13", "Expensive primary evidence receives a cost penalty.", .76, relevance="high", reliability="high", token_cost="high"),
    # The ideal chunk adds distinct evidence at low budget cost.
    _rule("R14", "Novel, cheap primary evidence has maximum utility.", .99, relevance="high", reliability="high", redundancy="low", token_cost="low"),
    # Novel evidence can compensate modestly for uncertain provenance.
    _rule("R15", "Novel high-relevance evidence with medium reliability remains useful.", .72, relevance="high", reliability="medium", redundancy="low"),
    # A likely duplicate from an unreliable source is a counterfactual hazard.
    _rule("R16", "Redundant high-relevance evidence from an unreliable source is hazardous.", .18, relevance="high", reliability="low", redundancy="high"),
    # Expensive unreliable evidence is a poor use of the remaining budget.
    _rule("R17", "Expensive high-relevance evidence from an unreliable source is capped.", .22, relevance="high", reliability="low", token_cost="high"),
    # Distinct trustworthy supporting material can bridge a multihop chain.
    _rule("R18", "Novel medium-relevance evidence from a reliable source supports multihop reasoning.", .68, relevance="medium", reliability="high", redundancy="low"),
    # A reliable but off-topic chunk cannot outrank primary evidence.
    _rule("R19", "Novel but low-relevance evidence remains low priority.", .30, relevance="low", reliability="high", redundancy="low"),
    # Repeated, unreliable, off-topic material is the clearest noise pattern.
    _rule("R20", "Redundant low-relevance evidence from an unreliable source is near-zero utility.", .03, relevance="low", reliability="low", redundancy="high"),
)

if len(CENTRAL_RULES) != 20 or len({rule.rule_id for rule in CENTRAL_RULES}) != 20:
    raise RuntimeError("the P1 engine must expose exactly 20 unique central rules")


# ---------------------------------------------------------------------------
# The approved base, split by a PROPERTY and not by rule_id order
#
# R01-R09 span the complete relevance x reliability plane; the module docstring
# above already says so, and it is what makes inference defined for any input
# vector. R10-R20 are contextual modifiers: each one refines a cell of that
# plane and none of them is needed for coverage.
#
# The split exists so that the rule-count series of item 6 can vary the SIZE of
# the rule base without ever inventing a rule and without producing a base that
# fails to cover some vector. Drawing modifiers is selection from an approved
# base; writing new antecedents would not be, and section 6.5 forbids it.
COVERING_RULES: tuple[FuzzyRule, ...] = CENTRAL_RULES[:9]
MODIFIER_RULES: tuple[FuzzyRule, ...] = CENTRAL_RULES[9:]

if {rule.rule_id for rule in COVERING_RULES} != {f"R0{i}" for i in range(1, 10)}:
    raise RuntimeError("the covering core must be exactly R01-R09")
if len(MODIFIER_RULES) != 11:
    raise RuntimeError("the approved base must have exactly 11 modifier rules")


# ---------------------------------------------------------------------------
# Which feature sets have an APPROVED rule base
#
# A rule base is written for a specific feature set. Adding a feature does not
# extend a rule base; it requires a new one. Section 6.5 is explicit that no
# agent may invent a hand-written rule base for 10 or 15 features - the strategy
# (clustering, sparse partition, ANFIS) is a decision for the authors.
#
# So this table is the honest boundary of the hand-designed arm of the
# experiment. Asking for a feature set that is not in it raises, with the
# escalation spelled out, instead of silently fabricating rules.
APPROVED_RULE_BASES: Mapping[frozenset[str], tuple[FuzzyRule, ...]] = MappingProxyType(
    {frozenset(FEATURES): CENTRAL_RULES}
)


def rule_base_for(feature_names) -> tuple[FuzzyRule, ...]:
    """Return the approved hand-written rule base for this feature set.

    Raises ``NotImplementedError`` with the escalation text when there is none.
    That is the intended behaviour, not a gap: it is where the dimensionality
    experiment hands the question back to the humans.
    """
    requested = frozenset(feature_names)
    try:
        return APPROVED_RULE_BASES[requested]
    except KeyError:
        n = len(requested)
        raise NotImplementedError(
            f"no approved hand-written rule base for the {n}-feature set "
            f"{sorted(requested)}. Only {sorted(FEATURES)} has one (the 20 central "
            "rules, themselves an implementation proposal never approved by the "
            "coauthor). A full grid over this set would need "
            f"{len(TERMS)}**{n} = {len(TERMS) ** n} rules. Section 6.5: STOP AND "
            "REPORT - choosing the strategy (clustering, sparse partition, ANFIS) "
            "belongs to Eduardo and Juliano, not to an agent."
        ) from None


def grid_rule_count(n_features: int, n_terms: int = len(TERMS)) -> int:
    """Rules a full grid partition would need. The ceiling, stated in numbers."""
    if n_features < 1:
        raise ValueError("n_features must be positive")
    return n_terms ** n_features


@dataclass(frozen=True, slots=True)
class FuzzyScore:
    score: float
    activations: tuple[RuleActivation, ...]


class FuzzyInferenceEngine:
    """Evaluate the fixed 20-rule base with product or minimum t-norm."""

    def __init__(
        self,
        *,
        t_norm: str = "product",
        rules: Sequence[FuzzyRule] | None = None,
    ) -> None:
        """``rules`` must be a SUBSET of the approved base, or None for all 20.

        Passing a subset is how the rule-count series of item 6 varies the size
        of the base. It is selection, not invention: a rule this engine has never
        had approved is refused here, so section 6.5 cannot be walked around by
        constructing an engine with a hand-made list.

        The subset must also COVER: without R01-R09 some input vector fires
        nothing and ``score`` raises. Refusing at construction beats raising
        halfway through a run, when the artefact is already half written.
        """
        if t_norm not in {"product", "minimum"}:
            raise ValueError("t_norm must be 'product' or 'minimum'")
        self.t_norm = t_norm
        if rules is None:
            self.rules = CENTRAL_RULES
        else:
            chosen = tuple(rules)
            approved = {rule.rule_id: rule for rule in CENTRAL_RULES}
            unknown = [r.rule_id for r in chosen if approved.get(r.rule_id) is not r]
            if unknown:
                raise ValueError(
                    f"rules {sorted(unknown)} are not part of the approved 20-rule base. "
                    "Section 6.5: an agent may not invent rules; a subset of the "
                    "approved base is the only admissible variation."
                )
            if len({r.rule_id for r in chosen}) != len(chosen):
                raise ValueError("a rule base must not repeat a rule")
            missing_cover = {r.rule_id for r in COVERING_RULES} - {r.rule_id for r in chosen}
            if missing_cover:
                raise ValueError(
                    f"rule base does not cover the input space: missing {sorted(missing_cover)}. "
                    "R01-R09 span the complete relevance x reliability plane and are what "
                    "make inference defined for every vector."
                )
            # Canonical order, so two engines with the same rule SET are the same
            # engine: a run must not depend on the order a draw happened to emit.
            self.rules = tuple(r for r in CENTRAL_RULES if r.rule_id in {c.rule_id for c in chosen})

    def _strength(self, values: Mapping[str, float], rule: FuzzyRule) -> float:
        memberships = tuple(
            MEMBERSHIP_FUNCTIONS[term](values[feature])
            for feature, term in rule.antecedents.items()
        )
        return prod(memberships) if self.t_norm == "product" else min(memberships)

    def score(self, features: Mapping[str, float]) -> FuzzyScore:
        """Score one complete normalized feature mapping deterministically."""

        missing = set(FEATURES) - set(features)
        extra = set(features) - set(FEATURES)
        if missing or extra:
            raise ValueError(f"features must be exactly {FEATURES}; missing={sorted(missing)}, extra={sorted(extra)}")
        values = {feature: _validated_unit(features[feature], feature) for feature in FEATURES}
        activations: list[RuleActivation] = []
        numerator = 0.0
        denominator = 0.0
        for rule in self.rules:
            strength = self._strength(values, rule)
            if strength > 0.0:
                activations.append(RuleActivation(rule.rule_id, rule.description, strength, rule.consequent))
                numerator += strength * rule.consequent
                denominator += strength
        if denominator <= 0.0:
            raise RuntimeError("fuzzy rule base did not cover the supplied feature vector")
        return FuzzyScore(score=numerator / denominator, activations=tuple(activations))

    def score_chunk(
        self,
        candidate: CandidateChunk,
        *,
        redundancy: float | None = None,
        token_cost: float | None = None,
    ) -> FuzzyScore:
        """Score a candidate, optionally replacing selection-time features."""

        effective_redundancy = candidate.redundancy if redundancy is None else _validated_unit(redundancy, "redundancy")
        effective_token_cost = candidate.token_cost if token_cost is None else _validated_unit(token_cost, "token_cost")
        return self.score(
            {
                "relevance": candidate.relevance,
                "reliability": candidate.reliability,
                "recency": candidate.recency,
                "redundancy": effective_redundancy,
                "token_cost": effective_token_cost,
            }
        )
