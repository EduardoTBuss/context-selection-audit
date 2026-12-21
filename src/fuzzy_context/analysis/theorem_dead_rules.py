"""The set S of rules that a constant input kills, derived analytically.

Item 13, T6 (pre-run plan ``docs/reviews/stats_item13_plano_pre_run_2026-09-23.md``
sections 3.6 and 7, gate 8). On MuSiQue, as on HotpotQA, ``reliability`` and
``recency`` are the constant 0.5. The statement proved here is:

    Let T be ANY t-norm and c a constant input. If a rule has an antecedent
    ``feature is term`` with ``feature`` held at c and ``mu_term(c) = 0``, then
    the rule's firing strength is T(..., 0, ...) = 0 for every value of every
    other input.

Proof: a t-norm is monotone with neutral element 1, so
``0 <= T(a, 0) <= T(1, 0) = 0``; by associativity and commutativity the same
holds for any number of arguments. Product and minimum are both t-norms. The
statement depends only on the constant, never on the distribution of the other
features, which is why S must coincide with the rules measured dead on
HotpotQA and must stay dead on every MuSiQue pool.

S is derived from the rule base and the partition, not copied from a census:
this module evaluates ``MEMBERSHIP_FUNCTIONS`` at the constant value and runs
no inference engine.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from fuzzy_context.engine.fuzzy_rules import (
    CENTRAL_RULES,
    FEATURES,
    MEMBERSHIP_FUNCTIONS,
    FuzzyRule,
)

# ``constant_on["musique"]`` and ``constant_on["hotpotqa"]``: the two channels
# that carry no signal on these datasets.
CONSTANT_INPUTS: Mapping[str, float] = MappingProxyType({"reliability": 0.5, "recency": 0.5})

# One zero antecedent: (feature, linguistic term, constant value).
Witness = tuple[str, str, float]


def theorem_witnesses(
    rules: Sequence[FuzzyRule] = CENTRAL_RULES,
    constant_inputs: Mapping[str, float] = CONSTANT_INPUTS,
) -> dict[str, tuple[Witness, ...]]:
    """For every rule in S, the antecedents whose membership is exactly 0.

    Returns ``{rule_id: ((feature, term, value), ...)}``, only for rules that
    have at least one such antecedent; a rule absent from the result is NOT
    guaranteed dead by the theorem (it may still be dead by data - that is
    descriptive, never a gate).
    """
    unknown = set(constant_inputs) - set(FEATURES)
    if unknown:
        raise ValueError(f"constant inputs name unknown features: {sorted(unknown)}")
    witnesses: dict[str, tuple[Witness, ...]] = {}
    for rule in rules:
        zeros = tuple(
            (feature, term, float(constant_inputs[feature]))
            for feature, term in rule.antecedents.items()
            if feature in constant_inputs
            # Exact comparison on purpose: the theorem needs mu == 0, not "small".
            and MEMBERSHIP_FUNCTIONS[term](constant_inputs[feature]) == 0.0
        )
        if zeros:
            witnesses[rule.rule_id] = zeros
    return witnesses


def theorem_dead_rules(
    rules: Sequence[FuzzyRule] = CENTRAL_RULES,
    constant_inputs: Mapping[str, float] = CONSTANT_INPUTS,
) -> frozenset[str]:
    """S: rule IDs with an antecedent of membership exactly 0 at a constant input.

    With the defaults (the 20 central rules, reliability = recency = 0.5) S is
    the 16 rules that ask ``reliability`` or ``recency`` to be ``low`` or
    ``high``: mu_low(0.5) = mu_high(0.5) = 0 while mu_medium(0.5) = 1.
    """
    return frozenset(theorem_witnesses(rules, constant_inputs))


__all__ = ["CONSTANT_INPUTS", "Witness", "theorem_dead_rules", "theorem_witnesses"]
