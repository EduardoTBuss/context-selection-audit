"""Frozen Item-13 contract: what the transfer runner WRITES and the analysis READS.

Pure constants and pure parsers, no I/O.  The runner (task F4c) and the
analysis (``transfer_analysis`` / ``scripts/analyze_item13_transfer.py``)
import from here, so the matrix of arms x seeds x budgets exists in one place.

Normative sources: ``docs/preregistro/item13_transferencia_musique.md`` (Sec. 3)
and ``docs/reviews/stats_item13_plano_pre_run_2026-09-23.md`` (Sec. 2, 7, 13).
Metric: gold-paragraph recall, never task accuracy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from fuzzy_context.engine.fuzzy_rules import CENTRAL_RULES
from fuzzy_context.experiments import FAMILY_BUDGETS

# --- Arms, seeds, budgets (preregistration Sec. 3.3) -----------------------
TOPK_ARM = "topk_relevance"
ORACLE_ARM = "oracle_ceiling"
FUZZY_ARM = "fuzzy_20rules"
RERANKER_ARM = "reranker_topk"
LOGISTIC_ARM = "logistic_n10"
GBM_ARM = "gbm_full"
SUPERVISED_ARM = "reranker_plus_supervised"

ARMS: tuple[str, ...] = (
    TOPK_ARM,
    ORACLE_ARM,
    FUZZY_ARM,
    RERANKER_ARM,
    LOGISTIC_ARM,
    GBM_ARM,
    SUPERVISED_ARM,
)
LOGISTIC_SEEDS: tuple[int, ...] = (11, 12, 13, 14, 15)
GBM_FULL_SEED = 11
BUDGETS: tuple[int, ...] = (256, 512, 1024, 2048)
EVALUATION_SPLIT = "test"
SMOKE_SPLIT = "dev"
MIN_EVAL_QUESTIONS = 1800

# ``in_family`` keeps the Item-11/12 meaning: 1 for the three family budgets
# (256/512/1024), 0 for the 2048 control budget.
IN_FAMILY_BUDGETS: tuple[int, ...] = FAMILY_BUDGETS

# --- curve.csv (one row per arm x seed x budget x question) ----------------
CURVE_FILENAME = "curve.csv"
CURVE_COLUMNS: tuple[str, ...] = (
    "arm",
    "seed",
    "budget_tokens",
    "in_family",
    "question_id",
    "gold_recall",
    "selected_tokens",
    "n_selected",
)

# --- Optional hops map for the exploratory stratification (prereg Sec. 3.1) -
HOPS_FILENAME = "question_hops.csv"
HOPS_COLUMNS: tuple[str, ...] = ("question_id", "hops")
ALLOWED_HOPS: tuple[int, ...] = (2, 3, 4)

# --- activation_census.json (plan Sec. 7) -----------------------------------
CENSUS_FILENAME = "activation_census.json"
T_NORMS: tuple[str, ...] = ("product", "minimum")
RULE_IDS: tuple[str, ...] = tuple(rule.rule_id for rule in CENTRAL_RULES)

# Literal copy of the 16 rules measured dead on HotpotQA (every budget).  The
# analytic derivation lives in F4b (``analysis.theorem_dead_rules``) and a test
# there compares the two; this literal is the HotpotQA side of gate T6(c).
THEOREM_DEAD_RULES: frozenset[str] = frozenset(
    {
        "R01", "R03", "R04", "R06", "R07", "R09", "R10", "R11",
        "R12", "R13", "R14", "R16", "R17", "R18", "R19", "R20",
    }
)

# --- manifest.json fields the analysis requires -----------------------------
MANIFEST_FILENAME = "manifest.json"
PLAN_DOCUMENT = "docs/reviews/stats_item13_plano_pre_run_2026-09-23.md"
PREREGISTRATION_DOCUMENT = "docs/preregistro/item13_transferencia_musique.md"
NORMATIVE_DOCUMENTS: tuple[str, ...] = (PREREGISTRATION_DOCUMENT, PLAN_DOCUMENT)
REQUIRED_RUN_OUTPUTS: tuple[str, ...] = (CURVE_FILENAME, CENSUS_FILENAME)
# Required top-level keys of the run manifest (the runner may add more):
#   status == "completed"; evaluation_split == EVALUATION_SPLIT;
#   n_questions: int  (evaluated questions after exclusions and discards);
#   outputs: {name: {"sha256": raw-bytes digest}} for REQUIRED_RUN_OUTPUTS
#            (+ HOPS_FILENAME when the runner writes it);
#   normative_documents: {path: {"sha256": EOL-normalized digest}};
#   environment_at_start: {"git_commit": 40-hex};
#   theorem_dead_set: sorted list of the analytically derived S (plan Sec. 7).
REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "status",
    "evaluation_split",
    "n_questions",
    "outputs",
    "normative_documents",
    "environment_at_start",
    "theorem_dead_set",
)


def seeds_for(arm: str) -> tuple[int | None, ...]:
    """Seeds a given arm writes: five for ``logistic_n10``, ``None`` otherwise."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    return LOGISTIC_SEEDS if arm == LOGISTIC_ARM else (None,)


def curve_cells() -> tuple[tuple[str, int | None, int], ...]:
    """Every ``(arm, seed, budget)`` cell of curve.csv, in frozen order."""
    return tuple(
        (arm, seed, budget) for arm in ARMS for seed in seeds_for(arm) for budget in BUDGETS
    )


def expected_curve_rows(n_questions: int) -> int:
    """``n x |BUDGETS| x (|ARMS| - 1 + |LOGISTIC_SEEDS|)`` rows."""
    if n_questions < 0:
        raise ValueError("n_questions must be non-negative")
    return n_questions * len(BUDGETS) * (len(ARMS) - 1 + len(LOGISTIC_SEEDS))


def format_seed(seed: int | None) -> str:
    """The on-disk ``seed`` cell: empty except for ``logistic_n10``."""
    return "" if seed is None else str(seed)


class CensusContractError(ValueError):
    """activation_census.json does not follow the frozen schema."""


@dataclass(frozen=True, slots=True)
class CensusCell:
    """Scoring events and per-rule firing counts for one (t-norm, budget)."""

    events: int
    rule_firings: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class ActivationCensus:
    """``cells[(t_norm, budget)]`` for every t-norm in T_NORMS x budget in BUDGETS."""

    cells: Mapping[tuple[str, int], CensusCell]


def _strict_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CensusContractError(f"{where} must be a non-negative integer, got {value!r}")
    return value


def parse_activation_census(payload: object) -> ActivationCensus:
    """Validate ``{t_norm: {str(budget): {"events": int, "rule_firings": {rule: int}}}}``.

    ``rule_firings[r]`` counts scoring events in which rule ``r`` had strength
    > 0; it must cover exactly the 20 central rules and never exceed ``events``.
    """

    if not isinstance(payload, Mapping) or set(payload) != set(T_NORMS):
        raise CensusContractError(f"census must have exactly the t-norms {T_NORMS}")
    cells: dict[tuple[str, int], CensusCell] = {}
    expected_budgets = {str(budget) for budget in BUDGETS}
    for t_norm in T_NORMS:
        by_budget = payload[t_norm]
        if not isinstance(by_budget, Mapping) or set(by_budget) != expected_budgets:
            raise CensusContractError(f"census[{t_norm!r}] must cover exactly budgets {BUDGETS}")
        for budget in BUDGETS:
            cell = by_budget[str(budget)]
            where = f"census[{t_norm!r}][{budget}]"
            if not isinstance(cell, Mapping) or set(cell) != {"events", "rule_firings"}:
                raise CensusContractError(f"{where} must have exactly events and rule_firings")
            events = _strict_int(cell["events"], f"{where}.events")
            firings = cell["rule_firings"]
            if not isinstance(firings, Mapping) or set(firings) != set(RULE_IDS):
                raise CensusContractError(f"{where}.rule_firings must cover exactly the 20 rules")
            counts = {
                rule: _strict_int(firings[rule], f"{where}.rule_firings[{rule}]")
                for rule in RULE_IDS
            }
            if any(count > events for count in counts.values()):
                raise CensusContractError(f"{where} has a rule firing more often than events")
            cells[(t_norm, budget)] = CensusCell(events, MappingProxyType(counts))
    return ActivationCensus(MappingProxyType(cells))


__all__ = [
    "ALLOWED_HOPS",
    "ARMS",
    "ActivationCensus",
    "BUDGETS",
    "CENSUS_FILENAME",
    "CURVE_COLUMNS",
    "CURVE_FILENAME",
    "CensusCell",
    "CensusContractError",
    "EVALUATION_SPLIT",
    "FUZZY_ARM",
    "GBM_ARM",
    "GBM_FULL_SEED",
    "HOPS_COLUMNS",
    "HOPS_FILENAME",
    "IN_FAMILY_BUDGETS",
    "LOGISTIC_ARM",
    "LOGISTIC_SEEDS",
    "MANIFEST_FILENAME",
    "MIN_EVAL_QUESTIONS",
    "NORMATIVE_DOCUMENTS",
    "ORACLE_ARM",
    "PLAN_DOCUMENT",
    "PREREGISTRATION_DOCUMENT",
    "REQUIRED_MANIFEST_KEYS",
    "REQUIRED_RUN_OUTPUTS",
    "RERANKER_ARM",
    "RULE_IDS",
    "SMOKE_SPLIT",
    "SUPERVISED_ARM",
    "THEOREM_DEAD_RULES",
    "TOPK_ARM",
    "T_NORMS",
    "curve_cells",
    "expected_curve_rows",
    "format_seed",
    "parse_activation_census",
    "seeds_for",
]
