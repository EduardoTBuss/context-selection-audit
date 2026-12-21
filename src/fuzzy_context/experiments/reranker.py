"""Frozen Item-12 design and artefact schemas.

This module deliberately contains no dataset loading and no model execution.
Keeping the matrix here makes the pre-registered four-by-four design cheap to
test and gives the runner and the statistical analyser one schema to import.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fuzzy_context.experiments import CONTROL_BUDGETS, FAMILY_BUDGETS

TOPK_ARM = "topk_relevance"
RERANKER_ARM = "reranker_topk"
ORACLE_ARM = "oracle_ceiling"
SUPERVISED_ARM = "reranker_plus_supervised"

ARMS = (TOPK_ARM, RERANKER_ARM, ORACLE_ARM, SUPERVISED_ARM)
ALL_BUDGETS = (*FAMILY_BUDGETS, *CONTROL_BUDGETS)

TRAINING_SPLIT = "train"
EVALUATION_SPLIT = "test"
FORBIDDEN_SPLIT = "dev"

SCORE_COLUMNS = (
    "question_id",
    "split",
    "chunk_id",
    "pool_index",
    "logit",
    "cross_encoder_score",
)

# Deliberately no hidden group/cell column.  The analysis contract consumes
# exactly these seven columns and identifies a group by (arm, budget_tokens).
CURVE_COLUMNS = (
    "arm",
    "budget_tokens",
    "in_family",
    "question_id",
    "gold_recall",
    "selected_tokens",
    "n_selected",
)

NORMATIVE_DOCUMENTS = (
    "docs/preregistro/item12_reranker_cross_encoder.md",
    "docs/preregistro/item12_decisoes_implementacao_pre_run_2026-09-22.md",
    "docs/reviews/stats_item12_plano_pre_run_2026-09-22.md",
)

EXPECTED_TRAIN_QUESTIONS = 1_488
EXPECTED_TEST_QUESTIONS = 3_689
EXPECTED_TRAIN_PAIRS = 14_830
EXPECTED_TEST_PAIRS = 36_716
EXPECTED_SCORE_QUESTIONS = EXPECTED_TRAIN_QUESTIONS + EXPECTED_TEST_QUESTIONS
EXPECTED_SCORE_ROWS = EXPECTED_TRAIN_PAIRS + EXPECTED_TEST_PAIRS
EXPECTED_GROUPS = len(ARMS) * len(ALL_BUDGETS)
EXPECTED_CURVE_ROWS = EXPECTED_GROUPS * EXPECTED_TEST_QUESTIONS

GBM_SEED = 11


@dataclass(frozen=True, slots=True)
class RerankerGroup:
    """One evaluation group: an arm at one token budget."""

    arm: str
    budget_tokens: int

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"unknown Item-12 arm {self.arm!r}")
        if self.budget_tokens not in ALL_BUDGETS:
            raise ValueError(f"unknown Item-12 budget {self.budget_tokens!r}")

    @property
    def key(self) -> str:
        return group_key(self.arm, self.budget_tokens)

    @property
    def in_family(self) -> bool:
        return self.budget_tokens in FAMILY_BUDGETS


def group_key(arm: str, budget_tokens: int) -> str:
    """Internal checkpoint key; it is not an extra ``curve.csv`` column."""

    return f"{arm}:budget={budget_tokens}"


def groups(
    *, arms: Sequence[str] = ARMS, budgets: Sequence[int] = ALL_BUDGETS
) -> tuple[RerankerGroup, ...]:
    """Return a deterministic subset of the frozen matrix for smoke tests.

    Subsets are permitted operationally; they do not create new arms or
    budgets, and the canonical order always follows the pre-registration.
    """

    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError(f"arms must be a non-empty unique subset of {ARMS}")
    if (
        not budgets
        or len(set(budgets)) != len(budgets)
        or not set(budgets) <= set(ALL_BUDGETS)
    ):
        raise ValueError(
            f"budgets must be a non-empty unique subset of {ALL_BUDGETS}"
        )
    return tuple(
        RerankerGroup(arm, budget)
        for budget in ALL_BUDGETS
        if budget in budgets
        for arm in ARMS
        if arm in arms
    )


__all__ = [
    "ALL_BUDGETS",
    "ARMS",
    "CURVE_COLUMNS",
    "EVALUATION_SPLIT",
    "EXPECTED_CURVE_ROWS",
    "EXPECTED_GROUPS",
    "EXPECTED_SCORE_QUESTIONS",
    "EXPECTED_SCORE_ROWS",
    "EXPECTED_TEST_PAIRS",
    "EXPECTED_TEST_QUESTIONS",
    "EXPECTED_TRAIN_PAIRS",
    "EXPECTED_TRAIN_QUESTIONS",
    "FORBIDDEN_SPLIT",
    "GBM_SEED",
    "NORMATIVE_DOCUMENTS",
    "ORACLE_ARM",
    "RERANKER_ARM",
    "RerankerGroup",
    "SCORE_COLUMNS",
    "SUPERVISED_ARM",
    "TOPK_ARM",
    "TRAINING_SPLIT",
    "group_key",
    "groups",
]
