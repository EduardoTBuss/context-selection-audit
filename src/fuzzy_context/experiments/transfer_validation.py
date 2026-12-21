"""Item-13 curve contract and deterministic gates (plan Sec. 2, 3.1, 7, 13).

Pure: consumes already-read CSV rows / JSON payloads, never opens a file.
A structural violation raises ``CurveContractError``; the gates (G1, T6, floor)
return reports, because the plan wants their failures *reported* as an
``invalid`` / ``stopped_below_floor`` run rather than silently swallowed.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType

import numpy as np

from fuzzy_context.experiments.transfer_contract import (
    ALLOWED_HOPS,
    ARMS,
    BUDGETS,
    CURVE_COLUMNS,
    HOPS_COLUMNS,
    IN_FAMILY_BUDGETS,
    LOGISTIC_ARM,
    LOGISTIC_SEEDS,
    ORACLE_ARM,
    THEOREM_DEAD_RULES,
    T_NORMS,
    RULE_IDS,
    ActivationCensus,
    curve_cells,
    expected_curve_rows,
    format_seed,
)

# Same pointwise tolerance as the Item-12 oracle gate (analyze_item12_reranker).
FLOAT_ATOL = 1e-9
MAX_EXAMPLES = 5

Cell = tuple[str, int | None, int]


class CurveContractError(ValueError):
    """curve.csv (or the hops map) violates the frozen Item-13 contract."""


@dataclass(frozen=True, slots=True)
class TransferCurve:
    """Recall vectors aligned to ``questions`` (strictly ascending, plan Sec. 2).

    ``cells[(arm, seed, budget)]`` holds one float64 vector of shape ``[n]``;
    ``seed`` is ``None`` for every arm except ``logistic_n10``.
    """

    questions: tuple[str, ...]
    cells: Mapping[tuple[str, int | None, int], np.ndarray]

    def __post_init__(self) -> None:
        if not self.questions or list(self.questions) != sorted(set(self.questions)):
            raise CurveContractError("questions must be unique and strictly ascending")
        if set(self.cells) != set(curve_cells()):
            raise CurveContractError("curve cells differ from the frozen matrix")
        for key, vector in self.cells.items():
            if np.shape(vector) != (len(self.questions),):
                raise CurveContractError(f"cell {key!r} is not aligned to every question")

    @property
    def n_questions(self) -> int:
        return len(self.questions)

    def seed_matrix(self, budget: int) -> np.ndarray:
        """``[len(LOGISTIC_SEEDS), n]`` recall of ``logistic_n10`` per seed."""
        return np.stack([self.cells[(LOGISTIC_ARM, seed, budget)] for seed in LOGISTIC_SEEDS])

    def vector(self, arm: str, budget: int) -> np.ndarray:
        """Per-question recall; ``logistic_n10`` is the mean of its 5 seeds FIRST (Sec. 3.3)."""
        if arm == LOGISTIC_ARM:
            return self.seed_matrix(budget).mean(axis=0)
        return np.asarray(self.cells[(arm, None, budget)], dtype=float)


def _int(value: str, column: str, where: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise CurveContractError(f"nonnumeric {column} at {where}") from error


def _parse_row(row: Mapping[str, str], line: int) -> tuple[Cell, str, float]:
    where = f"curve.csv data row {line}"
    arm = row.get("arm")
    if arm not in ARMS:
        raise CurveContractError(f"unknown arm {arm!r} at {where}")
    raw_seed = row.get("seed")
    if arm == LOGISTIC_ARM:
        if raw_seed not in {format_seed(seed) for seed in LOGISTIC_SEEDS}:
            raise CurveContractError(f"logistic_n10 seed {raw_seed!r} is not one of {LOGISTIC_SEEDS} at {where}")
        seed: int | None = int(raw_seed)
    else:
        if raw_seed != "":
            raise CurveContractError(f"seed must be empty for arm {arm!r} at {where}")
        seed = None
    budget = _int(row.get("budget_tokens", ""), "budget_tokens", where)
    if budget not in BUDGETS:
        raise CurveContractError(f"unknown budget_tokens {budget} at {where}")
    if _int(row.get("in_family", ""), "in_family", where) != int(budget in IN_FAMILY_BUDGETS):
        raise CurveContractError(f"in_family is incoherent with budget {budget} at {where}")
    question_id = row.get("question_id") or ""
    if not question_id:
        raise CurveContractError(f"empty question_id at {where}")
    try:
        recall = float(row.get("gold_recall", ""))
    except (TypeError, ValueError) as error:
        raise CurveContractError(f"nonnumeric gold_recall at {where}") from error
    if not math.isfinite(recall) or not 0.0 <= recall <= 1.0:
        raise CurveContractError(f"gold_recall {recall!r} is not finite in [0,1] at {where}")
    selected_tokens = _int(row.get("selected_tokens", ""), "selected_tokens", where)
    if selected_tokens < 0 or selected_tokens > budget:
        raise CurveContractError(
            f"selected_tokens {selected_tokens} exceeds budget {budget} (or is negative) at {where}"
        )
    if _int(row.get("n_selected", ""), "n_selected", where) < 0:
        raise CurveContractError(f"negative n_selected at {where}")
    return (arm, seed, budget), question_id, recall


def parse_curve(
    header: Sequence[str] | None,
    rows: Iterable[Mapping[str, str]],
    *,
    expected_questions: int,
) -> tuple[TransferCurve, dict[str, int]]:
    """Stream-validate curve.csv rows and align them by ``question_id``.

    Checks, in order: exact header; per row (arm, seed, budget, in_family,
    recall finite in [0,1], selected_tokens <= budget, no duplicate cell x
    question); every cell present; identical question set in every cell;
    row count == ``expected_curve_rows(expected_questions)``.
    """

    if tuple(header or ()) != CURVE_COLUMNS:
        raise CurveContractError(f"curve.csv columns {tuple(header or ())} != {CURVE_COLUMNS}")
    per_cell: dict[Cell, dict[str, float]] = {cell: {} for cell in curve_cells()}
    row_count = 0
    for row_count, row in enumerate(rows, start=1):
        cell, question_id, recall = _parse_row(row, row_count)
        bucket = per_cell[cell]
        if question_id in bucket:
            raise CurveContractError(f"duplicate row for cell {cell!r}, question {question_id!r}")
        bucket[question_id] = recall

    empty = [cell for cell, bucket in per_cell.items() if not bucket]
    if empty:
        raise CurveContractError(f"curve.csv lacks cells {empty[:3]!r} ({len(empty)} missing)")
    reference = set(per_cell[curve_cells()[0]])
    for cell, bucket in per_cell.items():
        if set(bucket) != reference:
            missing = sorted(reference - set(bucket))[:3]
            extra = sorted(set(bucket) - reference)[:3]
            raise CurveContractError(
                f"question_id sets differ between cells: {cell!r} missing={missing} extra={extra}"
            )
    expected_rows = expected_curve_rows(expected_questions)
    if row_count != expected_rows or len(reference) != expected_questions:
        raise CurveContractError(
            f"curve.csv row count {row_count} != expected {expected_rows} "
            f"(questions observed={len(reference)}, declared={expected_questions})"
        )
    questions = tuple(sorted(reference))
    cells = {
        cell: np.asarray([bucket[question] for question in questions], dtype=float)
        for cell, bucket in per_cell.items()
    }
    curve = TransferCurve(questions, MappingProxyType(cells))
    return curve, {"curve_rows": row_count, "n_questions": len(questions), "expected_curve_rows": expected_rows}


def parse_hops(
    header: Sequence[str] | None, rows: Iterable[Mapping[str, str]], questions: Sequence[str]
) -> dict[str, int]:
    """Exploratory hops map; must cover exactly the evaluated questions."""

    if tuple(header or ()) != HOPS_COLUMNS:
        raise CurveContractError(f"hops columns {tuple(header or ())} != {HOPS_COLUMNS}")
    hops: dict[str, int] = {}
    for line, row in enumerate(rows, start=1):
        question_id = row.get("question_id") or ""
        value = _int(row.get("hops", ""), "hops", f"hops row {line}")
        if value not in ALLOWED_HOPS:
            raise CurveContractError(f"hops {value} not in {ALLOWED_HOPS} at hops row {line}")
        if question_id in hops:
            raise CurveContractError(f"duplicate hops row for {question_id!r}")
        hops[question_id] = value
    if set(hops) != set(questions):
        raise CurveContractError("hops map does not cover exactly the evaluated questions")
    return hops


def oracle_dominance_gate(curve: TransferCurve) -> dict[str, object]:
    """Gate G1: oracle_ceiling >= every other arm (each logistic seed too), pointwise."""

    violations: list[dict[str, object]] = []
    total = 0
    for budget in BUDGETS:
        oracle = curve.cells[(ORACLE_ARM, None, budget)]
        for arm, seed, cell_budget in curve_cells():
            if cell_budget != budget or arm == ORACLE_ARM:
                continue
            excess = curve.cells[(arm, seed, budget)] - oracle
            bad = np.flatnonzero(excess > FLOAT_ATOL)
            total += int(bad.size)
            for index in bad[: max(0, MAX_EXAMPLES - len(violations))]:
                violations.append(
                    {
                        "arm": arm,
                        "seed": format_seed(seed),
                        "budget_tokens": budget,
                        "question_id": curve.questions[int(index)],
                        "excess": float(excess[index]),
                    }
                )
    return {
        "gate": "G1_oracle_dominance",
        "passed": total == 0,
        "tolerance": FLOAT_ATOL,
        "violations": total,
        "examples": violations,
    }


def theorem_gate(census: ActivationCensus, declared_dead_set: Collection[str]) -> dict[str, object]:
    """Gate T6 (plan Sec. 3.6/7): (b) S fires nowhere; (c) S == HotpotQA's 16 dead rules.

    (d) the rules outside S are reported descriptively and never gate.
    """

    fired = [
        {"t_norm": t_norm, "budget_tokens": budget, "rule": rule, "firings": count}
        for (t_norm, budget), cell in sorted(census.cells.items())
        for rule, count in sorted(cell.rule_firings.items())
        if rule in THEOREM_DEAD_RULES and count != 0
    ]
    declared = frozenset(declared_dead_set)
    zero_everywhere = not fired
    matches = declared == THEOREM_DEAD_RULES
    outside: dict[str, dict[str, dict[str, dict[str, float | int]]]] = {}
    for rule in RULE_IDS:
        if rule in THEOREM_DEAD_RULES:
            continue
        outside[rule] = {
            t_norm: {
                str(budget): {
                    "firings": census.cells[(t_norm, budget)].rule_firings[rule],
                    "events": census.cells[(t_norm, budget)].events,
                    "proportion": (
                        census.cells[(t_norm, budget)].rule_firings[rule]
                        / census.cells[(t_norm, budget)].events
                        if census.cells[(t_norm, budget)].events
                        else 0.0
                    ),
                }
                for budget in BUDGETS
            }
            for t_norm in T_NORMS
        }
    return {
        "gate": "T6_theorem_dead_set",
        "passed": zero_everywhere and matches,
        "theorem_dead_set": sorted(THEOREM_DEAD_RULES),
        "declared_theorem_dead_set": sorted(declared),
        "theorem_dead_set_zero_everywhere": zero_everywhere,
        "theorem_dead_set_matches_hotpotqa": matches,
        "dead_set_firings": fired[:MAX_EXAMPLES],
        "dead_set_firing_cells": len(fired),
        "rules_outside_theorem_set_descriptive": outside,
    }


def floor_gate(n_questions: int, min_eval_questions: int) -> dict[str, object]:
    """Operational floor (prereg Sec. 4, Eduardo 2026-09-23): n >= 1800."""
    return {
        "gate": "minimum_evaluated_questions",
        "passed": n_questions >= min_eval_questions,
        "n_questions": n_questions,
        "min_eval_questions": min_eval_questions,
    }


__all__ = [
    "CurveContractError",
    "FLOAT_ATOL",
    "TransferCurve",
    "floor_gate",
    "oracle_dominance_gate",
    "parse_curve",
    "parse_hops",
    "theorem_gate",
]
