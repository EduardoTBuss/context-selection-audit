"""The frozen Item-13 statistical plan, in code (stats_item13_plano_pre_run_2026-09-23).

Pure: receives rows/payloads already read by the CLI and returns the three
published objects (summary, validation report, hypothesis rows).  Bootstrap,
Holm, centered p-value, basic bounds and the S3 ternary rule are imported from
``reranker_analysis`` (single source, Item 12); nothing here re-implements them.

Order (plan Sec. 13 / prereg Sec. 4):
  1. curve/census/hops contract          -> ``invalid`` on any violation;
  2. gates G1 (oracle dominance), T6 (theorem dead set), floor n >= 1800;
     G1/T6 failure -> ``invalid``; floor failure -> ``stopped_below_floor``;
     in both cases NO hypothesis is computed;
  3. T5 negative gap                      -> ``invalid``;
  4. family A (Holm m=2, alpha .05, @512): T2-R1, T3 (seeds averaged first);
     family B (T4, IUT/Holm ternary, margin .02, alpha .025 per branch);
     T5 exact rule; MDE with the real n; exploratory/descriptive blocks.
Metric: gold-paragraph recall, never task accuracy.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math

import numpy as np
from scipy.stats import binomtest, norm

from fuzzy_context.experiments import FAMILY_BUDGETS
from fuzzy_context.experiments.reranker_analysis import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    BootstrapPlan,
    _basic_lower,
    _centered_upper_p,
    holm_adjust,
    ternary_margin_test,
)
from fuzzy_context.experiments.transfer_contract import (
    LOGISTIC_ARM,
    MIN_EVAL_QUESTIONS,
    ORACLE_ARM,
    RERANKER_ARM,
    SUPERVISED_ARM,
    TOPK_ARM,
    CensusContractError,
    parse_activation_census,
)
from fuzzy_context.experiments.transfer_exploratory import (
    EXPLORATORY_ALPHA,
    HotpotQAReference,
    descriptive_table,
    exploratory_analysis,
)
from fuzzy_context.experiments.transfer_validation import (
    CurveContractError,
    TransferCurve,
    floor_gate,
    oracle_dominance_gate,
    parse_curve,
    parse_hops,
    theorem_gate,
)

METRIC = "gold-paragraph recall; not task accuracy"
CONFIRMATORY_SEED = 20260923
FAMILY_A_ALPHA = 0.05
FAMILY_A_BUDGET = 512
T4_MARGIN = 0.02
T4_BRANCH_ALPHA = 0.025
T4_BUDGETS: tuple[int, ...] = FAMILY_BUDGETS  # (256, 512, 1024)
T5_BUDGET = 512
MDE_POWER = 0.80

STATUS_COMPLETED = "completed"
STATUS_INVALID = "invalid"
STATUS_STOPPED = "stopped_below_floor"

# Plan Sec. 9: HotpotQA proxy SDs of the paired contrasts (4 decimals, as frozen).
PROXY_SD: Mapping[str, float] = {
    "T2-R1@512": 0.3026,
    "T3@512": 0.2340,
    "T4@256": 0.2379,
    "T4@512": 0.2344,
    "T4@1024": 0.1527,
    "T2-part-R3": 0.3381,
}
PLAN_REFERENCE_N = 2367

HYPOTHESIS_FIELDS: tuple[str, ...] = (
    "family",
    "prediction",
    "budget_tokens",
    "contrast",
    "estimand",
    "estimate",
    "margin",
    "alternative",
    "p_value_raw",
    "p_value_holm",
    "p_value_refute_raw",
    "p_value_refute_holm",
    "decision_alpha",
    "verdict",
    "lower_bound",
    "upper_bound",
    "bound_confidence",
    "bound_method",
    "positive_gap_questions",
    "positive_gap_proportion",
    "sign_p_value_descriptive",
    "power_label",
    "source_artifact",
)


@dataclass(frozen=True, slots=True)
class TransferOutcome:
    status: str
    summary: dict[str, object]
    validation_report: dict[str, object]
    hypothesis_rows: list[dict[str, object]] = field(default_factory=list)


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("analysis produced a non-finite scalar")
    return float(value)


# --------------------------------------------------------------------------
# Power (plan Sec. 9): MDE recomputed with the real n
# --------------------------------------------------------------------------


def minimum_detectable_effect(sd: float, n: int, alpha: float, power: float = MDE_POWER) -> float:
    """One-sided normal MDE: ``(z_{1-alpha} + z_{power}) * sd / sqrt(n)`` (plan Sec. 10)."""
    if n <= 0 or sd < 0:
        raise ValueError("MDE needs n > 0 and sd >= 0")
    return float((norm.ppf(1 - alpha) + norm.ppf(power)) * sd / math.sqrt(n))


def power_table(curve: TransferCurve) -> dict[str, object]:
    """Plan Sec. 9 table at the real n; ``poder_insuficiente`` per T4 cell.

    Binding label: MDE with the frozen HotpotQA proxy SD and the real n
    ("recalcular esta tabela substituindo N pelo valor real") > 0.02.  The MDE
    with the SD observed on MuSiQue is reported beside it with its own,
    descriptive label (Sec. 9: "o numero final a citar ... e o SD observado").
    """

    n = curve.n_questions
    r1 = curve.vector(RERANKER_ARM, 512) - curve.vector(TOPK_ARM, 512)
    t3 = curve.vector(LOGISTIC_ARM, 512) - curve.vector(TOPK_ARM, 512)
    r3 = (curve.vector(RERANKER_ARM, 256) - curve.vector(TOPK_ARM, 256)) - (
        curve.vector(RERANKER_ARM, 1024) - curve.vector(TOPK_ARM, 1024)
    )
    specs: list[tuple[str, str, str, object, float, str, np.ndarray]] = [
        ("T2-R1@512", "T2-R1", "holm_m2_worst_case", 512, FAMILY_A_ALPHA / 2, "T2-R1@512", r1),
        ("T3@512", "T3", "holm_m2_worst_case", 512, FAMILY_A_ALPHA / 2, "T3@512", t3),
    ]
    for budget in T4_BUDGETS:
        q = curve.vector(SUPERVISED_ARM, budget) - curve.vector(RERANKER_ARM, budget)
        specs.append((f"T4_IUT@{budget}", "T4", "IUT", budget, T4_BRANCH_ALPHA, f"T4@{budget}", q))
        specs.append(
            (f"T4_Holm_refute@{budget}", "T4", "Holm_refute_m3_worst_case", budget,
             T4_BRANCH_ALPHA / len(T4_BUDGETS), f"T4@{budget}", q)
        )
    specs.append(("T2-part-R3", "T2-part-R3", "exploratory_uncorrected", "256_vs_1024",
                  EXPLORATORY_ALPHA, "T2-part-R3", r3))
    cells = []
    for cell, prediction, branch, budget, alpha, proxy_key, vector in specs:
        sd_observed = float(np.std(vector, ddof=1)) if n > 1 else 0.0
        mde_proxy = minimum_detectable_effect(PROXY_SD[proxy_key], n, alpha)
        mde_observed = minimum_detectable_effect(sd_observed, n, alpha)
        is_t4 = prediction == "T4"
        cells.append(
            {
                "cell": cell,
                "prediction": prediction,
                "branch": branch,
                "budget_tokens": budget,
                "alpha_effective": alpha,
                "n_questions": n,
                "sd_proxy_hotpotqa": PROXY_SD[proxy_key],
                "sd_observed_musique": sd_observed,
                "mde_proxy_sd": mde_proxy,
                "mde_observed_sd": mde_observed,
                "margin": T4_MARGIN if is_t4 else 0.0,
                "poder_insuficiente": (mde_proxy > T4_MARGIN) if is_t4 else None,
                "poder_insuficiente_observed_sd_descriptive": (
                    (mde_observed > T4_MARGIN) if is_t4 else None
                ),
            }
        )
    return {
        "power": MDE_POWER,
        "formula": "(z_{1-alpha} + z_{power}) * sd / sqrt(n), one-sided normal (plan Sec. 10)",
        "rule": (
            "plano Sec. 9: MDE recalculado com o n real e o SD proxy congelado; celula de T4 "
            "com MDE > 0,02 rotulada poder_insuficiente (nao-confirmacao dela = inconclusiva). "
            "Nenhuma margem e reduzida. MDE com SD observado: descritivo, ao lado."
        ),
        "cells": cells,
    }


def _t4_power_labels(power: Mapping[str, object]) -> dict[int, str]:
    labels: dict[int, str] = {}
    for cell in power["cells"]:  # type: ignore[index]
        if cell["prediction"] == "T4" and cell["poder_insuficiente"]:
            labels[int(cell["budget_tokens"])] = "poder_insuficiente"
    return labels


# --------------------------------------------------------------------------
# Confirmatory families (plan Sec. 4, 5, 6)
# --------------------------------------------------------------------------


def family_a(curve: TransferCurve, bootstrap: BootstrapPlan) -> tuple[list[dict[str, object]], dict[str, object]]:
    """T2-R1 and T3 @512, margin 0, Holm m=2 at alpha 0.05, one shared index matrix."""

    topk = curve.vector(TOPK_ARM, FAMILY_A_BUDGET)
    vectors = (
        curve.vector(RERANKER_ARM, FAMILY_A_BUDGET) - topk,
        curve.vector(LOGISTIC_ARM, FAMILY_A_BUDGET) - topk,  # seeds averaged per question
    )
    specs = (
        ("T2-R1", "reranker_topk - topk_relevance"),
        ("T3", "mean_over_seeds_11_15(logistic_n10) - topk_relevance"),
    )
    raw = [_centered_upper_p(values - 0.0, bootstrap) for values in vectors]
    adjusted = holm_adjust(raw)
    boot = bootstrap.means(vectors)
    bound_alpha = FAMILY_A_ALPHA / len(vectors)
    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {
        "alpha": FAMILY_A_ALPHA,
        "m": len(vectors),
        "budget_tokens": FAMILY_A_BUDGET,
        "margin": 0.0,
        "correction": "holm",
    }
    for index, ((prediction, contrast), values) in enumerate(zip(specs, vectors)):
        row: dict[str, object] = {
            "family": "A",
            "prediction": prediction,
            "budget_tokens": FAMILY_A_BUDGET,
            "contrast": contrast,
            "estimand": "paired_mean_difference_by_question",
            "estimate": _finite(float(values.mean())),
            "margin": 0.0,
            "alternative": "greater",
            "p_value_raw": raw[index],
            "p_value_holm": adjusted[index],
            "decision_alpha": FAMILY_A_ALPHA,
            "verdict": "confirmed" if adjusted[index] <= FAMILY_A_ALPHA else "not_confirmed",
            "lower_bound": _basic_lower(values, boot[index], bound_alpha),
            "upper_bound": "",
            "bound_confidence": 1 - bound_alpha,
            "bound_method": "bonferroni_basic",
            "source_artifact": "hypothesis_tests.csv",
        }
        rows.append(row)
        summary[prediction] = {"verdict": row["verdict"], "evidence": row}
    return rows, summary


def family_b(
    curve: TransferCurve, bootstrap: BootstrapPlan, power_labels: Mapping[int, str]
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """T4: ``reranker_plus_supervised - reranker_topk`` at 256/512/1024, S3 ternary rule."""

    vectors = tuple(
        curve.vector(SUPERVISED_ARM, budget) - curve.vector(RERANKER_ARM, budget)
        for budget in T4_BUDGETS
    )
    result = ternary_margin_test(
        vectors, bootstrap, margin=T4_MARGIN, branch_alpha=T4_BRANCH_ALPHA, label="T4"
    )
    rows: list[dict[str, object]] = []
    for index, budget in enumerate(T4_BUDGETS):
        rows.append(
            {
                "family": "B",
                "prediction": "T4",
                "budget_tokens": budget,
                "contrast": "reranker_plus_supervised - reranker_topk",
                "estimand": "paired_mean_difference_by_question",
                "estimate": _finite(float(vectors[index].mean())),
                "margin": T4_MARGIN,
                "alternative": "ternary: less(IUT) / greater(Holm)",
                "p_value_raw": result.confirm_p_raw[index],
                "p_value_holm": "",
                "p_value_refute_raw": result.refute_p_raw[index],
                "p_value_refute_holm": result.refute_p_holm[index],
                "decision_alpha": T4_BRANCH_ALPHA,
                "verdict": result.verdict,
                "lower_bound": result.refute_lower[index],
                "upper_bound": result.confirm_upper[index],
                "bound_confidence": (
                    f"{1 - T4_BRANCH_ALPHA} upper IUT; "
                    f"{1 - T4_BRANCH_ALPHA / len(T4_BUDGETS)} lower Bonferroni"
                ),
                "bound_method": "IUT_basic_upper; bonferroni_basic_lower",
                "power_label": power_labels.get(budget, ""),
                "source_artifact": "hypothesis_tests.csv",
            }
        )
    summary = {
        "verdict": result.verdict,
        "orientation": (
            "confirmed = o supervisionado NAO acrescenta >= 0,02 ao reranker; "
            "a replica do padrao HotpotQA e T4 refuted"
        ),
        "margin": T4_MARGIN,
        "branch_alpha": T4_BRANCH_ALPHA,
        "budgets": list(T4_BUDGETS),
        "evidence": rows,
    }
    return rows, summary


def t5_gap(curve: TransferCurve) -> np.ndarray:
    return curve.vector(ORACLE_ARM, T5_BUDGET) - curve.vector(SUPERVISED_ARM, T5_BUDGET)


def t5_rule(curve: TransferCurve) -> tuple[dict[str, object], dict[str, object]]:
    """Exact saturation rule (S4 analogue); binomial only descriptive."""

    gap = t5_gap(curve)
    if np.any(gap < 0):
        raise ValueError("oracle_ceiling is below reranker_plus_supervised at 512")
    positive = int(np.count_nonzero(gap > 0))
    verdict = "confirmed" if positive else "refuted"
    row: dict[str, object] = {
        "family": "T5_deterministic",
        "prediction": "T5",
        "budget_tokens": T5_BUDGET,
        "contrast": "oracle_ceiling - reranker_plus_supervised",
        "estimand": "evaluated-set exact saturation",
        "estimate": _finite(float(gap.mean())),
        "margin": 0.0,
        "alternative": "deterministic pointwise equality",
        "p_value_raw": "",
        "p_value_holm": "",
        "decision_alpha": "",
        "verdict": verdict,
        "lower_bound": "",
        "upper_bound": "",
        "bound_confidence": "",
        "bound_method": "none; zero boundary is degenerate",
        "positive_gap_questions": positive,
        "positive_gap_proportion": positive / len(gap),
        "sign_p_value_descriptive": float(
            binomtest(positive, len(gap), 0.5, alternative="greater").pvalue
        ),
        "source_artifact": "hypothesis_tests.csv",
    }
    summary = {
        "verdict": verdict,
        "rule": "refuted sse todo gap = 0; confirmed sse algum gap > 0; gap < 0 invalida",
        "evidence": row,
        "population_inference": False,
    }
    return row, summary


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def _stopped(
    status: str,
    reasons: list[str],
    gates: Mapping[str, object],
    observed: Mapping[str, object],
    min_eval_questions: int,
) -> TransferOutcome:
    summary = {
        "metric": METRIC,
        "status": status,
        "hypotheses_computed": False,
        "failure_reasons": reasons,
        "min_eval_questions": min_eval_questions,
        "gates": dict(gates),
    }
    report = {
        "status": status,
        "valid": False,
        "failure_reasons": reasons,
        "observed": dict(observed),
        "gates": dict(gates),
    }
    return TransferOutcome(status, summary, report, [])


def evaluate_transfer_run(
    *,
    curve_header: Sequence[str] | None,
    curve_rows: Iterable[Mapping[str, str]],
    expected_questions: int,
    census_payload: object,
    declared_dead_set: Collection[str],
    hops_header: Sequence[str] | None = None,
    hops_rows: Iterable[Mapping[str, str]] | None = None,
    hotpotqa_reference: HotpotQAReference | None = None,
    min_eval_questions: int = MIN_EVAL_QUESTIONS,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
) -> TransferOutcome:
    """Run the frozen plan end to end on already-read inputs."""

    try:
        curve, observed = parse_curve(curve_header, curve_rows, expected_questions=expected_questions)
        census = parse_activation_census(census_payload)
        hops = parse_hops(hops_header, hops_rows, curve.questions) if hops_rows is not None else None
    except (CurveContractError, CensusContractError) as error:
        return _stopped(STATUS_INVALID, [f"contract: {error}"], {}, {}, min_eval_questions)

    gates = {
        "G1": oracle_dominance_gate(curve),
        "T6": theorem_gate(census, declared_dead_set),
        "floor": floor_gate(curve.n_questions, min_eval_questions),
    }
    reasons = [f"gate {name} failed" for name in ("G1", "T6") if not gates[name]["passed"]]
    if reasons:
        return _stopped(STATUS_INVALID, reasons, gates, observed, min_eval_questions)
    if not gates["floor"]["passed"]:
        reason = f"n={curve.n_questions} < piso {min_eval_questions}; nenhuma hipotese calculada"
        return _stopped(STATUS_STOPPED, [reason], gates, observed, min_eval_questions)
    if np.any(t5_gap(curve) < 0):
        reason = "T5: gap oracle - reranker_plus_supervised < 0 (oraculo deixa de ser teto)"
        return _stopped(STATUS_INVALID, [reason], gates, observed, min_eval_questions)

    power = power_table(curve)
    bootstrap = BootstrapPlan.build(curve.n_questions, bootstrap_replicates, seed=CONFIRMATORY_SEED)
    a_rows, a_summary = family_a(curve, bootstrap)
    b_rows, b_summary = family_b(curve, bootstrap, _t4_power_labels(power))
    del bootstrap  # free the confirmatory index matrix before the exploratory one
    t5_row, t5_summary = t5_rule(curve)
    x_rows, x_summary = exploratory_analysis(
        curve,
        bootstrap_replicates=bootstrap_replicates,
        hops=hops,
        hotpotqa_reference=hotpotqa_reference,
    )
    summary: dict[str, object] = {
        "metric": METRIC,
        "status": STATUS_COMPLETED,
        "hypotheses_computed": True,
        "n_questions": curve.n_questions,
        "min_eval_questions": min_eval_questions,
        "gates": gates,
        "family_A": a_summary,
        "T4": b_summary,
        "T5": t5_summary,
        "power": power,
        "exploratory": x_summary,
        "descriptive": descriptive_table(curve),
        "bootstrap": {
            "confirmatory": {
                "seed": CONFIRMATORY_SEED,
                "replicates": bootstrap_replicates,
                "shared_index_matrix": True,
                "families": ["A", "B"],
                "resampling_unit": "question_id",
            }
        },
    }
    report = {
        "status": STATUS_COMPLETED,
        "valid": True,
        "failure_reasons": [],
        "observed": observed,
        "gates": gates,
        "checks": [
            "curve.csv columns, seeds, budgets, in_family, recall in [0,1], selected_tokens <= budget",
            "identical question_id set in every arm x seed x budget cell",
            "row count == expected_curve_rows(n_questions declared in the run manifest)",
            "activation census schema (2 t-norms x 4 budgets x 20 rules)",
        ],
    }
    return TransferOutcome(STATUS_COMPLETED, summary, report, [*a_rows, *b_rows, t5_row, *x_rows])


__all__ = [
    "CONFIRMATORY_SEED",
    "FAMILY_A_ALPHA",
    "HYPOTHESIS_FIELDS",
    "HotpotQAReference",
    "METRIC",
    "PLAN_REFERENCE_N",
    "PROXY_SD",
    "STATUS_COMPLETED",
    "STATUS_INVALID",
    "STATUS_STOPPED",
    "T4_BRANCH_ALPHA",
    "T4_MARGIN",
    "TransferOutcome",
    "evaluate_transfer_run",
    "family_a",
    "family_b",
    "minimum_detectable_effect",
    "power_table",
    "t5_rule",
]
