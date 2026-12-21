"""Item-13 exploratory and descriptive reporting -- nothing here decides a verdict.

Plan Sec. 3.1 (T1 gap, descriptive), Sec. 8 (T2-part-R3 exploratory test at
alpha=0.05 uncorrected; R2 analogue, fuzzy_20rules and gbm_full descriptive),
Sec. 11/14 (TX1 reduced to a table WITHOUT p-value, Eduardo 2026-09-23) and
prereg Sec. 3.1 (hops stratification, exploratory).  Every bootstrap here uses
the separate exploratory generator seeded 20260924 (plan correction 3), never
the confirmatory index matrix.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np

from fuzzy_context.experiments.reranker_analysis import (
    BootstrapPlan,
    _basic_lower,
    _basic_upper,
    _centered_upper_p,
)
from fuzzy_context.experiments.transfer_contract import (
    ARMS,
    BUDGETS,
    FUZZY_ARM,
    GBM_ARM,
    LOGISTIC_ARM,
    LOGISTIC_SEEDS,
    ORACLE_ARM,
    RERANKER_ARM,
    SUPERVISED_ARM,
    TOPK_ARM,
)
from fuzzy_context.experiments.transfer_validation import TransferCurve

EXPLORATORY_SEED = 20260924
EXPLORATORY_ALPHA = 0.05
DESCRIPTIVE_TAIL_ALPHA = 0.025  # two-sided 95% basic interval, no correction
R2_ANALOG_REFERENCE = 0.08
EXPLORATORY_LABEL = "exploratory; not confirmatory; no familywise alpha"
TX1_CAVEAT = (
    "Os dois ganhos nao medem a mesma quantidade: pool de 10 paragrafos e 2 gold no "
    "HotpotQA vs pool de 20 e 2-4 gold no MuSiQue. TX1 compara a mesma formula de "
    "contraste sob desenhos de pool diferentes, nao um experimento controlado (plano Sec. 11)."
)


@dataclass(frozen=True, slots=True)
class HotpotQAReference:
    """Item-12 (HotpotQA test) side of TX1, read from its published summary.json."""

    topk_at_512: float
    reranker_at_512: float
    gain_at_512: float


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("exploratory analysis produced a non-finite scalar")
    return float(value)


def _sd(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _interval_entry(values: np.ndarray, boot_means: np.ndarray) -> dict[str, float]:
    return {
        "estimate": _finite(float(values.mean())),
        "sd": _sd(values),
        "lower_95": _basic_lower(values, boot_means, DESCRIPTIVE_TAIL_ALPHA),
        "upper_95": _basic_upper(values, boot_means, DESCRIPTIVE_TAIL_ALPHA),
    }


def _paired_contrasts(curve: TransferCurve) -> dict[str, np.ndarray]:
    """Named descriptive contrasts, in a fixed order (index-matrix reproducibility)."""

    vectors: dict[str, np.ndarray] = {
        "T2_part_R3:gain_256-gain_1024": (
            (curve.vector(RERANKER_ARM, 256) - curve.vector(TOPK_ARM, 256))
            - (curve.vector(RERANKER_ARM, 1024) - curve.vector(TOPK_ARM, 1024))
        ),
        "T1:oracle_ceiling-topk_relevance@512": (
            curve.vector(ORACLE_ARM, 512) - curve.vector(TOPK_ARM, 512)
        ),
        "R2_analog:oracle_ceiling-reranker_topk@512": (
            curve.vector(ORACLE_ARM, 512) - curve.vector(RERANKER_ARM, 512)
        ),
    }
    for budget in BUDGETS:
        vectors[f"fuzzy_20rules-topk_relevance@{budget}"] = (
            curve.vector(FUZZY_ARM, budget) - curve.vector(TOPK_ARM, budget)
        )
        vectors[f"gbm_full-topk_relevance@{budget}"] = (
            curve.vector(GBM_ARM, budget) - curve.vector(TOPK_ARM, budget)
        )
        vectors[f"gbm_full-reranker_plus_supervised@{budget}"] = (
            curve.vector(GBM_ARM, budget) - curve.vector(SUPERVISED_ARM, budget)
        )
    return vectors


def descriptive_table(curve: TransferCurve) -> dict[str, object]:
    """Every arm x budget (fuzzy_20rules and gbm_full included), plus seed dispersion."""

    table = {
        f"{arm}@{budget}": {
            "n_questions": curve.n_questions,
            "mean_recall": _finite(float(curve.vector(arm, budget).mean())),
            "sd_recall": _sd(curve.vector(arm, budget)),
        }
        for arm in ARMS
        for budget in BUDGETS
    }
    dispersion = {}
    for budget in BUDGETS:
        seed_means = curve.seed_matrix(budget).mean(axis=1)
        dispersion[str(budget)] = {
            "per_seed_mean_recall": {
                str(seed): _finite(float(mean)) for seed, mean in zip(LOGISTIC_SEEDS, seed_means)
            },
            "between_seed_sd": _sd(seed_means),
            "note": "dispersao entre seeds, descritiva; nunca usada como erro padrao (plano Sec. 2)",
        }
    return {
        "descriptive_only": True,
        "logistic_n10_is_mean_of_seeds_per_question": True,
        "mean_recall_by_group": table,
        "logistic_n10_seed_dispersion": dispersion,
    }


def hops_stratification(curve: TransferCurve, hops: Mapping[str, int] | None) -> dict[str, object]:
    if hops is None:
        return {
            "available": False,
            "note": "o runner nao forneceu mapa de hops; estratificacao omitida (prereg Sec. 3.1)",
        }
    labels = np.asarray([hops[question] for question in curve.questions])
    strata: dict[str, object] = {}
    for value in sorted(set(labels.tolist())):
        mask = labels == value
        strata[str(value)] = {
            "n_questions": int(mask.sum()),
            "mean_recall_by_group": {
                f"{arm}@{budget}": _finite(float(curve.vector(arm, budget)[mask].mean()))
                for arm in ARMS
                for budget in BUDGETS
            },
            "mean_contrasts": {
                "T2-R1@512": _finite(float((curve.vector(RERANKER_ARM, 512) - curve.vector(TOPK_ARM, 512))[mask].mean())),
                "T3@512": _finite(float((curve.vector(LOGISTIC_ARM, 512) - curve.vector(TOPK_ARM, 512))[mask].mean())),
                **{
                    f"T4@{budget}": _finite(
                        float((curve.vector(SUPERVISED_ARM, budget) - curve.vector(RERANKER_ARM, budget))[mask].mean())
                    )
                    for budget in (256, 512, 1024)
                },
                "T5_gap@512": _finite(float((curve.vector(ORACLE_ARM, 512) - curve.vector(SUPERVISED_ARM, 512))[mask].mean())),
            },
        }
    return {"available": True, "label": EXPLORATORY_LABEL, "no_p_values": True, "strata": strata}


def tx1_table(curve: TransferCurve, reference: HotpotQAReference | None) -> dict[str, object]:
    """TX1 as decided on 2026-09-23: a side-by-side table, never a p-value."""

    topk = _finite(float(curve.vector(TOPK_ARM, 512).mean()))
    reranker = _finite(float(curve.vector(RERANKER_ARM, 512).mean()))
    gain = _finite(float((curve.vector(RERANKER_ARM, 512) - curve.vector(TOPK_ARM, 512)).mean()))
    hotpotqa = None
    difference = None
    if reference is not None:
        hotpotqa = {
            "topk_relevance_at_512": reference.topk_at_512,
            "reranker_topk_at_512": reference.reranker_at_512,
            "gain_at_512": reference.gain_at_512,
        }
        difference = _finite(gain - reference.gain_at_512)
    return {
        "descriptive_only": True,
        "p_value": None,
        "decision": "Eduardo 2026-09-23: TX1 reduzida a tabela descritiva sem p-valor",
        "musique": {
            "n_questions": curve.n_questions,
            "topk_relevance_at_512": topk,
            "reranker_topk_at_512": reranker,
            "gain_at_512": gain,
        },
        "hotpotqa": hotpotqa,
        "gain_difference_musique_minus_hotpotqa": difference,
        "caveat": TX1_CAVEAT,
    }


def exploratory_analysis(
    curve: TransferCurve,
    *,
    bootstrap_replicates: int,
    hops: Mapping[str, int] | None,
    hotpotqa_reference: HotpotQAReference | None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Return the exploratory hypothesis row (T2-part-R3) and the descriptive block."""

    plan = BootstrapPlan.build(curve.n_questions, bootstrap_replicates, seed=EXPLORATORY_SEED)
    contrasts = _paired_contrasts(curve)
    names = tuple(contrasts)
    boot = plan.means(tuple(contrasts[name] for name in names))
    boot_by_name = dict(zip(names, boot))

    r3_name = names[0]
    r3 = contrasts[r3_name]
    r3_p = _centered_upper_p(r3, plan)
    r3_row: dict[str, object] = {
        "family": "exploratory_uncorrected",
        "prediction": "T2-part-R3",
        "budget_tokens": "256_vs_1024",
        "contrast": "(reranker_topk - topk_relevance)@256 - (reranker_topk - topk_relevance)@1024",
        "estimand": "paired_mean_difference_by_question",
        "estimate": _finite(float(r3.mean())),
        "margin": 0.0,
        "alternative": "greater",
        "p_value_raw": r3_p,
        "p_value_holm": "",
        "decision_alpha": EXPLORATORY_ALPHA,
        "verdict": "confirmed" if r3_p <= EXPLORATORY_ALPHA else "not_confirmed",
        "lower_bound": _basic_lower(r3, boot_by_name[r3_name], EXPLORATORY_ALPHA),
        "upper_bound": "",
        "bound_confidence": 1 - EXPLORATORY_ALPHA,
        "bound_method": "basic_uncorrected_exploratory_seed_20260924",
        "source_artifact": "hypothesis_tests.csv",
    }

    t1 = _interval_entry(contrasts[names[1]], boot_by_name[names[1]])
    r2 = _interval_entry(contrasts[names[2]], boot_by_name[names[2]])
    r2["reference"] = R2_ANALOG_REFERENCE
    r2["mean_below_reference"] = bool(r2["estimate"] < R2_ANALOG_REFERENCE)
    paired = {name: _interval_entry(contrasts[name], boot_by_name[name]) for name in names[3:]}

    summary = {
        "label": EXPLORATORY_LABEL,
        "T2_part_R3": {"verdict": r3_row["verdict"], "evidence": r3_row, "label": EXPLORATORY_LABEL},
        "T1_gap_oracle_minus_topk_at_512": {
            **t1,
            "descriptive_only": True,
            "is_a_decision_rule": False,
            "interval": "basic bootstrap 95% two-sided, uncorrected",
        },
        "R2_analog_gap_oracle_minus_reranker_at_512": {
            **r2,
            "descriptive_only": True,
            "is_a_decision_rule": False,
            "interval": "basic bootstrap 95% two-sided, uncorrected",
        },
        "paired_differences_descriptive": {
            "descriptive_only": True,
            "no_hypothesis_test": True,
            "interval": "basic bootstrap 95% two-sided, uncorrected",
            "contrasts": paired,
        },
        "hops_stratification": hops_stratification(curve, hops),
        "TX1": tx1_table(curve, hotpotqa_reference),
        "bootstrap": {
            "seed": EXPLORATORY_SEED,
            "replicates": bootstrap_replicates,
            "separate_from_confirmatory_matrix": True,
        },
    }
    return [r3_row], summary


__all__ = [
    "EXPLORATORY_ALPHA",
    "EXPLORATORY_SEED",
    "HotpotQAReference",
    "R2_ANALOG_REFERENCE",
    "descriptive_table",
    "exploratory_analysis",
    "hops_stratification",
    "tx1_table",
]
