"""Pure, pre-registered statistics for the Item-12 reranker experiment.

The CLI owns provenance and file publication.  This module owns only validated
vectors and the decisions frozen in ``stats_item12_plano_pre_run_2026-09-22``.
Keeping the two apart lets tests exercise every boundary without reading real
experimental artefacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import binomtest

from fuzzy_context.experiments import FAMILY_BUDGETS
from fuzzy_context.experiments.reranker import ALL_BUDGETS, ARMS

# ARMS and the budget tuples are the single frozen source of truth declared in
# ``experiments/reranker.py`` (which itself sources FAMILY_BUDGETS from
# ``experiments/__init__.py``). This module must never redeclare the matrix;
# it only imports it, so a change to the design can only happen in one place.

BOOTSTRAP_SEED = 20260922
DEFAULT_BOOTSTRAP_REPLICATES = 10_000
ALPHA = 0.05
R1_MARGIN = 0.10
R2_MARGIN = 0.08
R4_MARGIN = 0.02
R4_BRANCH_ALPHA = ALPHA / 2
BOUNDARY_ATOL = 1e-12

# Pre-registered descriptive-only range for R1 (Sec. 4 of the preregistration:
# "espero o reranker_topk entre 0,92 e 0,97 em 512"). S2 of the frozen plan is
# explicit that this range is a diagnostic, never a second decision rule: R1's
# verdict comes exclusively from the Holm-adjusted p-value computed above.
R1_EXPECTED_RANGE_LOW = 0.92
R1_EXPECTED_RANGE_HIGH = 0.97


@dataclass(frozen=True, slots=True)
class ValidatedRerankerCurve:
    """Question-aligned recall vectors, one for every arm/budget group.

    S1 requires every vector to be aligned by ``question_id`` in strictly
    ascending lexicographic order before it reaches the shared bootstrap index
    matrix. This constructor refuses an unordered ``questions`` sequence
    instead of silently sorting it, so the caller (the future CLI) must do the
    ordering itself and this contract only certifies it.
    """

    questions: tuple[str, ...]
    groups: Mapping[tuple[str, int], np.ndarray]

    def __post_init__(self) -> None:
        if not self.questions or len(set(self.questions)) != len(self.questions):
            raise ValueError("questions must be a non-empty unique sequence")
        if list(self.questions) != sorted(self.questions):
            raise ValueError(
                "questions must be sorted in strictly ascending lexicographic "
                "order (S1 alignment contract)"
            )
        expected = {(arm, budget) for arm in ARMS for budget in ALL_BUDGETS}
        if set(self.groups) != expected:
            missing = sorted(expected - set(self.groups))
            extra = sorted(set(self.groups) - expected)
            raise ValueError(f"curve groups differ from the frozen matrix; missing={missing}, extra={extra}")
        for key, values in self.groups.items():
            vector = np.asarray(values, dtype=float)
            if vector.shape != (len(self.questions),):
                raise ValueError(f"group {key!r} is not aligned to every question")
            if np.any(~np.isfinite(vector)) or np.any((vector < 0) | (vector > 1)):
                raise ValueError(f"group {key!r} contains recall outside [0,1]")

    def vector(self, arm: str, budget: int) -> np.ndarray:
        return np.asarray(self.groups[(arm, budget)], dtype=float)


@dataclass(frozen=True, slots=True)
class BootstrapPlan:
    """The one conceptual index matrix shared by R1--R4."""

    indices: np.ndarray

    @classmethod
    def build(
        cls, n_questions: int, replicates: int, *, seed: int = BOOTSTRAP_SEED
    ) -> "BootstrapPlan":
        """Draw the ``[replicates, n_questions]`` question-index matrix.

        ``seed`` defaults to the frozen Item-12 seed, so every Item-12 call is
        unchanged; later plans (Item 13: 20260923 / 20260924) pass their own.
        """
        if n_questions <= 0 or replicates <= 0:
            raise ValueError("bootstrap dimensions must be positive")
        if n_questions > np.iinfo(np.uint16).max:
            raise ValueError("question count exceeds uint16 bootstrap representation")
        rng = np.random.default_rng(seed)
        indices = np.empty((replicates, n_questions), dtype=np.uint16)
        offset = 0
        while offset < replicates:
            width = min(128, replicates - offset)
            indices[offset : offset + width] = rng.integers(
                0, n_questions, size=(width, n_questions), endpoint=False
            )
            offset += width
        return cls(indices)

    @property
    def replicates(self) -> int:
        return int(self.indices.shape[0])

    def means(self, vectors: Sequence[np.ndarray]) -> np.ndarray:
        matrix = np.stack([np.asarray(vector, dtype=float) for vector in vectors])
        if matrix.ndim != 2 or matrix.shape[1] != self.indices.shape[1]:
            raise ValueError("bootstrap vectors are not aligned to the shared index matrix")
        result = np.empty((len(matrix), self.replicates), dtype=float)
        offset = 0
        while offset < self.replicates:
            stop = min(offset + 128, self.replicates)
            block = self.indices[offset:stop]
            for row, vector in enumerate(matrix):
                result[row, offset:stop] = vector[block].mean(axis=1)
            offset = stop
        return result


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.any(~np.isfinite(values)):
        raise ValueError("Holm requires a finite non-empty vector")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must lie in [0,1]")
    order = np.argsort(values, kind="stable")
    ranked = values[order]
    adjusted_ranked = np.maximum.accumulate(
        [(len(values) - index) * value for index, value in enumerate(ranked)]
    )
    adjusted_ranked = np.minimum(adjusted_ranked, 1.0)
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    return adjusted.tolist()


def _centered_upper_p(oriented: np.ndarray, bootstrap: BootstrapPlan) -> float:
    """Test H0: mean(oriented)<=0 against a strictly positive mean.

    Before centering, any entry within ``BOUNDARY_ATOL`` (1e-12) of exact zero
    is snapped to 0.0. This is float64 hygiene, not a statistical adjustment:
    S1 states "igualdade pertence a nula", so a question whose contrast is
    mathematically tied to the margin (``x_i == delta``) must contribute an
    oriented value of exactly zero. Recall is a ratio of small integers
    (gold paragraphs found / gold paragraphs total) and margins such as 0.10
    or 0.08 are not exactly representable in binary floating point, so a
    mathematical tie can arrive as a value like -5.5e-17 instead of 0.0 after
    subtraction. Left unsnapped, that residue would be misclassified as a
    strict sign and would nudge both the observed statistic and the bootstrap
    null by an amount far below any real recall increment (the smallest
    possible non-zero recall difference over ``N=3689`` questions is on the
    order of 1e-4). The tolerance is fixed at 1e-12, many orders of magnitude
    below that increment, so it can only ever absorb floating-point rounding
    noise around an exact tie -- it cannot reclassify two contrasts that are
    genuinely different. See
    ``test_centered_upper_p_boundary_snap_only_absorbs_floating_noise`` for the
    regression that pins this down.
    """

    values = np.asarray(oriented, dtype=float).copy()
    values[np.isclose(values, 0.0, rtol=0.0, atol=BOUNDARY_ATOL)] = 0.0
    observed = float(values.mean())
    centered = values - observed
    null_statistics = bootstrap.means((centered,))[0]
    return float((1 + np.count_nonzero(null_statistics >= observed)) / (bootstrap.replicates + 1))


def _basic_lower(values: np.ndarray, bootstrap_means: np.ndarray, alpha: float) -> float:
    estimate = float(np.mean(values))
    errors = bootstrap_means - estimate
    return float(estimate - np.quantile(errors, 1 - alpha, method="higher"))


def _basic_upper(values: np.ndarray, bootstrap_means: np.ndarray, alpha: float) -> float:
    estimate = float(np.mean(values))
    errors = bootstrap_means - estimate
    return float(estimate - np.quantile(errors, alpha, method="lower"))


@dataclass(frozen=True, slots=True)
class TernaryMarginResult:
    """Outcome of the S3 ternary rule (IUT confirmation / Holm refutation).

    One entry per contrast (budget), in the order the vectors were given.
    """

    verdict: str
    confirm_p_raw: tuple[float, ...]
    refute_p_raw: tuple[float, ...]
    refute_p_holm: tuple[float, ...]
    confirm_upper: tuple[float, ...]
    refute_lower: tuple[float, ...]


def ternary_margin_test(
    vectors: Sequence[np.ndarray],
    bootstrap: BootstrapPlan,
    *,
    margin: float,
    branch_alpha: float,
    label: str,
) -> TernaryMarginResult:
    """S3 of the Item-12 plan, reused verbatim by T4 of the Item-13 plan.

    Confirmation (IUT, no correction): every basic upper bound at level
    ``1 - branch_alpha`` is strictly below ``margin``.  Refutation (Holm over
    ``m = len(vectors)``): some Holm-adjusted p-value of ``H0: mean <= margin``
    is ``<= branch_alpha``.  Lower bounds are Bonferroni-simultaneous at
    ``1 - branch_alpha / m``.  Both branches firing is an internal error.
    """

    boot = bootstrap.means(vectors)
    confirm_raw = [_centered_upper_p(margin - values, bootstrap) for values in vectors]
    refute_raw = [_centered_upper_p(values - margin, bootstrap) for values in vectors]
    refute_holm = holm_adjust(refute_raw)
    confirm_upper = [
        _basic_upper(values, means, branch_alpha) for values, means in zip(vectors, boot)
    ]
    refute_lower = [
        _basic_lower(values, means, branch_alpha / len(vectors))
        for values, means in zip(vectors, boot)
    ]
    confirmed = all(bound < margin - BOUNDARY_ATOL for bound in confirm_upper)
    refuted = any(p_value <= branch_alpha for p_value in refute_holm)
    if confirmed and refuted:
        raise RuntimeError(f"{label} confirmation and refutation both fired")
    verdict = "confirmed" if confirmed else "refuted" if refuted else "indeterminate"
    return TernaryMarginResult(
        verdict=verdict,
        confirm_p_raw=tuple(confirm_raw),
        refute_p_raw=tuple(refute_raw),
        refute_p_holm=tuple(refute_holm),
        confirm_upper=tuple(confirm_upper),
        refute_lower=tuple(refute_lower),
    )


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("analysis produced a non-finite scalar")
    return value


def analyze(
    curve: ValidatedRerankerCurve,
    *,
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Return hypothesis rows and the structured R1--R5 summary."""

    bootstrap = BootstrapPlan.build(len(curve.questions), bootstrap_replicates)
    topk_256 = curve.vector("topk_relevance", 256)
    topk_512 = curve.vector("topk_relevance", 512)
    topk_1024 = curve.vector("topk_relevance", 1024)
    reranker_256 = curve.vector("reranker_topk", 256)
    reranker_512 = curve.vector("reranker_topk", 512)
    reranker_1024 = curve.vector("reranker_topk", 1024)
    oracle_512 = curve.vector("oracle_ceiling", 512)

    main_vectors = (
        reranker_512 - topk_512,
        oracle_512 - reranker_512,
        (reranker_256 - topk_256) - (reranker_1024 - topk_1024),
    )
    main_oriented = (
        main_vectors[0] - R1_MARGIN,
        R2_MARGIN - main_vectors[1],
        main_vectors[2],
    )
    main_raw = [_centered_upper_p(values, bootstrap) for values in main_oriented]
    main_holm = holm_adjust(main_raw)
    main_boot = bootstrap.means(main_vectors)
    bonferroni_alpha = ALPHA / 3
    main_bounds = (
        ("lower", _basic_lower(main_vectors[0], main_boot[0], bonferroni_alpha)),
        ("upper", _basic_upper(main_vectors[1], main_boot[1], bonferroni_alpha)),
        ("lower", _basic_lower(main_vectors[2], main_boot[2], bonferroni_alpha)),
    )

    rows: list[dict[str, object]] = []
    main_specs = (
        ("R1", "reranker_topk - topk_relevance @512", R1_MARGIN, "greater"),
        ("R2", "oracle_ceiling - reranker_topk @512", R2_MARGIN, "less"),
        ("R3", "gain_256 - gain_1024", 0.0, "greater"),
    )
    summary: dict[str, object] = {"metric": "gold-paragraph recall; not task accuracy"}
    for index, ((prediction, contrast, margin, alternative), values) in enumerate(
        zip(main_specs, main_vectors)
    ):
        bound_name, bound_value = main_bounds[index]
        row = {
            "prediction": prediction,
            "budget_tokens": "512" if prediction in {"R1", "R2"} else "256_vs_1024",
            "contrast": contrast,
            "estimand": "paired_mean_difference_by_question",
            "estimate": _finite(float(values.mean())),
            "margin": margin,
            "alternative": alternative,
            "p_value_raw": main_raw[index],
            "p_value_holm": main_holm[index],
            "decision_alpha": ALPHA,
            "verdict": "confirmed" if main_holm[index] <= ALPHA else "not_confirmed",
            "lower_bound": bound_value if bound_name == "lower" else "",
            "upper_bound": bound_value if bound_name == "upper" else "",
            "bound_confidence": 1 - bonferroni_alpha,
            "bound_method": "bonferroni_basic",
            "source_artifact": "hypothesis_tests.csv",
        }
        rows.append(row)
        summary[prediction] = {
            "verdict": row["verdict"],
            "evidence": row,
        }

    r4_vectors = tuple(
        curve.vector("reranker_plus_supervised", budget)
        - curve.vector("reranker_topk", budget)
        for budget in FAMILY_BUDGETS
    )
    r4 = ternary_margin_test(
        r4_vectors, bootstrap, margin=R4_MARGIN, branch_alpha=R4_BRANCH_ALPHA, label="R4"
    )
    confirm_raw = r4.confirm_p_raw
    refute_raw = r4.refute_p_raw
    refute_holm = r4.refute_p_holm
    confirm_upper = r4.confirm_upper
    refute_lower = r4.refute_lower
    r4_verdict = r4.verdict
    r4_evidence: list[dict[str, object]] = []
    for index, budget in enumerate(FAMILY_BUDGETS):
        row = {
            "prediction": "R4",
            "budget_tokens": budget,
            "contrast": "reranker_plus_supervised - reranker_topk",
            "estimand": "paired_mean_difference_by_question",
            "estimate": _finite(float(r4_vectors[index].mean())),
            "margin": R4_MARGIN,
            "alternative": "ternary: less(IUT) / greater(Holm)",
            "p_value_raw": confirm_raw[index],
            "p_value_holm": "",
            "p_value_refute_raw": refute_raw[index],
            "p_value_refute_holm": refute_holm[index],
            "decision_alpha": R4_BRANCH_ALPHA,
            "verdict": r4_verdict,
            "lower_bound": refute_lower[index],
            "upper_bound": confirm_upper[index],
            "bound_confidence": "0.975 upper IUT; 0.9916666666666667 lower Bonferroni",
            "bound_method": "IUT_basic_upper; bonferroni_basic_lower",
            "source_artifact": "hypothesis_tests.csv",
        }
        rows.append(row)
        r4_evidence.append(row)
    summary["R4"] = {
        "verdict": r4_verdict,
        "margin": R4_MARGIN,
        "branch_alpha": R4_BRANCH_ALPHA,
        "evidence": r4_evidence,
    }

    gap = oracle_512 - reranker_512
    if np.any(gap < 0):
        raise ValueError("oracle_ceiling is below reranker_topk for at least one question")
    positive = int(np.count_nonzero(gap > 0))
    r5_verdict = "confirmed" if positive else "refuted"
    sign_p = float(binomtest(positive, len(gap), 0.5, alternative="greater").pvalue)
    r5_row = {
        "prediction": "R5",
        "budget_tokens": 512,
        "contrast": "oracle_ceiling - reranker_topk",
        "estimand": "frozen-test exact saturation",
        "estimate": _finite(float(gap.mean())),
        "margin": 0.0,
        "alternative": "deterministic pointwise equality",
        "p_value_raw": "",
        "p_value_holm": "",
        "decision_alpha": "",
        "verdict": r5_verdict,
        "lower_bound": "",
        "upper_bound": "",
        "bound_confidence": "",
        "bound_method": "none; zero boundary is degenerate",
        "positive_gap_questions": positive,
        "positive_gap_proportion": positive / len(gap),
        "sign_p_value_descriptive": sign_p,
        "source_artifact": "hypothesis_tests.csv",
    }
    rows.append(r5_row)
    summary["R5"] = {
        "verdict": r5_verdict,
        "rule": "refuted only if every frozen-test pointwise gap is exactly zero",
        "evidence": r5_row,
        "population_inference": False,
    }
    # Descriptive-only additions (plan/preregistration reporting requirements,
    # not new decision rules): mean recall per (arm, budget) group, and the R1
    # diagnostic against the preregistered 0.92-0.97 range. Neither touches any
    # verdict, p-value, or bound computed above.
    mean_recall_by_group = {
        f"{arm}@{budget}": _finite(float(curve.vector(arm, budget).mean()))
        for arm in ARMS
        for budget in ALL_BUDGETS
    }
    r1_mean_at_512 = _finite(float(reranker_512.mean()))
    summary["descriptive"] = {
        "mean_recall_by_group": mean_recall_by_group,
        "R1_range_diagnostic": {
            "descriptive_only": True,
            "is_a_decision_rule": False,
            "note": (
                "S2: a faixa 0,92-0,97 e diagnostico descritivo pre-registrado; "
                "o veredito de R1 vem exclusivamente do p-valor Holm."
            ),
            "mean_reranker_topk_at_512": r1_mean_at_512,
            "expected_range": [R1_EXPECTED_RANGE_LOW, R1_EXPECTED_RANGE_HIGH],
            "within_expected_range": bool(
                R1_EXPECTED_RANGE_LOW <= r1_mean_at_512 <= R1_EXPECTED_RANGE_HIGH
            ),
        },
    }
    summary["bootstrap"] = {
        "replicates": bootstrap_replicates,
        "seed": BOOTSTRAP_SEED,
        "shared_index_matrix": True,
    }
    return rows, summary


__all__ = [
    "ALPHA",
    "ALL_BUDGETS",
    "ARMS",
    "BOOTSTRAP_SEED",
    "BootstrapPlan",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "FAMILY_BUDGETS",
    "R1_EXPECTED_RANGE_HIGH",
    "R1_EXPECTED_RANGE_LOW",
    "R1_MARGIN",
    "R2_MARGIN",
    "R4_MARGIN",
    "TernaryMarginResult",
    "ValidatedRerankerCurve",
    "analyze",
    "holm_adjust",
    "ternary_margin_test",
]
