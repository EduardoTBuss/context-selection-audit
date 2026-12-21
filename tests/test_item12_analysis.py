"""Synthetic regression tests for the frozen Item-12 statistical plan."""

from __future__ import annotations

import numpy as np
import pytest

from fuzzy_context.experiments import reranker as reranker_design
from fuzzy_context.experiments import reranker_analysis
from fuzzy_context.experiments.reranker_analysis import (
    ALL_BUDGETS,
    ARMS,
    BOOTSTRAP_SEED,
    BOUNDARY_ATOL,
    BootstrapPlan,
    ValidatedRerankerCurve,
    analyze,
    holm_adjust,
)


def synthetic_curve(*, r4_gap: float = 0.005, saturated: bool = False) -> ValidatedRerankerCurve:
    n = 80
    questions = tuple(f"q-{index:03d}" for index in range(n))
    values: dict[tuple[str, int], np.ndarray] = {}
    reranker_by_budget = {256: 0.80, 512: 0.70, 1024: 0.60, 2048: 0.56}
    for budget in ALL_BUDGETS:
        topk = np.full(n, 0.50)
        reranker = np.full(n, reranker_by_budget[budget])
        oracle = np.full(n, 0.90)
        if budget == 512:
            oracle = reranker.copy() if saturated else np.full(n, 0.74)
        values[("topk_relevance", budget)] = topk
        values[("reranker_topk", budget)] = reranker
        values[("oracle_ceiling", budget)] = oracle
        values[("reranker_plus_supervised", budget)] = np.clip(
            reranker + r4_gap, 0, 1
        )
    return ValidatedRerankerCurve(questions, values)


def rows_by_prediction(rows: list[dict[str, object]], prediction: str):
    return [row for row in rows if row["prediction"] == prediction]


def test_bootstrap_plan_is_deterministic_and_uses_one_shared_matrix() -> None:
    first = BootstrapPlan.build(17, 33)
    second = BootstrapPlan.build(17, 33)
    assert BOOTSTRAP_SEED == 20260922
    assert first.indices.dtype == np.uint16
    assert np.array_equal(first.indices, second.indices)
    assert np.array_equal(first.means((np.arange(17),)), second.means((np.arange(17),)))


def test_holm_is_canonical_and_stable_across_ties() -> None:
    assert holm_adjust([0.01, 0.03, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    with pytest.raises(ValueError, match="finite"):
        holm_adjust([float("nan")])
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        holm_adjust([1.1])


def test_all_predictions_confirm_on_a_clear_synthetic_case() -> None:
    rows, summary = analyze(synthetic_curve(), bootstrap_replicates=199)
    assert len(rows) == 7
    assert [summary[name]["verdict"] for name in ("R1", "R2", "R3", "R4", "R5")] == [
        "confirmed",
        "confirmed",
        "confirmed",
        "confirmed",
        "confirmed",
    ]
    assert all(float(rows_by_prediction(rows, name)[0]["p_value_holm"]) <= 0.05 for name in ("R1", "R2", "R3"))
    assert summary["R5"]["population_inference"] is False
    assert rows_by_prediction(rows, "R5")[0]["positive_gap_questions"] == 80


def test_r4_confirmation_is_strict_at_the_point_zero_two_boundary() -> None:
    curve = synthetic_curve()
    groups = dict(curve.groups)
    for budget in (256, 512, 1024):
        groups[("reranker_topk", budget)] = np.zeros(len(curve.questions))
        groups[("reranker_plus_supervised", budget)] = np.full(len(curve.questions), 0.02)
    groups[("oracle_ceiling", 512)] = np.full(len(curve.questions), 0.04)
    boundary = ValidatedRerankerCurve(curve.questions, groups)
    _rows, summary = analyze(boundary, bootstrap_replicates=199)
    assert summary["R4"]["verdict"] == "indeterminate"


def test_r4_refutation_uses_holm_in_the_opposite_direction() -> None:
    rows, summary = analyze(synthetic_curve(r4_gap=0.05), bootstrap_replicates=199)
    assert summary["R4"]["verdict"] == "refuted"
    evidence = rows_by_prediction(rows, "R4")
    assert all(float(row["p_value_refute_holm"]) <= 0.025 for row in evidence)
    assert all(float(row["upper_bound"]) > 0.02 for row in evidence)


def test_r5_is_exact_saturation_not_a_bootstrap_test() -> None:
    rows, summary = analyze(synthetic_curve(saturated=True), bootstrap_replicates=199)
    row = rows_by_prediction(rows, "R5")[0]
    assert summary["R5"]["verdict"] == "refuted"
    assert row["positive_gap_questions"] == 0
    assert row["estimate"] == 0.0
    assert row["p_value_raw"] == ""
    assert "degenerate" in str(row["bound_method"])


def test_oracle_below_reranker_invalidates_r5() -> None:
    curve = synthetic_curve()
    groups = dict(curve.groups)
    groups[("oracle_ceiling", 512)] = np.full(len(curve.questions), 0.69)
    invalid = ValidatedRerankerCurve(curve.questions, groups)
    with pytest.raises(ValueError, match="oracle_ceiling is below"):
        analyze(invalid, bootstrap_replicates=99)


def test_curve_contract_requires_all_sixteen_aligned_groups() -> None:
    curve = synthetic_curve()
    groups = dict(curve.groups)
    groups.pop((ARMS[0], ALL_BUDGETS[0]))
    with pytest.raises(ValueError, match="frozen matrix"):
        ValidatedRerankerCurve(curve.questions, groups)


def test_arms_and_budgets_are_sourced_from_the_frozen_design_module() -> None:
    """S1/point-7: reranker_analysis must import, never redeclare, the matrix."""

    assert ARMS is reranker_design.ARMS
    assert ALL_BUDGETS is reranker_design.ALL_BUDGETS


def test_bootstrap_plan_blocks_match_one_shot_for_the_full_question_count() -> None:
    """Cheap regression for the S1 block-vs-one-shot equivalence.

    ``BootstrapPlan.build`` fills rows in chunks of 128. ``B=300`` at
    ``n=3689`` (the frozen test-split size) forces a 128+128+44 split that
    does not evenly divide the block width, which is exactly the case that
    could reveal a cross-call RNG-state discrepancy if one existed. This is
    the cheap, permanent counterpart to the one-off full-scale
    (B=10000, n=3689) bit-identity check recorded in the audit report.
    """

    n_questions = 3689
    replicates = 300
    plan = BootstrapPlan.build(n_questions, replicates)
    one_shot_rng = np.random.default_rng(BOOTSTRAP_SEED)
    one_shot = one_shot_rng.integers(
        0, n_questions, size=(replicates, n_questions), endpoint=False
    ).astype(np.uint16)
    assert np.array_equal(plan.indices, one_shot)


def test_centered_upper_p_matches_the_plan_formula_by_hand() -> None:
    """Hand-computed cross-check of S1's y/Tobs/y0/Tb/p pipeline.

    oriented = [0.5, 0.25, 0.0, -0.25] (already s*(x-delta)), so
    Tobs = mean(oriented) = 0.125 and centered = [0.375, 0.125, -0.125, -0.375].
    A hand-picked 3-replicate index matrix gives Tb = [0.375, -0.375, 0.0],
    of which only the first is >= Tobs, so p = (1 + 1) / (3 + 1) = 0.5.
    """

    oriented = np.array([0.5, 0.25, 0.0, -0.25])
    hand_indices = np.array([[0, 0, 0, 0], [3, 3, 3, 3], [0, 1, 2, 3]], dtype=np.uint16)
    plan = BootstrapPlan(hand_indices)
    assert reranker_analysis._centered_upper_p(oriented, plan) == pytest.approx(0.5)


def test_centered_upper_p_boundary_snap_only_absorbs_floating_noise() -> None:
    """Point-2: the |v|<=1e-12 snap is float hygiene, not a data adjustment.

    A value within BOUNDARY_ATOL of zero is treated as an exact tie (the plan
    already assigns equality to the null); a value orders of magnitude larger,
    such as 1e-6, sits far outside any plausible floating-point residue from
    subtracting a decimal margin and must not be touched.
    """

    values = np.array([1e-13, 1e-6, 0.05, -0.05])
    mask = np.isclose(values, 0.0, rtol=0.0, atol=BOUNDARY_ATOL)
    assert mask.tolist() == [True, False, False, False]

    plan = BootstrapPlan.build(len(values), 199)
    snapped = values.copy()
    snapped[0] = 0.0
    assert reranker_analysis._centered_upper_p(
        values, plan
    ) == reranker_analysis._centered_upper_p(snapped, plan)


def test_curve_rejects_questions_out_of_lexicographic_order() -> None:
    """S1: vectors must be aligned by question_id in ascending lexicographic
    order; an unordered sequence must be refused, not silently sorted."""

    curve = synthetic_curve()
    shuffled = tuple(reversed(curve.questions))
    with pytest.raises(ValueError, match="ascending lexicographic"):
        ValidatedRerankerCurve(shuffled, curve.groups)


def test_descriptive_mean_recall_by_group_covers_all_sixteen_groups() -> None:
    curve = synthetic_curve()
    _rows, summary = analyze(curve, bootstrap_replicates=199)
    mean_recall = summary["descriptive"]["mean_recall_by_group"]
    assert len(mean_recall) == 16
    for arm in ARMS:
        for budget in ALL_BUDGETS:
            assert mean_recall[f"{arm}@{budget}"] == pytest.approx(
                float(curve.vector(arm, budget).mean())
            )


def test_descriptive_r1_range_diagnostic_is_labelled_and_does_not_move_r1() -> None:
    curve = synthetic_curve()  # reranker_topk@512 = 0.70, outside [0.92, 0.97]
    rows, summary = analyze(curve, bootstrap_replicates=199)
    diagnostic = summary["descriptive"]["R1_range_diagnostic"]
    assert diagnostic["descriptive_only"] is True
    assert diagnostic["is_a_decision_rule"] is False
    assert diagnostic["expected_range"] == [0.92, 0.97]
    assert diagnostic["mean_reranker_topk_at_512"] == pytest.approx(0.70)
    assert diagnostic["within_expected_range"] is False
    # R1's verdict is unaffected: it still confirms on the same clear case as
    # the baseline synthetic curve regression above.
    r1_row = rows_by_prediction(rows, "R1")[0]
    assert summary["R1"]["verdict"] == "confirmed" == r1_row["verdict"]


def test_descriptive_r1_range_diagnostic_flags_in_range_case() -> None:
    curve = synthetic_curve()
    groups = dict(curve.groups)
    groups[("reranker_topk", 512)] = np.full(len(curve.questions), 0.95)
    groups[("oracle_ceiling", 512)] = np.full(len(curve.questions), 0.99)
    in_range = ValidatedRerankerCurve(curve.questions, groups)
    _rows, summary = analyze(in_range, bootstrap_replicates=199)
    diagnostic = summary["descriptive"]["R1_range_diagnostic"]
    assert diagnostic["within_expected_range"] is True
