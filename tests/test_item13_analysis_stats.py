"""C2 statistics: every verdict, seed averaging, shared matrix, MDE, descriptive blocks."""

from __future__ import annotations

import json

import numpy as np
import pytest

from fuzzy_context.experiments import reranker_analysis
from fuzzy_context.experiments.reranker_analysis import (
    BOOTSTRAP_SEED,
    BootstrapPlan,
    holm_adjust,
    ternary_margin_test,
)
from fuzzy_context.experiments.transfer_analysis import (
    CONFIRMATORY_SEED,
    PLAN_REFERENCE_N,
    PROXY_SD,
    STATUS_COMPLETED,
    TransferOutcome,
    evaluate_transfer_run,
    minimum_detectable_effect,
)
from fuzzy_context.experiments.transfer_contract import (
    CURVE_COLUMNS,
    HOPS_COLUMNS,
    LOGISTIC_SEEDS,
    THEOREM_DEAD_RULES,
)
from fuzzy_context.experiments.transfer_exploratory import EXPLORATORY_SEED, HotpotQAReference
from item13_synthetic import SMALL_B, SMALL_FLOOR, SyntheticDesign, base_design, census_payload, hops_rows


def run(design: SyntheticDesign, *, hops=None, reference=None, replicates: int = SMALL_B) -> TransferOutcome:
    outcome = evaluate_transfer_run(
        curve_header=CURVE_COLUMNS,
        curve_rows=design.rows(),
        expected_questions=design.n,
        census_payload=census_payload(),
        declared_dead_set=THEOREM_DEAD_RULES,
        hops_header=HOPS_COLUMNS if hops is not None else None,
        hops_rows=hops,
        hotpotqa_reference=reference,
        min_eval_questions=SMALL_FLOOR,
        bootstrap_replicates=replicates,
    )
    assert outcome.status == STATUS_COMPLETED, outcome.summary
    return outcome


def rows_of(outcome: TransferOutcome, prediction: str) -> list[dict[str, object]]:
    return [row for row in outcome.hypothesis_rows if row["prediction"] == prediction]


def verdicts(outcome: TransferOutcome) -> dict[str, str]:
    summary = outcome.summary
    return {
        "T2-R1": summary["family_A"]["T2-R1"]["verdict"],
        "T3": summary["family_A"]["T3"]["verdict"],
        "T4": summary["T4"]["verdict"],
        "T5": summary["T5"]["verdict"],
        "T2-part-R3": summary["exploratory"]["T2_part_R3"]["verdict"],
    }


def test_hotpotqa_pattern_replicates_on_the_base_design() -> None:
    outcome = run(base_design())
    assert verdicts(outcome) == {
        "T2-R1": "confirmed",
        "T3": "confirmed",
        "T4": "refuted",
        "T5": "confirmed",
        "T2-part-R3": "confirmed",
    }
    assert [row["prediction"] for row in outcome.hypothesis_rows] == [
        "T2-R1", "T3", "T4", "T4", "T4", "T5", "T2-part-R3",
    ]
    assert [row["family"] for row in outcome.hypothesis_rows] == [
        "A", "A", "B", "B", "B", "T5_deterministic", "exploratory_uncorrected",
    ]


def test_family_a_not_confirmed_when_gains_vanish() -> None:
    design = base_design()
    design.set("reranker_topk", 512, design.get("topk_relevance", 512))
    design.set_logistic(512, design.get("topk_relevance", 512))
    outcome = run(design)
    assert verdicts(outcome)["T2-R1"] == "not_confirmed"
    assert verdicts(outcome)["T3"] == "not_confirmed"
    for row in rows_of(outcome, "T2-R1") + rows_of(outcome, "T3"):
        assert row["estimate"] == 0.0 and row["p_value_holm"] == 1.0


def test_family_a_is_holm_m2_on_the_shared_confirmatory_matrix() -> None:
    design = base_design()
    outcome = run(design)
    plan = BootstrapPlan.build(design.n, SMALL_B, seed=CONFIRMATORY_SEED)
    topk = design.get("topk_relevance", 512)
    logistic_mean = np.mean([design.get("logistic_n10", 512, s) for s in LOGISTIC_SEEDS], axis=0)
    raw = [
        reranker_analysis._centered_upper_p(design.get("reranker_topk", 512) - topk, plan),
        reranker_analysis._centered_upper_p(logistic_mean - topk, plan),
    ]
    rows = rows_of(outcome, "T2-R1") + rows_of(outcome, "T3")
    assert [row["p_value_raw"] for row in rows] == raw
    assert [row["p_value_holm"] for row in rows] == holm_adjust(raw)
    assert all(row["bound_confidence"] == 0.975 for row in rows)
    assert outcome.summary["bootstrap"]["confirmatory"]["seed"] == 20260923


def test_logistic_seeds_are_averaged_per_question_before_the_contrast() -> None:
    design = base_design()
    topk = design.get("topk_relevance", 512)
    for seed in LOGISTIC_SEEDS:
        design.set("logistic_n10", 512, topk, seed)
    design.set("logistic_n10", 512, topk + 0.5, 11)  # one seed far above, four at topk
    outcome = run(design)
    (row,) = rows_of(outcome, "T3")
    assert row["estimate"] == pytest.approx(0.1)  # mean over seeds of (+0.5, 0, 0, 0, 0)
    plan = BootstrapPlan.build(design.n, SMALL_B, seed=CONFIRMATORY_SEED)
    averaged = np.full(design.n, 0.1)
    assert row["p_value_raw"] == reranker_analysis._centered_upper_p(averaged, plan)
    # the unit of resampling is the question, never question x seed
    assert outcome.summary["n_questions"] == design.n
    dispersion = outcome.summary["descriptive"]["logistic_n10_seed_dispersion"]["512"]
    assert dispersion["per_seed_mean_recall"]["11"] == pytest.approx(float(topk.mean()) + 0.5)
    assert dispersion["between_seed_sd"] > 0


def test_t4_confirmed_when_the_supervised_arm_adds_nothing() -> None:
    design = base_design()
    for budget in (256, 512, 1024):
        design.set("reranker_plus_supervised", budget, design.get("reranker_topk", budget))
    outcome = run(design)
    assert verdicts(outcome)["T4"] == "confirmed"
    assert all(float(row["upper_bound"]) < 0.02 for row in rows_of(outcome, "T4"))


def test_t4_refuted_uses_holm_m3_at_0025() -> None:
    outcome = run(base_design())
    evidence = rows_of(outcome, "T4")
    assert [row["budget_tokens"] for row in evidence] == [256, 512, 1024]
    assert any(float(row["p_value_refute_holm"]) <= 0.025 for row in evidence)
    assert outcome.summary["T4"]["margin"] == 0.02
    assert outcome.summary["T4"]["branch_alpha"] == 0.025


def test_t4_indeterminate_at_the_margin() -> None:
    design = base_design()
    index = np.arange(design.n)
    # paired gain 0 / 0.04 alternating: mean sits on the 0.02 margin, so the IUT
    # upper bound cannot fall below it and the Holm refutation cannot reject.
    for budget in (256, 512, 1024):
        gain = np.where(index % 2 == 0, 0.0, 0.04)
        design.set("reranker_plus_supervised", budget, design.get("reranker_topk", budget) + gain)
    outcome = run(design)
    assert verdicts(outcome)["T4"] == "indeterminate"


def test_t4_rows_reuse_the_item12_ternary_rule_verbatim() -> None:
    design = base_design()
    outcome = run(design)
    plan = BootstrapPlan.build(design.n, SMALL_B, seed=CONFIRMATORY_SEED)
    vectors = tuple(
        design.get("reranker_plus_supervised", b) - design.get("reranker_topk", b) for b in (256, 512, 1024)
    )
    expected = ternary_margin_test(vectors, plan, margin=0.02, branch_alpha=0.025, label="T4")
    rows = rows_of(outcome, "T4")
    assert tuple(row["upper_bound"] for row in rows) == expected.confirm_upper
    assert tuple(row["lower_bound"] for row in rows) == expected.refute_lower
    assert tuple(row["p_value_refute_holm"] for row in rows) == expected.refute_p_holm


def test_t5_refuted_only_when_every_gap_is_zero() -> None:
    design = base_design()
    design.set("oracle_ceiling", 512, design.get("reranker_plus_supervised", 512))
    outcome = run(design)
    (row,) = rows_of(outcome, "T5")
    assert verdicts(outcome)["T5"] == "refuted"
    assert row["positive_gap_questions"] == 0 and row["estimate"] == 0.0
    assert row["p_value_raw"] == "" and "degenerate" in str(row["bound_method"])


def test_t5_confirmed_by_a_single_positive_gap_binomial_is_descriptive() -> None:
    design = base_design()
    oracle = design.get("reranker_plus_supervised", 512).copy()
    oracle[0] = min(1.0, oracle[0] + 0.25)
    design.set("oracle_ceiling", 512, oracle)
    outcome = run(design)
    (row,) = rows_of(outcome, "T5")
    assert verdicts(outcome)["T5"] == "confirmed"
    assert row["positive_gap_questions"] == 1
    assert row["sign_p_value_descriptive"] > 0.5  # the binomial does not decide
    assert outcome.summary["T5"]["population_inference"] is False


def test_exploratory_r3_not_confirmed_without_interaction() -> None:
    design = base_design()
    design.set("reranker_topk", 1024, design.get("topk_relevance", 1024) + 0.25)
    outcome = run(design)
    (row,) = rows_of(outcome, "T2-part-R3")
    assert row["verdict"] == "not_confirmed"
    assert row["p_value_holm"] == "" and row["decision_alpha"] == 0.05


def test_exploratory_bootstrap_uses_the_separate_20260924_generator() -> None:
    design = base_design()
    outcome = run(design)
    assert EXPLORATORY_SEED == 20260924
    plan = BootstrapPlan.build(design.n, SMALL_B, seed=EXPLORATORY_SEED)
    r3 = (design.get("reranker_topk", 256) - design.get("topk_relevance", 256)) - (
        design.get("reranker_topk", 1024) - design.get("topk_relevance", 1024)
    )
    (row,) = rows_of(outcome, "T2-part-R3")
    assert row["p_value_raw"] == reranker_analysis._centered_upper_p(r3, plan)
    confirmatory = BootstrapPlan.build(design.n, SMALL_B, seed=CONFIRMATORY_SEED)
    assert not np.array_equal(plan.indices, confirmatory.indices)


def test_item12_default_seed_is_untouched_by_the_generalisation() -> None:
    assert BOOTSTRAP_SEED == 20260922
    assert np.array_equal(
        BootstrapPlan.build(23, 57).indices, BootstrapPlan.build(23, 57, seed=20260922).indices
    )


def test_same_seed_same_summary_byte_for_byte() -> None:
    design = base_design()
    first = run(design, hops=hops_rows(design))
    second = run(design, hops=hops_rows(design))
    assert json.dumps(first.summary, allow_nan=False) == json.dumps(second.summary, allow_nan=False)
    assert first.hypothesis_rows == second.hypothesis_rows


# ----------------------------------------------------------------- power (plan Sec. 9)


@pytest.mark.parametrize(
    ("key", "alpha", "plan_value"),
    [
        ("T2-R1@512", 0.025, 0.0174),
        ("T3@512", 0.025, 0.0135),
        ("T4@256", 0.025, 0.0137),
        ("T4@512", 0.025, 0.0135),
        ("T4@1024", 0.025, 0.0088),
        ("T4@256", 0.025 / 3, 0.0158),
        ("T4@512", 0.025 / 3, 0.0156),
        ("T4@1024", 0.025 / 3, 0.0102),
        ("T2-part-R3", 0.05, 0.0173),
    ],
)
def test_mde_reproduces_the_frozen_plan_table_at_n_2367(key: str, alpha: float, plan_value: float) -> None:
    assert round(minimum_detectable_effect(PROXY_SD[key], PLAN_REFERENCE_N, alpha), 4) == plan_value


def test_floor_1800_keeps_every_t4_proxy_mde_below_the_margin() -> None:
    # Sec. 14: worst T4 cell (Holm-refute @256) scales to ~0.0181 < 0.02 at n = 1800
    worst = minimum_detectable_effect(PROXY_SD["T4@256"], 1800, 0.025 / 3)
    assert worst == pytest.approx(0.0181, abs=5e-5) and worst < 0.02


def test_small_n_labels_every_t4_cell_poder_insuficiente() -> None:
    outcome = run(base_design())
    cells = outcome.summary["power"]["cells"]
    t4 = [cell for cell in cells if cell["prediction"] == "T4"]
    assert len(t4) == 6 and all(cell["poder_insuficiente"] for cell in t4)
    assert all(cell["n_questions"] == 40 for cell in cells)
    non_t4 = [cell for cell in cells if cell["prediction"] != "T4"]
    assert all(cell["poder_insuficiente"] is None for cell in non_t4)
    assert all(row["power_label"] == "poder_insuficiente" for row in rows_of(outcome, "T4"))


# ----------------------------------------------------------------- descriptive / exploratory


def test_descriptive_table_covers_every_arm_and_budget_including_fuzzy_and_gbm() -> None:
    design = base_design()
    outcome = run(design)
    table = outcome.summary["descriptive"]["mean_recall_by_group"]
    assert len(table) == 28
    assert table["fuzzy_20rules@2048"]["mean_recall"] == pytest.approx(
        float(design.get("fuzzy_20rules", 2048).mean())
    )
    assert "gbm_full@256" in table
    paired = outcome.summary["exploratory"]["paired_differences_descriptive"]["contrasts"]
    assert {f"gbm_full-reranker_plus_supervised@{b}" for b in (256, 512, 1024, 2048)} <= set(paired)
    assert {f"fuzzy_20rules-topk_relevance@{b}" for b in (256, 512, 1024, 2048)} <= set(paired)


def test_t1_and_r2_analog_are_descriptive_only() -> None:
    outcome = run(base_design())
    exploratory = outcome.summary["exploratory"]
    t1 = exploratory["T1_gap_oracle_minus_topk_at_512"]
    r2 = exploratory["R2_analog_gap_oracle_minus_reranker_at_512"]
    assert t1["descriptive_only"] and not t1["is_a_decision_rule"]
    assert t1["lower_95"] <= t1["estimate"] <= t1["upper_95"]
    assert r2["reference"] == 0.08 and r2["mean_below_reference"] is False
    predictions = {row["prediction"] for row in outcome.hypothesis_rows}
    assert not predictions & {"T1", "R2", "TX1"}


def test_tx1_is_a_table_without_p_value() -> None:
    reference = HotpotQAReference(topk_at_512=0.90, reranker_at_512=0.95, gain_at_512=0.05)
    outcome = run(base_design(), reference=reference)
    tx1 = outcome.summary["exploratory"]["TX1"]
    assert tx1["p_value"] is None and tx1["descriptive_only"] is True
    assert tx1["hotpotqa"]["gain_at_512"] == 0.05
    assert tx1["gain_difference_musique_minus_hotpotqa"] == pytest.approx(0.1875 - 0.05)
    assert "20" in tx1["caveat"]


def test_hops_stratification_is_omitted_and_declared_without_a_map() -> None:
    outcome = run(base_design())
    hops = outcome.summary["exploratory"]["hops_stratification"]
    assert hops["available"] is False and "omitida" in hops["note"]


def test_hops_stratification_when_the_runner_provides_the_map() -> None:
    design = base_design()
    outcome = run(design, hops=hops_rows(design))
    hops = outcome.summary["exploratory"]["hops_stratification"]
    assert hops["available"] is True and hops["no_p_values"] is True
    assert sum(stratum["n_questions"] for stratum in hops["strata"].values()) == design.n
    assert set(hops["strata"]) == {"2", "3", "4"}
