"""C2 gates: curve contract, G1, T6, floor and the T5 negative gap (plan Sec. 7, 13)."""

from __future__ import annotations

import numpy as np
import pytest

from fuzzy_context.experiments.transfer_analysis import (
    STATUS_COMPLETED,
    STATUS_INVALID,
    STATUS_STOPPED,
    TransferOutcome,
    evaluate_transfer_run,
)
from fuzzy_context.experiments.transfer_contract import (
    CURVE_COLUMNS,
    HOPS_COLUMNS,
    LOGISTIC_SEEDS,
    THEOREM_DEAD_RULES,
)
from item13_synthetic import (
    SMALL_B,
    SMALL_FLOOR,
    SyntheticDesign,
    base_design,
    census_payload,
    hops_rows,
)


def evaluate(
    design: SyntheticDesign,
    *,
    rows: list[dict[str, str]] | None = None,
    header=CURVE_COLUMNS,
    census=None,
    declared=THEOREM_DEAD_RULES,
    floor: int = SMALL_FLOOR,
    expected: int | None = None,
    hops=None,
) -> TransferOutcome:
    return evaluate_transfer_run(
        curve_header=header,
        curve_rows=design.rows() if rows is None else rows,
        expected_questions=design.n if expected is None else expected,
        census_payload=census_payload() if census is None else census,
        declared_dead_set=declared,
        hops_header=HOPS_COLUMNS if hops is not None else None,
        hops_rows=hops,
        min_eval_questions=floor,
        bootstrap_replicates=SMALL_B,
    )


def assert_no_hypotheses(outcome: TransferOutcome) -> None:
    assert outcome.hypothesis_rows == []
    assert outcome.summary["hypotheses_computed"] is False
    for key in ("family_A", "T4", "T5", "exploratory", "power", "descriptive"):
        assert key not in outcome.summary
    assert outcome.validation_report["valid"] is False


def test_clean_design_passes_every_gate() -> None:
    outcome = evaluate(base_design())
    assert outcome.status == STATUS_COMPLETED
    gates = outcome.summary["gates"]
    assert all(gates[name]["passed"] for name in ("G1", "T6", "floor"))
    assert gates["T6"]["theorem_dead_set_zero_everywhere"] is True
    assert gates["T6"]["theorem_dead_set_matches_hotpotqa"] is True
    # (d) rules outside S are reported, never gate
    assert set(gates["T6"]["rules_outside_theorem_set_descriptive"]) == {"R02", "R05", "R08", "R15"}


# ----------------------------------------------------------------- contract


def _contract_failure(outcome: TransferOutcome, fragment: str) -> None:
    assert outcome.status == STATUS_INVALID
    assert_no_hypotheses(outcome)
    assert any(fragment in reason for reason in outcome.summary["failure_reasons"]), outcome.summary


def test_wrong_columns_are_invalid() -> None:
    design = base_design()
    header = tuple(column for column in CURVE_COLUMNS if column != "seed")
    _contract_failure(evaluate(design, header=header), "columns")


def test_divergent_question_ids_are_invalid() -> None:
    design = base_design()
    rows = design.rows()
    target = next(r for r in rows if r["arm"] == "fuzzy_20rules" and r["budget_tokens"] == "1024")
    target["question_id"] = "musique:intruder"
    # row count still equals expected_curve_rows(n): only the id check can fire
    _contract_failure(evaluate(design, rows=rows), "question_id sets differ")


def test_missing_question_everywhere_fails_the_row_count() -> None:
    design = base_design()
    rows = [r for r in design.rows() if r["question_id"] != design.questions[-1]]
    # identical id sets in every cell, but n observed != n declared by the run manifest
    _contract_failure(evaluate(design, rows=rows), "row count")


def test_duplicate_row_is_invalid() -> None:
    design = base_design()
    rows = design.rows()
    _contract_failure(evaluate(design, rows=[*rows, rows[5]]), "duplicate row")


def test_selected_tokens_over_budget_is_invalid() -> None:
    design = base_design()
    rows = design.rows()
    rows[7]["selected_tokens"] = str(int(rows[7]["budget_tokens"]) + 1)
    _contract_failure(evaluate(design, rows=rows), "exceeds budget")


@pytest.mark.parametrize("bad", ["nan", "inf", "-0.25", "1.0000001", "abc"])
def test_recall_outside_unit_interval_or_nonfinite_is_invalid(bad: str) -> None:
    design = base_design()
    rows = design.rows()
    rows[3]["gold_recall"] = bad
    _contract_failure(evaluate(design, rows=rows), "gold_recall")


@pytest.mark.parametrize(
    ("column", "value", "fragment"),
    [
        ("seed", "16", "logistic_n10 seed"),
        ("arm", "accuracy_arm", "unknown arm"),
        ("budget_tokens", "4096", "unknown budget"),
        ("in_family", "0", "in_family"),
    ],
)
def test_row_level_contract_violations(column: str, value: str, fragment: str) -> None:
    design = base_design()
    rows = design.rows()
    target = next(r for r in rows if r["arm"] == "logistic_n10" and r["budget_tokens"] == "512")
    target[column] = value
    _contract_failure(evaluate(design, rows=rows), fragment)


def test_seed_on_a_non_logistic_arm_is_invalid() -> None:
    design = base_design()
    rows = design.rows()
    next(r for r in rows if r["arm"] == "gbm_full")["seed"] = "11"
    _contract_failure(evaluate(design, rows=rows), "seed must be empty")


def test_malformed_census_is_invalid() -> None:
    census = census_payload()
    census.pop("product")
    _contract_failure(evaluate(base_design(), census=census), "t-norms")


def test_hops_map_not_covering_the_questions_is_invalid() -> None:
    design = base_design()
    _contract_failure(evaluate(design, hops=hops_rows(design)[1:]), "hops map")


# ----------------------------------------------------------------- G1


def test_g1_violation_by_any_arm_is_invalid_and_blocks_hypotheses() -> None:
    design = base_design()
    oracle = design.get("oracle_ceiling", 1024)
    oracle[3] = 0.0
    outcome = evaluate(design)
    assert outcome.status == STATUS_INVALID
    assert_no_hypotheses(outcome)
    g1 = outcome.summary["gates"]["G1"]
    assert g1["passed"] is False and g1["violations"] >= 1
    assert outcome.summary["failure_reasons"] == ["gate G1 failed"]


def test_g1_checks_every_logistic_seed_not_only_the_seed_mean() -> None:
    design = base_design()
    question = 1
    for seed in LOGISTIC_SEEDS:
        design.get("logistic_n10", 2048, seed)[question] = 0.5
    design.get("logistic_n10", 2048, 13)[question] = 0.75
    design.get("oracle_ceiling", 2048)[question] = 0.6
    mean_over_seeds = np.mean([design.get("logistic_n10", 2048, s)[question] for s in LOGISTIC_SEEDS])
    assert mean_over_seeds <= 0.6  # the averaged vector alone would pass
    outcome = evaluate(design)
    assert outcome.status == STATUS_INVALID
    (example,) = outcome.summary["gates"]["G1"]["examples"]
    assert (example["arm"], example["seed"], example["budget_tokens"]) == ("logistic_n10", "13", 2048)


# ----------------------------------------------------------------- T6


def test_t6_dead_rule_firing_anywhere_is_invalid() -> None:
    census = census_payload(fire={("minimum", 2048, "R17"): 1})
    outcome = evaluate(base_design(), census=census)
    assert outcome.status == STATUS_INVALID
    assert_no_hypotheses(outcome)
    t6 = outcome.summary["gates"]["T6"]
    assert t6["theorem_dead_set_zero_everywhere"] is False
    assert t6["dead_set_firings"] == [
        {"t_norm": "minimum", "budget_tokens": 2048, "rule": "R17", "firings": 1}
    ]


def test_t6_declared_set_different_from_hotpotqa_is_invalid() -> None:
    declared = set(THEOREM_DEAD_RULES) - {"R20"}
    outcome = evaluate(base_design(), declared=declared)
    assert outcome.status == STATUS_INVALID
    assert outcome.summary["gates"]["T6"]["theorem_dead_set_matches_hotpotqa"] is False


def test_t6_rules_outside_s_may_be_dead_without_gating() -> None:
    census = census_payload(fire={(t, b, "R08"): 0 for t in ("product", "minimum") for b in (256, 512, 1024, 2048)})
    outcome = evaluate(base_design(), census=census)
    assert outcome.status == STATUS_COMPLETED
    table = outcome.summary["gates"]["T6"]["rules_outside_theorem_set_descriptive"]
    assert table["R08"]["product"]["512"] == {"firings": 0, "events": 100, "proportion": 0.0}
    assert table["R02"]["minimum"]["256"]["proportion"] == 0.5


# ----------------------------------------------------------------- floor and T5


def test_below_floor_stops_before_any_hypothesis() -> None:
    outcome = evaluate(base_design(), floor=41)
    assert outcome.status == STATUS_STOPPED
    assert_no_hypotheses(outcome)
    assert outcome.summary["gates"]["floor"] == {
        "gate": "minimum_evaluated_questions",
        "passed": False,
        "n_questions": 40,
        "min_eval_questions": 41,
    }


def test_production_floor_is_1800_by_default() -> None:
    outcome = evaluate_transfer_run(
        curve_header=CURVE_COLUMNS,
        curve_rows=base_design().rows(),
        expected_questions=40,
        census_payload=census_payload(),
        declared_dead_set=THEOREM_DEAD_RULES,
        bootstrap_replicates=SMALL_B,
    )
    assert outcome.status == STATUS_STOPPED
    assert outcome.summary["min_eval_questions"] == 1800


def test_g1_failure_takes_precedence_over_the_floor() -> None:
    design = base_design()
    design.get("oracle_ceiling", 256)[0] = 0.0
    outcome = evaluate(design, floor=10_000)
    assert outcome.status == STATUS_INVALID


def test_t5_negative_gap_within_g1_tolerance_is_invalid() -> None:
    design = base_design()
    supervised = design.get("reranker_plus_supervised", 512)
    oracle = supervised.copy()
    oracle[0] = supervised[0] - 1e-12  # passes G1 (atol 1e-9) but is a strict negative gap
    design.set("oracle_ceiling", 512, oracle)
    outcome = evaluate(design)
    assert outcome.status == STATUS_INVALID
    assert "T5" in outcome.summary["failure_reasons"][0]
    assert_no_hypotheses(outcome)
