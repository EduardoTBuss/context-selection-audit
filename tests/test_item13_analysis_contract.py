"""C1: the frozen Item-13 curve / census contract (pure, no data)."""

from __future__ import annotations

import copy

import pytest

from fuzzy_context.engine.fuzzy_rules import CENTRAL_RULES
from fuzzy_context.experiments import transfer_contract as contract
from fuzzy_context.experiments.transfer_contract import (
    CensusContractError,
    curve_cells,
    expected_curve_rows,
    parse_activation_census,
    seeds_for,
)
from item13_synthetic import census_payload


def test_frozen_constants_match_the_specification() -> None:
    assert contract.ARMS == (
        "topk_relevance",
        "oracle_ceiling",
        "fuzzy_20rules",
        "reranker_topk",
        "logistic_n10",
        "gbm_full",
        "reranker_plus_supervised",
    )
    assert contract.LOGISTIC_SEEDS == (11, 12, 13, 14, 15)
    assert contract.GBM_FULL_SEED == 11
    assert contract.BUDGETS == (256, 512, 1024, 2048)
    assert contract.EVALUATION_SPLIT == "test"
    assert contract.SMOKE_SPLIT == "dev"
    assert contract.MIN_EVAL_QUESTIONS == 1800
    assert contract.CURVE_COLUMNS == (
        "arm",
        "seed",
        "budget_tokens",
        "in_family",
        "question_id",
        "gold_recall",
        "selected_tokens",
        "n_selected",
    )
    assert contract.IN_FAMILY_BUDGETS == (256, 512, 1024)


def test_theorem_dead_rules_is_the_literal_hotpotqa_set() -> None:
    assert contract.THEOREM_DEAD_RULES == frozenset(
        {"R01", "R03", "R04", "R06", "R07", "R09", "R10", "R11",
         "R12", "R13", "R14", "R16", "R17", "R18", "R19", "R20"}
    )
    assert len(contract.THEOREM_DEAD_RULES) == 16
    assert contract.RULE_IDS == tuple(rule.rule_id for rule in CENTRAL_RULES)
    assert contract.THEOREM_DEAD_RULES < set(contract.RULE_IDS)


@pytest.mark.parametrize("n", [0, 1, 37, 2367])
def test_expected_curve_rows_formula(n: int) -> None:
    # n x 4 budgets x (7 arms - 1 + 5 logistic seeds) = 44 n
    assert expected_curve_rows(n) == n * 4 * 11
    assert len(curve_cells()) == 44


def test_seed_column_is_empty_except_for_logistic() -> None:
    assert seeds_for("logistic_n10") == (11, 12, 13, 14, 15)
    for arm in contract.ARMS:
        if arm != "logistic_n10":
            assert seeds_for(arm) == (None,)
            assert contract.format_seed(None) == ""
    with pytest.raises(ValueError, match="unknown arm"):
        seeds_for("accuracy_arm")


def test_census_parses_the_frozen_schema() -> None:
    census = parse_activation_census(census_payload())
    assert set(census.cells) == {(t, b) for t in ("product", "minimum") for b in (256, 512, 1024, 2048)}
    cell = census.cells[("minimum", 1024)]
    assert cell.events == 100
    assert cell.rule_firings["R01"] == 0 and cell.rule_firings["R02"] == 50


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p.pop("minimum"), "t-norms"),
        (lambda p: p["product"].pop("2048"), "budgets"),
        (lambda p: p["product"]["256"].pop("events"), "events and rule_firings"),
        (lambda p: p["product"]["256"]["rule_firings"].pop("R20"), "20 rules"),
        (lambda p: p["product"]["256"]["rule_firings"].__setitem__("R02", -1), "non-negative"),
        (lambda p: p["product"]["256"]["rule_firings"].__setitem__("R02", 1.5), "non-negative"),
        (lambda p: p["product"]["256"]["rule_firings"].__setitem__("R02", True), "non-negative"),
        (lambda p: p["product"]["256"]["rule_firings"].__setitem__("R02", 101), "more often than events"),
    ],
)
def test_census_schema_violations_are_refused(mutate, message: str) -> None:
    payload = copy.deepcopy(census_payload())
    mutate(payload)
    with pytest.raises(CensusContractError, match=message):
        parse_activation_census(payload)
