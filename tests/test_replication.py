from __future__ import annotations

import pytest

from scripts.replicate_tie import (
    grouped_question_bootstrap,
    paired_differences,
)


def _row(question: str, selector: str, recall: float, budget: int = 256) -> dict:
    return {
        "question_id": question,
        "budget": budget,
        "selector": selector,
        "gold_recall": recall,
    }


def test_grouped_bootstrap_draws_whole_question_pairs_not_selector_rows() -> None:
    differences = {"q1": 1.0, "q2": -1.0, "q3": 0.5}
    _, _, draws = grouped_question_bootstrap(
        differences, n_resamples=12, seed=7, return_draws=True
    )

    assert len(draws) == 12
    assert all(len(draw) == len(differences) for draw in draws)
    assert all(set(draw) <= set(differences) for draw in draws)
    # A draw is a sequence of question identities. Each identity maps to one
    # complete fuzzy-minus-top-k pair; no independent selector row can appear.
    assert any(len(set(draw)) < len(draw) for draw in draws)


def test_recall_is_paired_by_question() -> None:
    rows = [
        _row("q1", "topk_relevance", 0.5),
        _row("q2", "fuzzy_20rules", 0.25),
        _row("q1", "fuzzy_20rules", 1.0),
        _row("q2", "topk_relevance", 0.75),
    ]

    assert paired_differences(rows, 256) == {"q1": 0.5, "q2": -0.5}


def test_pairing_rejects_incomplete_question() -> None:
    with pytest.raises(ValueError, match="incomplete selector pair"):
        paired_differences([_row("q1", "topk_relevance", 0.5)], 256)


def test_grouped_bootstrap_is_deterministic_for_same_seed() -> None:
    differences = {"q1": 0.0, "q2": 0.5, "q3": -0.5, "q4": 1.0}

    first = grouped_question_bootstrap(differences, n_resamples=100, seed=1234)
    second = grouped_question_bootstrap(differences, n_resamples=100, seed=1234)

    assert first == second
