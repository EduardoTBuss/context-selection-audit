"""Feature 7 (``dense_score``) fails loudly and never falls back.

Invariant covered: a run that says it has seven features HAS seven features.
The dense channel is the one feature that needs an input the text alone cannot
produce, so it is the one place where a silent default would turn a 7-feature
run into a 6-feature run without anybody noticing - and the whole
dimensionality axis of section 6 rests on a run carrying the features it claims.

So the tests below pin three separate things:

* the SCALING is the project's single min-max, the same one BM25 goes through,
  so "0.8 of relevance" and "0.8 of dense score" mean the same thing to a rule;
* the FAILURE is a raise that names the feature, for a missing extra, a
  wrong-length vector and a non-finite score;
* there is NO fallback: BM25 is never consulted when the dense input is absent.

Nothing here loads a model. ``data.dense_provider`` is never imported by this
file, and the scores are synthetic - which is also how the production adapter
receives them, through ``PoolContext.extras``.
"""

from __future__ import annotations

import ast
import inspect
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import hotpot_row, make_record, word_tokens
from fuzzy_context.data import hotpotqa
from fuzzy_context.data.tabular import to_rows
from fuzzy_context.features import DENSE_SCORE_EXTRA, PoolContext, REGISTRY, scale_dense_scores
from fuzzy_context.features import dense as dense_module
from fuzzy_context.features import extractors as extractors_module
from fuzzy_context.features.primitives import bm25_relevance, minmax_unit

# Raw bi-encoder cosines: narrow band, one negative, deliberately NOT sorted.
RAW_SCORES = (0.31, 0.77, -0.12, 0.48, 0.48)


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def pool_context(scores=RAW_SCORES, size: int | None = None) -> PoolContext:
    size = len(scores) if size is None else size
    return PoolContext(
        question="who named the alpha particle",
        texts=tuple(f"paragraph {index} about particles" for index in range(size)),
        token_counts=tuple(5 + index for index in range(size)),
        budget_tokens=256,
        dataset_id="hotpotqa",
        extras={DENSE_SCORE_EXTRA: list(scores)},
    )


class CountingBm25:
    """A real stand-in that records whether relevance was ever computed."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, question: str, texts) -> list[float]:
        self.calls += 1
        return bm25_relevance(question, texts)


# --------------------------------------------------------------------------
# Scaling: the same scaler as BM25, applied to the raw similarities
# --------------------------------------------------------------------------


def test_raw_similarities_are_min_max_scaled_by_the_projects_single_scaler() -> None:
    assert scale_dense_scores(RAW_SCORES, len(RAW_SCORES)) == minmax_unit(list(RAW_SCORES))


def test_the_scaled_vector_spans_the_full_unit_interval_and_keeps_the_order() -> None:
    values = scale_dense_scores(RAW_SCORES, len(RAW_SCORES))
    assert min(values) == 0.0 and max(values) == 1.0
    ranking = sorted(range(len(values)), key=lambda i: values[i])
    raw_ranking = sorted(range(len(RAW_SCORES)), key=lambda i: RAW_SCORES[i])
    assert ranking == raw_ranking
    # Ties in the raw scores stay ties after scaling.
    assert values[3] == values[4]


def test_negative_cosines_are_legal_input_and_land_inside_the_unit_interval() -> None:
    """Cosines can be negative; a scaler that assumed [0, 1] would clip signal."""
    values = scale_dense_scores([-0.9, -0.5, -0.1], 3)
    assert values == [0.0, 0.5, 1.0]


def test_a_pool_where_every_dense_score_is_equal_becomes_undecided_not_a_winner() -> None:
    # Same convention as ``bm25_relevance`` on a flat pool: an unmeasurable
    # ordering must not be reported as a decided one.
    assert scale_dense_scores([0.42, 0.42, 0.42], 3) == [0.5, 0.5, 0.5]


def test_a_pool_of_one_carries_the_undecided_value_rather_than_a_perfect_score() -> None:
    assert scale_dense_scores([0.9], 1) == [0.5]


# --------------------------------------------------------------------------
# Failing loudly: missing, wrong-length and non-finite input
# --------------------------------------------------------------------------


def test_asking_for_the_feature_without_extras_raises_and_names_the_feature() -> None:
    spec = REGISTRY.get("dense_score")
    bare = PoolContext(
        question="who named the alpha particle",
        texts=("a b c", "d e f"),
        token_counts=(3, 3),
        budget_tokens=64,
        dataset_id="hotpotqa",
    )
    with pytest.raises(KeyError) as error:
        spec.extract(bare)
    message = str(error.value)
    assert "dense_score" in message
    assert "extras" in message


def test_the_missing_extra_is_declared_on_the_spec_so_it_fails_before_extraction() -> None:
    """``requires_extras`` makes the check part of the CONTRACT, not of the body.

    It matters because the guard then runs for any extractor the spec wraps,
    including a future replacement of the dense channel.
    """
    assert REGISTRY.get("dense_score").requires_extras == (DENSE_SCORE_EXTRA,)


@pytest.mark.parametrize("n_scores", [0, 1, 4, 6])
def test_a_dense_vector_of_the_wrong_length_is_refused(n_scores: int) -> None:
    # Length is how a caller silently pairs question A's scores with pool B.
    with pytest.raises(ValueError, match="scores for a pool of 5"):
        scale_dense_scores([0.1] * n_scores, 5)


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_a_non_finite_dense_score_is_refused_instead_of_poisoning_the_scaler(bad: float) -> None:
    # min-max with an inf produces 0.0/1.0 for everybody else and nan propagates
    # through every downstream rule, so the raise has to happen here.
    with pytest.raises(ValueError, match="not finite"):
        scale_dense_scores([0.1, bad, 0.3], 3)


def test_a_wrong_length_vector_is_refused_through_the_registry_too() -> None:
    context = pool_context(scores=(0.1, 0.2), size=5)
    with pytest.raises(ValueError, match="scores for a pool of 5"):
        REGISTRY.get("dense_score").extract(context)


# --------------------------------------------------------------------------
# No fallback. This is the point of the feature.
# --------------------------------------------------------------------------


def test_a_missing_dense_input_never_degrades_into_bm25(monkeypatch) -> None:
    """The failure is a raise, and relevance is not consulted on the way out."""
    spy = CountingBm25()
    monkeypatch.setattr(extractors_module, "bm25_relevance", spy)
    bare = PoolContext(
        question="who named the alpha particle",
        texts=("a b c", "d e f"),
        token_counts=(3, 3),
        budget_tokens=64,
        dataset_id="hotpotqa",
    )
    with pytest.raises(KeyError):
        REGISTRY.get("dense_score").extract(bare)
    assert spy.calls == 0


def test_computing_the_dense_feature_never_computes_relevance(monkeypatch) -> None:
    spy = CountingBm25()
    monkeypatch.setattr(extractors_module, "bm25_relevance", spy)
    REGISTRY.extract_pool(("dense_score",), pool_context())
    assert spy.calls == 0


def test_the_dense_channel_disagrees_with_bm25_by_construction() -> None:
    """If the two columns were interchangeable, feature 7 would be decoration.

    The scores here are deliberately the REVERSE of the BM25 ordering: a pool
    where the paraphrase, not the term overlap, is what matches. A fallback -
    or a merged "relevance" input - would erase exactly this disagreement.
    """
    context = PoolContext(
        question="who named the alpha particle",
        texts=(
            "Alpha Particle: an alpha particle is named after the first letter.",
            "Rutherford: the man who chose the name of that helium nucleus.",
            "Gamma Ray: photons of very short wavelength.",
        ),
        token_counts=(11, 12, 7),
        budget_tokens=256,
        dataset_id="hotpotqa",
        extras={DENSE_SCORE_EXTRA: [0.10, 0.95, 0.30]},
    )
    rows = REGISTRY.extract_pool(("relevance", "dense_score"), context)
    relevance = [row["relevance"] for row in rows]
    dense = [row["dense_score"] for row in rows]
    assert relevance != dense
    # The two channels pick a different winner, which is the information a
    # single merged relevance input would destroy.
    assert relevance.index(max(relevance)) != dense.index(max(dense))
    assert dense.index(max(dense)) == 1


def test_the_dense_module_stays_pure_and_never_imports_the_model_layer() -> None:
    """The suite must run offline: importing the feature may not pull weights."""
    source = Path(inspect.getfile(dense_module)).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert not [name for name in imported if "data" in name or "dense_provider" in name]
    assert not [name for name in imported if name.split(".")[0] in {"torch", "transformers"}]


def test_importing_the_dense_feature_pulls_no_model_runtime() -> None:
    """Same guarantee, but observed instead of inferred from the syntax tree.

    It has to be a SUBPROCESS. Asserting on ``sys.modules`` in-process tests the
    whole suite's import history, not this module: any other test that touched
    transformers - and the replication path does - would fail it, which is a
    false alarm about a module that is in fact pure. The precedent is
    ``test_feature_registry.py::test_features_package_imports_on_its_own``.
    """
    probe = (
        "import sys; import fuzzy_context.features.dense as d; "
        "print('transformers' in sys.modules, "
        "'torch' in sys.modules, "
        "'fuzzy_context.data.dense_provider' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(_PROJECT_ROOT),
        env={**os.environ, "PYTHONPATH": str(_PROJECT_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False False"


# --------------------------------------------------------------------------
# Through the real adapter, which is the only production path for extras
# --------------------------------------------------------------------------


def test_the_adapter_passes_extras_through_and_the_chunk_carries_the_scaled_value() -> None:
    raw = [0.2, 0.9, -0.1, 0.5, 0.5]
    record = make_record(
        feature_names=("relevance", "dense_score"),
        extras={DENSE_SCORE_EXTRA: raw},
    )
    got = [chunk.features["dense_score"] for chunk in record.pool]
    assert got == minmax_unit(raw)
    assert got == pytest.approx([0.3, 1.0, 0.0, 0.6, 0.6], abs=1e-12)
    # And the subset really is two features wide, not five.
    assert set(record.pool[0].features) == {"relevance", "dense_score"}


def test_the_scores_are_matched_to_the_pool_in_order_not_by_rank() -> None:
    """Pool order is the contract for ``extras``; a sorted vector would silently
    reassign every score to the wrong paragraph."""
    raw = [0.0, 1.0, 0.0, 0.0, 0.0]
    record = make_record(
        feature_names=("dense_score",), extras={DENSE_SCORE_EXTRA: raw}
    )
    values = [chunk.features["dense_score"] for chunk in record.pool]
    assert values == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert record.pool[1].text.startswith("Beta Decay")


def test_asking_for_the_dense_feature_without_extras_fails_through_the_adapter() -> None:
    with pytest.raises(KeyError, match="dense_score"):
        make_record(feature_names=("relevance", "dense_score"))


def test_extras_for_supplies_one_dense_vector_per_row_in_the_streaming_api() -> None:
    rows = [
        hotpot_row(row_id="a", gold_titles=("Alpha Particle",)),
        hotpot_row(row_id="b", gold_titles=("Beta Decay",)),
    ]
    per_row = {
        "a": [0.9, 0.1, 0.1, 0.1, 0.1],
        "b": [0.1, 0.9, 0.1, 0.1, 0.1],
    }
    produced = list(
        hotpotqa.build_records(
            rows,
            split="train",
            count_tokens=word_tokens,
            budget_tokens=512,
            feature_names=("dense_score",),
            extras_for=lambda row: {DENSE_SCORE_EXTRA: per_row[row["id"]]},
        )
    )
    assert [record.question_id for record in produced] == ["hotpotqa:a", "hotpotqa:b"]
    winners = [
        max(range(len(r.pool)), key=lambda i: r.pool[i].features["dense_score"])
        for r in produced
    ]
    # Each row got ITS OWN vector, not the first one reused for both.
    assert winners == [0, 1]


def test_a_malformed_dense_vector_stops_the_stream_instead_of_emptying_it() -> None:
    rows = [hotpot_row(row_id="a"), hotpot_row(row_id="b")]
    with pytest.raises(ValueError, match="scores for a pool of 5"):
        list(
            hotpotqa.build_records(
                rows,
                split="train",
                count_tokens=word_tokens,
                budget_tokens=512,
                feature_names=("relevance", "dense_score"),
                # Three scores for a pool of five: a caller-side pairing bug.
                extras_for=lambda row: {DENSE_SCORE_EXTRA: [0.1, 0.2, 0.3]},
            )
        )


def test_a_row_whose_gold_is_absent_is_still_skipped_quietly() -> None:
    """The narrowed except must still swallow the ONE case it was written for.

    Fixing the silent-drop defect would be worthless if it also turned a normal
    HotpotQA row - one whose supporting paragraphs are not among its candidates -
    into a crash. Only GoldNotInPool is swallowed; everything else propagates.
    """
    good = hotpot_row(row_id="a")
    orphan = hotpot_row(row_id="b", gold_titles=("A Title Not In The Pool",))
    produced = list(
        hotpotqa.build_records(
            [good, orphan],
            split="train",
            count_tokens=word_tokens,
            budget_tokens=512,
            feature_names=("relevance",),
        )
    )
    assert [record.question_id for record in produced] == ["hotpotqa:a"]


def test_a_missing_dense_extra_does_propagate_through_the_streaming_api() -> None:
    """The KeyError path is NOT swallowed, which is the behaviour the other two
    tests say the ValueError path should have."""
    with pytest.raises(KeyError, match="dense_score"):
        list(
            hotpotqa.build_records(
                [hotpot_row(row_id="a")],
                split="train",
                count_tokens=word_tokens,
                budget_tokens=512,
                feature_names=("relevance", "dense_score"),
            )
        )


def test_without_extras_for_the_pool_context_carries_no_extras_at_all() -> None:
    """Default behaviour is an empty mapping, never a fabricated dense vector."""
    record = make_record(feature_names=("relevance",))
    assert set(record.pool[0].features) == {"relevance"}


def test_the_dense_column_survives_the_tabular_export_unchanged() -> None:
    """The ANFIS table and the selector must read the same vector (section 38.3)."""
    raw = [0.2, 0.9, -0.1, 0.5, 0.5]
    record = make_record(
        feature_names=("relevance", "dense_score", "token_cost"),
        extras={DENSE_SCORE_EXTRA: raw},
    )
    rows = list(
        to_rows(
            [record],
            feature_names=("relevance", "dense_score", "token_cost"),
            budgets=(256, 2048),
        )
    )
    assert len(rows) == len(record.pool) * 2
    for row in rows:
        chunk = next(c for c in record.pool if c.chunk_id == row["chunk_id"])
        assert math.isclose(row["dense_score"], chunk.features["dense_score"], rel_tol=1e-12)
    # dense_score is not budget-dependent: the same chunk keeps its value across
    # budgets, unlike token_cost.
    by_budget = {(row["chunk_id"], row["budget_tokens"]): row for row in rows}
    first = record.pool[0].chunk_id
    assert by_budget[(first, 256)]["dense_score"] == by_budget[(first, 2048)]["dense_score"]
    assert by_budget[(first, 256)]["token_cost"] != by_budget[(first, 2048)]["token_cost"]
    assert REGISTRY.get("dense_score").budget_dependent is False
