"""``minmax_unit`` is the ONLY pool scaler, and both channels go through it.

Invariant covered: one implementation of pool scaling, used by feature 1
(``relevance``) and feature 7 (``dense_score``). This file exists because a
duplicated "cosmetic" helper has already moved a published number in this
project (the tokenizer divergence of 2026-09-19), and the extraction of
``minmax_unit`` out of ``bm25_relevance`` is exactly the kind of refactor that
can reintroduce a second copy.

So the routing is checked by OBSERVATION, not by reading the code: a real spy
replaces ``minmax_unit`` in each caller's namespace and records what it was
handed. The spy also gives us the RAW BM25 scores, which are then compared
against an independent golden implementation of Okapi BM25 written from the
formula in this file - the reference-model check of the numerical-validation
craft note.
"""

from __future__ import annotations

import ast
import math
from collections import Counter
from pathlib import Path

import pytest

from fuzzy_context.features import dense as dense_module
from fuzzy_context.features import primitives
from fuzzy_context.features.primitives import bm25_relevance, minmax_unit, tokenize_lexical

QUESTION = "who named the alpha particle"
TEXTS = (
    "Alpha Particle: an alpha particle is a helium nucleus named by Rutherford.",
    "Beta Decay: beta decay emits an electron.",
    "Gamma Ray: gamma rays are photons.",
    "Helium: helium is a noble gas with two protons and two electrons.",
)

_SOURCE_ROOT = Path(primitives.__file__).resolve().parents[1]


class SpyScaler:
    """A real scaler that records its input and then defers to the real one."""

    def __init__(self) -> None:
        self.inputs: list[list[float]] = []

    def __call__(self, scores):
        self.inputs.append([float(value) for value in scores])
        return minmax_unit(scores)


def golden_bm25(question: str, texts, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Okapi BM25 written straight from the formula, as a reference model.

    Independent of the production code except for the tokenizer, which is
    itself the project's declared single source of truth. Used to check the
    RAW scores before any scaling, so a scaling bug and a BM25 bug cannot hide
    each other.
    """
    docs = [tokenize_lexical(text) for text in texts]
    n_docs = len(docs)
    avgdl = sum(len(doc) for doc in docs) / n_docs
    containing = Counter()
    for doc in docs:
        for term in set(doc):
            containing[term] += 1

    scores = []
    for doc in docs:
        freqs = Counter(doc)
        total = 0.0
        for term in tokenize_lexical(question):
            if term not in freqs:
                continue
            df = containing[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            tf = freqs[term]
            denominator = tf + k1 * (1.0 - b + b * len(doc) / avgdl)
            total += idf * tf * (k1 + 1.0) / denominator
        scores.append(total)
    return scores


# --------------------------------------------------------------------------
# The scaler itself
# --------------------------------------------------------------------------


def test_a_flat_pool_maps_to_one_half_rather_than_to_an_arbitrary_winner() -> None:
    """An unmeasurable ordering must not be reported as a decided one."""
    assert minmax_unit([2.0, 2.0, 2.0]) == [0.5, 0.5, 0.5]
    assert minmax_unit([0.0, 0.0]) == [0.5, 0.5]


def test_a_pool_of_one_is_flat_and_therefore_undecided() -> None:
    assert minmax_unit([7.5]) == [0.5]


def test_a_pool_flat_to_within_the_tolerance_is_also_undecided() -> None:
    """Float noise below 1e-12 is not an ordering. Without the tolerance the
    division blows the value up to a full-range 0.0/1.0 spread."""
    assert minmax_unit([1.0, 1.0 + 1e-15, 1.0 - 1e-15]) == [0.5, 0.5, 0.5]


def test_a_pool_just_above_the_tolerance_is_scaled_normally() -> None:
    values = minmax_unit([1.0, 1.0 + 1e-9])
    assert values == [0.0, 1.0]


def test_the_extremes_become_zero_and_one_and_the_order_is_preserved() -> None:
    values = minmax_unit([3.0, -1.0, 7.0, 0.0])
    assert values == [0.5, 0.0, 1.0, 0.125]
    assert min(values) == 0.0 and max(values) == 1.0


def test_negative_scores_are_legal_and_land_inside_the_unit_interval() -> None:
    values = minmax_unit([-5.0, -2.5, 0.0])
    assert values == [0.0, 0.5, 1.0]


def test_an_empty_pool_scales_to_an_empty_vector() -> None:
    assert minmax_unit([]) == []


def test_scaling_is_invariant_to_an_affine_change_of_the_raw_scale() -> None:
    """The property that makes it safe to feed raw cosines and raw BM25 into the
    same rule base: only the RELATIVE spacing survives."""
    raw = [0.1, 0.4, 0.2, 0.9]
    shifted = [value * 13.0 + 7.0 for value in raw]
    assert minmax_unit(shifted) == pytest.approx(minmax_unit(raw), abs=1e-12)


# --------------------------------------------------------------------------
# Both channels really do route through it
# --------------------------------------------------------------------------


def test_bm25_relevance_scales_through_the_shared_helper(monkeypatch) -> None:
    """Observation, not code reading: the spy sees the raw scores go past."""
    spy = SpyScaler()
    monkeypatch.setattr(primitives, "minmax_unit", spy)
    values = primitives.bm25_relevance(QUESTION, TEXTS)
    assert len(spy.inputs) == 1, "relevance must scale exactly once"
    assert values == minmax_unit(spy.inputs[0])


def test_the_dense_channel_scales_through_the_same_shared_helper(monkeypatch) -> None:
    spy = SpyScaler()
    monkeypatch.setattr(dense_module, "minmax_unit", spy)
    raw = [0.31, 0.77, -0.12, 0.48]
    values = dense_module.scale_dense_scores(raw, len(raw))
    assert spy.inputs == [raw]
    assert values == minmax_unit(raw)


def test_the_raw_bm25_scores_match_an_independent_reference_implementation(monkeypatch) -> None:
    """Golden-model check: the scaler refactor did not touch the maths.

    The spy intercepts the vector BEFORE scaling, so this compares raw Okapi
    BM25 against the formula, with no min-max in between to mask a difference.
    """
    spy = SpyScaler()
    monkeypatch.setattr(primitives, "minmax_unit", spy)
    primitives.bm25_relevance(QUESTION, TEXTS)
    assert spy.inputs[0] == pytest.approx(golden_bm25(QUESTION, TEXTS), rel=1e-12)


def test_the_published_relevance_vector_equals_the_reference_then_scaled() -> None:
    """End to end, with no monkeypatching: the number a rule actually reads."""
    assert bm25_relevance(QUESTION, TEXTS) == pytest.approx(
        minmax_unit(golden_bm25(QUESTION, TEXTS)), abs=1e-12
    )


def test_both_channels_use_the_same_undecided_value_on_a_flat_pool() -> None:
    """A rule reading 'relevance is medium' and 'dense_score is medium' must mean
    the same thing, or the two inputs are not comparable degrees."""
    flat_pool = ("alpha beta", "alpha beta", "alpha beta")
    assert bm25_relevance("alpha beta", flat_pool) == [0.5, 0.5, 0.5]
    assert dense_module.scale_dense_scores([0.4, 0.4, 0.4], 3) == [0.5, 0.5, 0.5]


# --------------------------------------------------------------------------
# There is no second implementation anywhere in the package
# --------------------------------------------------------------------------


def test_no_other_module_reimplements_min_max_scaling() -> None:
    """A source scan, because the next duplicate will be written by hand too.

    Any ``(x - min) / (max - min)`` shaped expression outside ``primitives.py``
    is a second scaler, and a second scaler is how the 2026-09-19 divergence
    happened.
    """
    offenders: list[str] = []
    for path in sorted(_SOURCE_ROOT.rglob("*.py")):
        if path.name == "primitives.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
                continue
            divisor = node.right
            if (
                isinstance(divisor, ast.BinOp)
                and isinstance(divisor.op, ast.Sub)
                and {_called_name(divisor.left), _called_name(divisor.right)} == {"max", "min"}
            ):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"a second min-max implementation appeared in {offenders}"


def _called_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node, ast.Name):
        return node.id
    return None


def test_the_scaler_lives_in_exactly_one_module() -> None:
    definitions = []
    for path in sorted(_SOURCE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "minmax_unit":
                definitions.append(f"{path.name}:{node.lineno}")
    assert len(definitions) == 1, definitions
    assert definitions[0].startswith("primitives.py")
