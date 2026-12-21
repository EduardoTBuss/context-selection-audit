"""The five extended features obey the same contract as the original five.

Invariant covered, for inventory entries 6-10 together:

* **Shape.** Exactly ``context.size`` values, every one in [0, 1], for pools of
  1, 2 and many. ``FeatureSpec.extract`` enforces it; these tests exercise the
  enforcement through the REGISTRY, which is the path the adapter uses.
* **Determinism.** Same input, same output, and the ORDER in which a subset is
  requested changes nothing.
* **Nesting.** Going from 5 to 7 to 10 features ADDS columns, it does not move
  the ones already there. The dimensionality curve is only interpretable if
  that holds.
* **Gold isolation, extended.** ``test_gold_isolation.py`` pins it for the core
  five; the same property is re-checked here for all ten at once, because the
  new features are the ones nobody has audited yet.

Everything is built from real ``PoolContext`` objects and the real registry. No
mocks: this code base is small and deterministic, so a real object is cheaper
to trust (same reasoning as ``test_feature_registry.py``).
"""

from __future__ import annotations

import pytest

from conftest import make_record
from fuzzy_context.features import (
    CORE5,
    DENSE_SCORE_EXTRA,
    DIMENSION_LADDER,
    PoolContext,
    REGISTRY,
    ladder,
    randomized_orders,
)

EXTENDED = ("position", "dense_score", "question_coverage", "connectivity", "answer_type_match")
ALL_TEN = CORE5.names + EXTENDED

GOLD_VARIANTS = (
    ("Alpha Particle", "Ernest Rutherford"),
    ("Beta Decay",),
    ("Gamma Ray", "Helium"),
    (),
)


def pool_context(size: int, **overrides) -> PoolContext:
    """A real pool carrying every extra any registered feature may need."""
    fields: dict = {
        "question": "when did Ernest Rutherford name the alpha particle",
        "texts": tuple(
            f"Paragraph {index}: in 19{index:02d} Ernest Rutherford wrote about particles "
            f"and item{index} from Manchester."
            for index in range(size)
        ),
        "token_counts": tuple(12 + index for index in range(size)),
        "budget_tokens": 256,
        "dataset_id": "hotpotqa",
        "extras": {DENSE_SCORE_EXTRA: [0.1 * index for index in range(size)]},
    }
    fields.update(overrides)
    return PoolContext(**fields)


# --------------------------------------------------------------------------
# The inventory itself
# --------------------------------------------------------------------------


def test_the_registry_holds_eleven_features_with_contiguous_inventory_ids() -> None:
    specs = REGISTRY.specs()
    assert len(specs) == 11
    assert [spec.inventory_id for spec in specs] == list(range(1, 12))
    # names() reports INVENTORY order, which is not the historical CORE5 order.
    assert REGISTRY.names() == (
        "relevance",
        "redundancy",
        "token_cost",
        "reliability",
        "recency",
        *EXTENDED,
        "cross_encoder",
    )
    assert set(REGISTRY.names()) == set(ALL_TEN) | {"cross_encoder"}


def test_the_five_new_features_are_registered_in_the_extended_tier() -> None:
    tiers = {spec.name: spec.tier for spec in REGISTRY.specs()}
    assert [name for name, tier in tiers.items() if tier == "extended"] == list(EXTENDED)
    assert {tiers[name] for name in CORE5.names} == {"core"}


@pytest.mark.parametrize("name", EXTENDED)
def test_every_new_feature_declares_why_it_exists_and_where_its_signal_comes_from(
    name: str,
) -> None:
    """Section 6.2: inventing a feature to fill a count is how this gets rejected."""
    spec = REGISTRY.get(name)
    assert len(spec.justification.strip()) >= 20
    assert spec.source_datasets
    assert 1 <= spec.inventory_id <= 15


@pytest.mark.parametrize("name", EXTENDED)
def test_no_new_feature_silently_depends_on_the_token_budget(name: str) -> None:
    """Only ``token_cost`` may be budget-dependent; anything else would need one
    exported row per budget and would break the table contract in silence."""
    spec = REGISTRY.get(name)
    assert spec.budget_dependent is False
    tight = pool_context(4, budget_tokens=16)
    loose = pool_context(4, budget_tokens=4096)
    assert spec.extract(tight) == spec.extract(loose)


# --------------------------------------------------------------------------
# Shape: size and range, for pools of 1, 2 and many
# --------------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 3, 5, 11])
@pytest.mark.parametrize("name", EXTENDED)
def test_an_extractor_returns_one_value_per_candidate_inside_the_unit_interval(
    name: str, size: int
) -> None:
    values = REGISTRY.get(name).extract(pool_context(size))
    assert len(values) == size
    assert all(isinstance(value, float) for value in values)
    assert all(0.0 <= value <= 1.0 for value in values)


@pytest.mark.parametrize("size", [1, 2, 7])
def test_the_full_ten_feature_pool_extracts_one_complete_row_per_candidate(size: int) -> None:
    rows = REGISTRY.extract_pool(ALL_TEN, pool_context(size))
    assert len(rows) == size
    for row in rows:
        assert set(row) == set(ALL_TEN)
        assert all(0.0 <= value <= 1.0 for value in row.values())


def test_a_degenerate_pool_of_identical_texts_still_satisfies_the_contract() -> None:
    """Every candidate the same, which is where undecided conventions collide."""
    context = pool_context(4, texts=("the same paragraph",) * 4, token_counts=(3,) * 4)
    rows = REGISTRY.extract_pool(ALL_TEN, context)
    assert len(rows) == 4
    assert all(0.0 <= value <= 1.0 for row in rows for value in row.values())


def test_a_pool_of_empty_strings_still_satisfies_the_contract() -> None:
    """Empty text is legal input (``CandidateChunk`` accepts it); no extractor may
    divide by zero on it."""
    context = pool_context(3, texts=("", "", ""), token_counts=(0, 0, 0))
    rows = REGISTRY.extract_pool(ALL_TEN, context)
    assert all(0.0 <= value <= 1.0 for row in rows for value in row.values())


def test_unicode_text_does_not_break_any_extractor() -> None:
    context = pool_context(
        3,
        question="quando a ação de Ruther­ford nomeou a partícula alfa",
        texts=(
            "Ação: a partícula alfa foi nomeada em 1899 por Ernest Rutherford.",
            "Decaimento beta emite um elétron — 日本語 混在.",
            "",
        ),
        token_counts=(11, 7, 0),
    )
    rows = REGISTRY.extract_pool(ALL_TEN, context)
    assert all(0.0 <= value <= 1.0 for row in rows for value in row.values())


# --------------------------------------------------------------------------
# Determinism and order independence
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", EXTENDED)
def test_the_same_pool_extracts_the_same_vector_every_time(name: str) -> None:
    spec = REGISTRY.get(name)
    first = spec.extract(pool_context(6))
    for _ in range(4):
        assert spec.extract(pool_context(6)) == first


def test_the_order_in_which_a_subset_is_requested_does_not_change_any_value() -> None:
    """A per-feature value may depend on the POOL, never on the column order."""
    context = pool_context(6)
    canonical = REGISTRY.extract_pool(ALL_TEN, context)
    for order in randomized_orders(ALL_TEN, n_orders=5, seed=20260919):
        permuted = REGISTRY.extract_pool(order.names, context)
        assert [dict(sorted(row.items())) for row in permuted] == [
            dict(sorted(row.items())) for row in canonical
        ]


def test_asking_for_a_subset_computes_that_subset_and_nothing_else() -> None:
    rows = REGISTRY.extract_pool(("position", "connectivity"), pool_context(4))
    assert all(set(row) == {"position", "connectivity"} for row in rows)


def test_a_subset_repeating_a_feature_is_refused() -> None:
    with pytest.raises(ValueError, match="duplicate feature names"):
        REGISTRY.extract_pool(("position", "position"), pool_context(3))


# --------------------------------------------------------------------------
# Nesting: the dimensionality ladder ADDS columns, it does not move them
# --------------------------------------------------------------------------


def test_adding_the_extended_features_does_not_move_the_core_five() -> None:
    """The claim the whole dimensionality curve rests on.

    If a 10-feature run changed the value of ``relevance``, the difference
    between rungs would be a measurement artefact, not an effect of dimension.
    """
    context = pool_context(6)
    five = REGISTRY.extract_pool(CORE5.names, context)
    ten = REGISTRY.extract_pool(ALL_TEN, context)
    assert [{name: row[name] for name in CORE5.names} for row in ten] == list(five)


def test_every_rung_of_the_ladder_is_a_prefix_of_the_next_one() -> None:
    context = pool_context(6)
    order = randomized_orders(ALL_TEN, n_orders=1, seed=7)[0]
    rungs = ladder(order, sizes=[size for size in DIMENSION_LADDER if size <= len(ALL_TEN)])
    assert [len(rung) for rung in rungs] == [5, 7, 10]

    previous_rows = None
    previous_names: tuple[str, ...] = ()
    for rung in rungs:
        rows = REGISTRY.extract_pool(rung.names, context)
        assert rung.names[: len(previous_names)] == previous_names
        if previous_rows is not None:
            assert [{n: row[n] for n in previous_names} for row in rows] == previous_rows
        previous_rows = [{n: row[n] for n in rung.names} for row in rows]
        previous_names = rung.names


# --------------------------------------------------------------------------
# Gold isolation, extended to features 6-10
# --------------------------------------------------------------------------


def test_no_extended_feature_moves_when_the_gold_set_moves() -> None:
    """🔴 The project's first contract, re-checked for the unaudited features.

    Same pool, same question, four different gold sets - including the empty
    one. Every one of the ten columns must be bit-identical.
    """
    raw = [0.4, 0.1, 0.9, 0.2, 0.7]
    baseline = make_record(
        gold_titles=GOLD_VARIANTS[0],
        feature_names=ALL_TEN,
        extras={DENSE_SCORE_EXTRA: raw},
    )
    baseline_rows = [dict(chunk.features) for chunk in baseline.pool]
    assert set(baseline_rows[0]) == set(ALL_TEN)
    seen: set[frozenset[str]] = {frozenset(baseline.gold_chunk_ids)}

    for titles in GOLD_VARIANTS[1:]:
        variant = make_record(
            gold_titles=titles,
            feature_names=ALL_TEN,
            extras={DENSE_SCORE_EXTRA: raw},
        )
        assert [dict(chunk.features) for chunk in variant.pool] == baseline_rows
        seen.add(frozenset(variant.gold_chunk_ids))

    # Not vacuous: the gold sets really did differ across the variants.
    assert len(seen) == len(GOLD_VARIANTS)


def test_the_answer_string_moves_no_extended_feature_either() -> None:
    """Feature 10 is the one that could plausibly read it, so all ten are checked."""
    raw = [0.4, 0.1, 0.9, 0.2, 0.7]
    rows_by_answer = []
    for answer in ("Ernest Rutherford", "1899", "Manchester", "yes"):
        record = make_record(
            answer=answer, feature_names=ALL_TEN, extras={DENSE_SCORE_EXTRA: raw}
        )
        assert record.answer == answer
        rows_by_answer.append([dict(chunk.features) for chunk in record.pool])
    assert all(rows == rows_by_answer[0] for rows in rows_by_answer)


def test_no_extended_feature_name_can_reach_a_chunk_as_a_label() -> None:
    """The schema blocklist still guards the wider feature set."""
    record = make_record(feature_names=ALL_TEN, extras={DENSE_SCORE_EXTRA: [0.1] * 5})
    for chunk in record.pool:
        assert not {"gold", "is_gold", "answer", "label"} & set(chunk.features)


# --------------------------------------------------------------------------
# Extras are inputs, not a mutable back channel
# --------------------------------------------------------------------------


def test_extras_are_copied_so_a_later_mutation_cannot_change_a_built_pool() -> None:
    """An extractor reads a snapshot; otherwise the value a chunk carries would
    depend on when it was read."""
    supplied = {DENSE_SCORE_EXTRA: [0.1, 0.5, 0.9]}
    context = pool_context(3, extras=supplied)
    before = REGISTRY.get("dense_score").extract(context)
    supplied[DENSE_SCORE_EXTRA] = [9.9, 0.0, 0.0]
    assert REGISTRY.get("dense_score").extract(context) == before


def test_extras_cannot_be_written_through_the_context() -> None:
    context = pool_context(3)
    with pytest.raises(TypeError):
        context.extras["smuggled"] = [1.0, 1.0, 1.0]  # type: ignore[index]


def test_an_unused_extra_is_carried_without_becoming_a_feature() -> None:
    """Supplying more than a subset needs must not widen the subset."""
    context = pool_context(3, extras={DENSE_SCORE_EXTRA: [0.1, 0.2, 0.3], "unused": [1, 2, 3]})
    rows = REGISTRY.extract_pool(("position", "dense_score"), context)
    assert all(set(row) == {"position", "dense_score"} for row in rows)
