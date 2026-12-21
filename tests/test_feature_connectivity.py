"""Feature 9 (``connectivity``) is a COUNT over pairs; feature 2 is a MAX.

Invariant covered: connectivity is not redundancy relabelled. Both are built
from lexical overlap, so the claim can only be defended by pools where the two
columns DISAGREE, and that is what this file is. Two such pools are pinned:

* ``DUPLICATE_PAIR`` - one duplicated pair inside an otherwise unrelated pool.
  Redundancy saturates at 1.0 for the twins; connectivity gives them 1/(n-1),
  i.e. almost nothing. A MAX cannot tell "one twin" from "a hub".
* ``HUB`` - one bridge paragraph that touches every other candidate while no
  two others touch each other. Connectivity separates it perfectly; redundancy
  is FLAT across the whole pool and sees nothing.

The second one is the multi-hop case the feature exists for: the bridge
paragraph of a chain scores poorly against the question on its own, and its
value is that it links two other candidates.

⚠️ These tests prove the two features CAN differ. They do not prove the two
columns are uncorrelated on real HotpotQA pools - that is item 6's measurement,
and this file must not be cited as if it settled it.
"""

from __future__ import annotations

import pytest

from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.features.connectivity import (
    DEFAULT_MAX_DF_RATIO,
    DEFAULT_MIN_SHARED_TERMS,
    pool_connectivity,
)
from fuzzy_context.features.primitives import static_redundancy

_DUPLICATE = "Helium is a noble gas with two protons."
DUPLICATE_PAIR = (
    _DUPLICATE,
    _DUPLICATE,
    "Sourdough fermentation relies on wild yeast bacteria.",
    "Arctic terns migrate between polar regions yearly.",
    "Diesel locomotives convert chemical energy into traction.",
    "Cuneiform tablets recorded barley rations in Uruk.",
)

# A bridge paragraph plus four leaves that share nothing with each other.
HUB = (
    "bridge alpha beta gamma delta",
    "alpha oranges",
    "beta plums",
    "gamma cherries",
    "delta mangoes",
)


def pool_context(texts: tuple[str, ...]) -> PoolContext:
    return PoolContext(
        question="who named the alpha particle",
        texts=texts,
        token_counts=tuple(len(text.split()) for text in texts),
        budget_tokens=256,
        dataset_id="hotpotqa",
    )


# --------------------------------------------------------------------------
# The property that makes feature 9 different from feature 2
# --------------------------------------------------------------------------


def test_a_duplicated_pair_saturates_redundancy_and_barely_moves_connectivity() -> None:
    """🔴 The evidence that connectivity is NOT redundancy renamed.

    MAX versus COUNT: the twins are each other's single most similar candidate
    (redundancy 1.0) while touching exactly one of the five others
    (connectivity 1/5). A reviewer asking "isn't 9 just 2?" is answered here.
    """
    redundancy = static_redundancy(DUPLICATE_PAIR)
    connectivity = pool_connectivity(DUPLICATE_PAIR)
    size = len(DUPLICATE_PAIR)

    assert redundancy[0] == 1.0 and redundancy[1] == 1.0
    assert connectivity[0] == pytest.approx(1 / (size - 1))
    assert connectivity[1] == pytest.approx(1 / (size - 1))
    assert connectivity[0] < 0.25
    # The rest of the pool is unrelated on both columns.
    assert redundancy[2:] == [0.0, 0.0, 0.0, 0.0]
    assert connectivity[2:] == [0.0, 0.0, 0.0, 0.0]


def test_a_hub_paragraph_is_invisible_to_redundancy_and_maximal_for_connectivity() -> None:
    """The multi-hop case: a bridge that links everything without duplicating it.

    Redundancy is FLAT here - every candidate has the same maximum pairwise
    Jaccard - so it cannot rank the bridge at all. Connectivity puts it at 1.0
    and the leaves at 0.25.
    """
    redundancy = static_redundancy(HUB)
    connectivity = pool_connectivity(HUB)

    assert len(set(round(value, 9) for value in redundancy)) == 1, redundancy
    assert connectivity[0] == 1.0
    assert connectivity[1:] == [0.25, 0.25, 0.25, 0.25]
    assert connectivity.index(max(connectivity)) == 0


def test_the_two_columns_disagree_through_the_registry_as_well() -> None:
    rows = REGISTRY.extract_pool(("redundancy", "connectivity"), pool_context(HUB))
    redundancy = [row["redundancy"] for row in rows]
    connectivity = [row["connectivity"] for row in rows]
    assert redundancy != connectivity
    assert max(connectivity) - min(connectivity) > max(redundancy) - min(redundancy)


# --------------------------------------------------------------------------
# The shape of the degree itself
# --------------------------------------------------------------------------


def test_a_candidate_linked_to_everyone_scores_exactly_one() -> None:
    texts = ("alpha zzz", "alpha yyy", "alpha www", "alpha vvv")
    # 'alpha' is in 4 of 4 documents: df 4 > 0.9*4 = 3.6, so it is CUT and the
    # pool is fully disconnected. Adding one candidate without it keeps 'alpha'
    # discriminative, and then the four are a clique.
    values = pool_connectivity(texts + ("qqq ppp",))
    assert values[:4] == [0.75, 0.75, 0.75, 0.75]
    assert values[4] == 0.0


def test_a_pool_where_nobody_shares_a_term_is_entirely_isolated() -> None:
    values = pool_connectivity(("alpha", "beta", "gamma", "delta"))
    assert values == [0.0, 0.0, 0.0, 0.0]


def test_connectivity_is_symmetric_so_a_link_raises_both_endpoints() -> None:
    values = pool_connectivity(("alpha shared", "beta shared", "gamma", "delta"))
    assert values[0] == values[1]
    assert values[0] > 0.0
    assert values[2] == values[3] == 0.0


def test_a_chain_gives_the_middle_link_the_highest_degree() -> None:
    """The shape the feature is named after: a chain, not a cluster."""
    values = pool_connectivity(("alpha beta", "beta gamma", "gamma delta", "zzz yyy"))
    assert values == [pytest.approx(1 / 3), pytest.approx(2 / 3), pytest.approx(1 / 3), 0.0]


def test_pool_order_does_not_change_anybodys_degree() -> None:
    """The graph is a set of edges; reading the pool backwards must not move it."""
    forward = pool_connectivity(HUB)
    backward = pool_connectivity(tuple(reversed(HUB)))
    assert backward == list(reversed(forward))


# --------------------------------------------------------------------------
# The declared degenerate cases
# --------------------------------------------------------------------------


def test_a_pool_of_one_is_isolated_at_zero_and_not_undecided_at_a_half() -> None:
    """Declared decision: nobody to connect to is ISOLATED, not neutral.

    Deliberately different from ``question_coverage``, which returns 0.5 when it
    cannot discriminate. Here 0.0 is a true statement about the graph, so the
    undecided convention does not apply.
    """
    assert pool_connectivity(("alpha beta gamma",)) == [0.0]


def test_an_empty_pool_returns_an_empty_vector_rather_than_raising() -> None:
    assert pool_connectivity(()) == []


def test_two_identical_candidates_in_a_pool_of_two_are_linked() -> None:
    assert pool_connectivity((_DUPLICATE, _DUPLICATE)) == [1.0, 1.0]


def test_a_two_candidate_pool_can_tell_related_from_unrelated() -> None:
    """The degeneracy fixed on 2026-09-19, pinned from the other side.

    Before the fix these three pools all returned [0.0, 0.0]: identical and
    completely unrelated pairs were INDISTINGUISHABLE, which is what made it a
    degeneracy rather than a rounding detail. The document-frequency cut does
    not apply at n = 2, because there "appears in almost every document" and "is
    what links the pair" are the same set.
    """
    assert pool_connectivity((_DUPLICATE, _DUPLICATE)) == [1.0, 1.0]
    assert pool_connectivity(("alpha beta", "gamma delta")) == [0.0, 0.0]
    assert pool_connectivity(("alpha beta", "alpha beta gamma")) == [1.0, 1.0]


def test_an_explicit_max_df_ratio_of_one_is_never_silently_overridden() -> None:
    """max_df_ratio=1.0 means NO filtering, and it is a deliberate escape hatch.

    A first attempt at the two-pool fix capped the cutoff at n-1, which quietly
    ignored this. A parameter a caller sets must not be overridden by a fix for
    an unrelated case, so the clique below is the regression guard.
    """
    texts = ("alpha beta gamma shared", "alpha beta delta shared",
             "alpha epsilon shared", "zeta eta shared")
    assert sum(pool_connectivity(texts, max_df_ratio=1.0)) == 4.0


# --------------------------------------------------------------------------
# Both thresholds are parameters a reviewer can move
# --------------------------------------------------------------------------


def test_the_declared_defaults_are_the_ones_the_registered_extractor_uses() -> None:
    assert DEFAULT_MAX_DF_RATIO == 0.9
    assert DEFAULT_MIN_SHARED_TERMS == 1
    context = pool_context(HUB)
    assert list(REGISTRY.get("connectivity").extract(context)) == pool_connectivity(
        HUB,
        max_df_ratio=DEFAULT_MAX_DF_RATIO,
        min_shared_terms=DEFAULT_MIN_SHARED_TERMS,
    )


def test_lowering_max_df_ratio_makes_the_graph_sparser_never_denser() -> None:
    """Stated direction: a stricter cut removes linking terms, so degrees fall."""
    texts = ("alpha beta gamma shared", "alpha beta delta shared", "alpha epsilon shared",
             "zeta eta shared")
    previous = pool_connectivity(texts, max_df_ratio=1.0)
    assert sum(previous) == 4.0  # 'shared' links everybody: a clique
    for ratio in (0.9, 0.5, 0.2):
        current = pool_connectivity(texts, max_df_ratio=ratio)
        assert sum(current) <= sum(previous), (ratio, current, previous)
        previous = current
    assert previous == [0.0, 0.0, 0.0, 0.0]


def test_raising_min_shared_terms_makes_the_graph_sparser_never_denser() -> None:
    texts = ("alpha beta gamma shared", "alpha beta delta shared", "alpha epsilon shared",
             "zeta eta shared")
    permissive = pool_connectivity(texts, min_shared_terms=1)
    stricter = pool_connectivity(texts, min_shared_terms=2)
    strictest = pool_connectivity(texts, min_shared_terms=3)
    assert sum(permissive) > sum(stricter) > sum(strictest)
    assert strictest == [0.0, 0.0, 0.0, 0.0]
    # The pair sharing TWO discriminative terms survives the stricter cut.
    assert stricter[0] > 0.0 and stricter[1] > 0.0
    assert stricter[2] == 0.0


@pytest.mark.parametrize("ratio", [0.0, -0.5, 1.1])
def test_a_max_df_ratio_outside_its_domain_is_refused(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"max_df_ratio must be in \(0, 1\]"):
        pool_connectivity(HUB, max_df_ratio=ratio)


@pytest.mark.parametrize("minimum", [0, -1])
def test_a_min_shared_terms_below_one_is_refused(minimum: int) -> None:
    # 0 would link every pair, including two candidates sharing nothing.
    with pytest.raises(ValueError, match="min_shared_terms must be at least 1"):
        pool_connectivity(HUB, min_shared_terms=minimum)


# --------------------------------------------------------------------------
# Contract and determinism through the registry
# --------------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 2, 3, 9])
def test_the_extractor_returns_one_value_per_candidate_inside_the_unit_interval(size: int) -> None:
    texts = tuple(f"paragraph {index} shares alpha with the rest" for index in range(size))
    values = REGISTRY.get("connectivity").extract(pool_context(texts))
    assert len(values) == size
    assert all(0.0 <= value <= 1.0 for value in values)


def test_the_same_pool_produces_the_same_vector_every_time() -> None:
    first = pool_connectivity(HUB)
    for _ in range(5):
        assert pool_connectivity(HUB) == first


def test_connectivity_ignores_the_question_entirely() -> None:
    """It is a property of the POOL. A question-dependent degree would be a
    second relevance signal, which is not what feature 9 claims to be."""
    spec = REGISTRY.get("connectivity")
    one = pool_context(HUB)
    other = PoolContext(
        question="where is the marble lion of Chaeronea",
        texts=HUB,
        token_counts=one.token_counts,
        budget_tokens=1024,
        dataset_id="musique",
    )
    assert spec.extract(one) == spec.extract(other)
