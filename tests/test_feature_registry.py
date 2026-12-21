"""The registry refuses a badly declared feature, and computes only what is asked.

Covers invariants C (a feature is a DECLARED unit: justification, inventory id,
source datasets, callable extractor, output contract) and D (a named subset
computes exactly its own features and nothing else).

Every extractor here is a real function with a call counter, not a mock: this
code base is small and deterministic, so a real object is cheaper to trust.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.features.registry import FeatureRegistry, FeatureSpec

JUSTIFICATION = (
    "A real justification long enough to satisfy section 6.2, which forbids "
    "inventing a feature to fill a count."
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def context(size: int = 3, **overrides: object) -> PoolContext:
    fields: dict = {
        "question": "who named the alpha particle",
        "texts": tuple(f"paragraph number {i} about particles" for i in range(size)),
        "token_counts": tuple(10 + i for i in range(size)),
        "budget_tokens": 256,
        "dataset_id": "hotpotqa",
    }
    fields.update(overrides)
    return PoolContext(**fields)  # type: ignore[arg-type]


class CountingExtractor:
    """A real extractor that records how often it ran."""

    def __init__(self, value: float = 0.5) -> None:
        self.value = value
        self.calls = 0
        self.seen: list[PoolContext] = []

    def __call__(self, ctx: PoolContext) -> list[float]:
        self.calls += 1
        self.seen.append(ctx)
        return [self.value] * ctx.size


_UNSET = object()


def spec(name: str, inventory_id: int, extractor: object = _UNSET, **overrides) -> FeatureSpec:
    fields: dict = {
        "name": name,
        "inventory_id": inventory_id,
        "tier": "core",
        "justification": JUSTIFICATION,
        "source_datasets": ("hotpotqa",),
        "extractor": CountingExtractor() if extractor is _UNSET else extractor,
    }
    fields.update(overrides)
    return FeatureSpec(**fields)


# --------------------------------------------------------------------------
# C. A feature cannot exist without its declaration
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "justification",
    ["", "   ", "too short", "x" * 19, " " * 30],
    ids=["empty", "blank", "short", "19-chars", "whitespace-only"],
)
def test_feature_without_real_justification_is_refused(justification: str) -> None:
    with pytest.raises(ValueError, match="justification"):
        spec("probe", 6, justification=justification)


@pytest.mark.parametrize("inventory_id", [-1, 0, 16, 99, 1000])
def test_inventory_id_outside_the_reviewed_range_is_refused(inventory_id: int) -> None:
    with pytest.raises(ValueError, match="inventory"):
        spec("probe", inventory_id)


@pytest.mark.parametrize("inventory_id", [1, 15])
def test_inventory_range_boundaries_are_accepted(inventory_id: int) -> None:
    assert spec("probe", inventory_id).inventory_id == inventory_id


def test_feature_without_source_dataset_is_refused() -> None:
    with pytest.raises(ValueError, match="where its signal comes from"):
        spec("probe", 6, source_datasets=())


@pytest.mark.parametrize("extractor", [None, "not-callable", 42, [0.5]])
def test_non_callable_extractor_is_refused(extractor: object) -> None:
    with pytest.raises(TypeError, match="callable"):
        spec("probe", 6, extractor=extractor)


@pytest.mark.parametrize("name", ["", "   "])
def test_nameless_feature_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="needs a name"):
        spec(name, 6)


def test_declared_constants_are_frozen_on_the_spec() -> None:
    declared = spec("probe", 6, constant_on={"hotpotqa": "no provenance axis"})
    assert declared.is_degenerate_on("hotpotqa")
    assert not declared.is_degenerate_on("rgb")
    with pytest.raises(TypeError):
        declared.constant_on["musique"] = "invented"  # type: ignore[index]


# --------------------------------------------------------------------------
# C. The registry refuses a duplicate name or a duplicate inventory slot
# --------------------------------------------------------------------------


def test_duplicate_name_and_duplicate_inventory_id_are_both_refused() -> None:
    registry = FeatureRegistry()
    registry.register(spec("relevance", 1))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(spec("relevance", 7))
    with pytest.raises(ValueError, match="already taken by 'relevance'"):
        registry.register(spec("other", 1))
    assert len(registry) == 1


def test_registry_reports_inventory_order_and_fails_loudly_on_unknown_names() -> None:
    registry = FeatureRegistry()
    registry.register(spec("third", 9))
    registry.register(spec("first", 2))
    assert registry.names() == ("first", "third")
    assert [s.inventory_id for s in registry.specs()] == [2, 9]
    assert "first" in registry and "absent" not in registry
    with pytest.raises(KeyError, match="unknown feature 'absent'"):
        registry.get("absent")


# --------------------------------------------------------------------------
# C. The output contract of an extractor is enforced at extraction time
# --------------------------------------------------------------------------


def test_extractor_returning_the_wrong_length_is_barred() -> None:
    short = spec("short", 6, extractor=lambda ctx: [0.5] * (ctx.size - 1))
    with pytest.raises(ValueError, match="returned 2 values for a pool of 3"):
        short.extract(context(3))


@pytest.mark.parametrize("value", [-0.001, 1.001, 2.0, -5.0, float("nan"), float("inf")])
def test_extractor_value_outside_the_unit_interval_is_barred(value: float) -> None:
    rogue = spec("rogue", 6, extractor=lambda ctx: [value] * ctx.size)
    with pytest.raises(ValueError, match="outside"):
        rogue.extract(context())


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_unit_interval_boundaries_are_accepted(value: float) -> None:
    edge = spec("edge", 6, extractor=lambda ctx: [value] * ctx.size)
    assert edge.extract(context()) == (value, value, value)


def test_missing_required_extra_names_the_feature_that_needs_it() -> None:
    needy = spec("needy", 6, requires_extras=("dense_score",))
    with pytest.raises(KeyError, match="needy"):
        needy.extract(context())
    supplied = context(extras={"dense_score": [0.1, 0.2, 0.3]})
    assert needy.extract(supplied) == (0.5, 0.5, 0.5)


# --------------------------------------------------------------------------
# C. PoolContext validates its own shape
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"question": ""}, "question"),
        ({"question": "   "}, "question"),
        ({"texts": ("a", "b"), "token_counts": (1,)}, "same length"),
        ({"texts": (), "token_counts": ()}, "at least one candidate"),
        ({"budget_tokens": 0}, "budget_tokens"),
        ({"budget_tokens": -10}, "budget_tokens"),
        ({"dataset_id": ""}, "dataset_id"),
    ],
    ids=["empty-question", "blank-question", "length-mismatch", "empty-pool",
         "zero-budget", "negative-budget", "empty-dataset"],
)
def test_malformed_pool_context_is_refused(overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        context(**overrides)


def test_single_candidate_pool_is_valid() -> None:
    single = context(texts=("only one",), token_counts=(7,))
    assert single.size == 1


def test_pool_context_extras_cannot_be_mutated_after_construction() -> None:
    ctx = context(extras={"dense_score": [0.1, 0.2, 0.3]})
    with pytest.raises(TypeError):
        ctx.extras["injected"] = 1  # type: ignore[index]
    source = {"dense_score": [0.1, 0.2, 0.3]}
    ctx2 = context(extras=source)
    source["late_addition"] = [0.0]
    assert "late_addition" not in ctx2.extras


# --------------------------------------------------------------------------
# D. A named subset computes exactly what was asked, and nothing else
# --------------------------------------------------------------------------


def test_named_subset_computes_only_the_features_it_declared() -> None:
    asked_a, asked_b, never = CountingExtractor(0.25), CountingExtractor(0.75), CountingExtractor()
    registry = FeatureRegistry()
    registry.register(spec("asked_a", 1, extractor=asked_a))
    registry.register(spec("asked_b", 2, extractor=asked_b))
    registry.register(spec("never_asked", 3, extractor=never))

    rows = registry.extract_pool(("asked_a", "asked_b"), context(3))

    assert len(rows) == 3
    assert all(set(row) == {"asked_a", "asked_b"} for row in rows)
    assert rows[0] == {"asked_a": 0.25, "asked_b": 0.75}
    assert (asked_a.calls, asked_b.calls) == (1, 1)
    # The whole point of the subset: a seven-feature run cannot carry a signal
    # computed for the ten-feature run.
    assert never.calls == 0


def test_real_registry_subset_returns_exactly_the_requested_keys() -> None:
    rows = REGISTRY.extract_pool(("relevance", "token_cost"), context(4))
    assert len(rows) == 4
    for row in rows:
        assert set(row) == {"relevance", "token_cost"}
        assert all(0.0 <= value <= 1.0 for value in row.values())


def test_subset_order_does_not_change_the_values() -> None:
    ctx = context(4)
    forward = REGISTRY.extract_pool(("relevance", "redundancy", "token_cost"), ctx)
    backward = REGISTRY.extract_pool(("token_cost", "redundancy", "relevance"), ctx)
    assert [dict(row) for row in forward] == [dict(row) for row in backward]


def test_empty_duplicated_and_unknown_subsets_are_refused() -> None:
    ctx = context()
    with pytest.raises(ValueError, match="must not be empty"):
        REGISTRY.extract_pool((), ctx)
    with pytest.raises(ValueError, match="duplicate feature names"):
        REGISTRY.extract_pool(("relevance", "relevance"), ctx)
    with pytest.raises(KeyError, match="unknown feature 'not_registered'"):
        REGISTRY.extract_pool(("relevance", "not_registered"), ctx)


def test_registered_features_are_the_declared_inventory() -> None:
    assert REGISTRY.names() == (
        "relevance",
        "redundancy",
        "token_cost",
        "reliability",
        "recency",
        "position",
        "dense_score",
        "question_coverage",
        "connectivity",
        "answer_type_match",
        "cross_encoder",
    )
    assert [s.inventory_id for s in REGISTRY.specs()] == list(range(1, 12))
    assert {s.tier for s in REGISTRY.specs()} == {"core", "extended", "reranker"}
    assert all(len(s.justification.strip()) >= 20 for s in REGISTRY.specs())
    assert all(s.source_datasets for s in REGISTRY.specs())


def test_token_cost_is_the_only_budget_dependent_feature() -> None:
    dependent = {s.name for s in REGISTRY.specs() if s.budget_dependent}
    assert dependent == {"token_cost"}


def test_budget_dependent_feature_really_changes_with_the_budget() -> None:
    spec_ = REGISTRY.get("token_cost")
    small = spec_.extract(context(3, budget_tokens=32))
    large = spec_.extract(context(3, budget_tokens=4096))
    assert small != large
    assert all(s > l for s, l in zip(small, large))
    # And a budget-independent feature does not move.
    relevance = REGISTRY.get("relevance")
    assert relevance.extract(context(3, budget_tokens=32)) == relevance.extract(
        context(3, budget_tokens=4096)
    )


def test_describe_is_machine_readable_for_the_requested_subset() -> None:
    described = REGISTRY.describe(("token_cost",))
    assert len(described) == 1
    entry = described[0]
    assert entry["name"] == "token_cost"
    assert entry["budget_dependent"] is True
    assert entry["inventory_id"] == 3
    assert entry["justification"]
    assert entry["source_datasets"]
    # describe() must hand out copies, not the frozen internals.
    entry["constant_on"]["hotpotqa"] = "tampered"
    assert "hotpotqa" not in REGISTRY.get("token_cost").constant_on


def test_declared_constants_are_stated_not_fabricated() -> None:
    for name in ("reliability", "recency"):
        declared = REGISTRY.get(name)
        assert declared.is_degenerate_on("hotpotqa")
        assert declared.is_degenerate_on("musique")
        assert not declared.is_degenerate_on("rgb")
        values = declared.extract(context(3, dataset_id="hotpotqa"))
        assert values == (0.5, 0.5, 0.5)


def test_declared_constant_feature_demands_its_extra_on_a_dataset_that_has_one() -> None:
    reliability = REGISTRY.get("reliability")
    with pytest.raises(KeyError, match="reliability"):
        reliability.extract(context(3, dataset_id="rgb"))
    supplied = context(3, dataset_id="rgb", extras={"reliability": [0.1, 0.9, 0.4]})
    assert reliability.extract(supplied) == (0.1, 0.9, 0.4)


def test_extra_with_the_wrong_length_is_refused() -> None:
    reliability = REGISTRY.get("reliability")
    bad = context(3, dataset_id="rgb", extras={"reliability": [0.1, 0.9]})
    with pytest.raises(ValueError, match="2 values for 3 chunks"):
        reliability.extract(bad)


# --------------------------------------------------------------------------
# Import hygiene: a production defect, pinned so the fix is noticed
# --------------------------------------------------------------------------


def test_features_package_imports_on_its_own() -> None:
    # A subprocess, because the rest of the session has already imported
    # fuzzy_context.data and would mask the cycle.
    result = subprocess.run(
        [sys.executable, "-c", "import fuzzy_context.features as f; print(len(f.REGISTRY))"],
        capture_output=True,
        text=True,
        cwd=str(_PROJECT_ROOT),
        env={**__import__("os").environ, "PYTHONPATH": str(_PROJECT_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "11"
