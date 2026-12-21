"""No gold label reaches the selector. The project's most important contract.

Invariant A, in its own file because it is the one that has already been broken
once and because it is enforced in three different places at once:

  (a) ``CandidateChunk.features`` refuses label names      -> test_schema_immutability
  (b) ``PoolContext`` carries no gold field, so an extractor has nothing to read
  (c) the adapter computes FEATURES FIRST and attaches gold AFTERWARDS

For (c) the runtime test pins the consequence (the same pool with a different
gold set produces bit-identical features) and the AST test pins the ordering
itself, because a pure reordering of the adapter is otherwise invisible from the
outside until the day someone makes an extractor read the label.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import re
from pathlib import Path

import pytest

from conftest import hotpot_row, make_record, word_tokens
from fuzzy_context.data import hotpotqa
from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.features.registry import FeatureRegistry, FeatureSpec
from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector

GOLD_WORDS = re.compile(
    r"gold|label|is_gold|answer|target|supporting|\by\b|correct", re.IGNORECASE
)

GOLD_VARIANTS = [
    ("Alpha Particle", "Ernest Rutherford"),
    ("Beta Decay",),
    ("Gamma Ray", "Helium"),
    ("Alpha Particle",),
    ("Alpha Particle", "Beta Decay", "Gamma Ray", "Helium", "Ernest Rutherford"),
]


class ContextProbe:
    """A real extractor that keeps every ``PoolContext`` it was handed."""

    def __init__(self) -> None:
        self.contexts: list[PoolContext] = []

    def __call__(self, context: PoolContext) -> list[float]:
        self.contexts.append(context)
        return [0.5] * context.size


def probe_registry(probe: ContextProbe) -> FeatureRegistry:
    """A registry with the five real specs plus one observing probe."""
    registry = FeatureRegistry()
    for spec in REGISTRY.specs():
        registry.register(spec)
    registry.register(
        FeatureSpec(
            name="probe_signal",
            # 14 and 15 are free slots of the tier that has not been registered;
            # the probes borrow them so they never collide with a real feature.
            inventory_id=14,
            tier="probe",
            justification=(
                "Test-only observer that records exactly what an extractor can see, "
                "so the gold-isolation contract is checked and not assumed."
            ),
            source_datasets=("hotpotqa",),
            extractor=probe,
        )
    )
    return registry


# --------------------------------------------------------------------------
# A(b). PoolContext structurally cannot carry gold
# --------------------------------------------------------------------------


def test_pool_context_declares_no_gold_bearing_field() -> None:
    names = [field.name for field in dataclasses.fields(PoolContext)]
    assert names == ["question", "texts", "token_counts", "budget_tokens", "dataset_id",
                     "extras"]
    assert not [name for name in names if GOLD_WORDS.search(name)]


def test_pool_context_exposes_no_gold_bearing_attribute_at_all() -> None:
    context = PoolContext(
        question="who named the alpha particle",
        texts=("a b c", "d e f"),
        token_counts=(3, 3),
        budget_tokens=256,
        dataset_id="hotpotqa",
    )
    public = [name for name in dir(context) if not name.startswith("_")]
    assert not [name for name in public if GOLD_WORDS.search(name)], public
    # __slots__ closes the late-attachment hatch too.
    for attribute in ("gold", "is_gold", "gold_chunk_ids", "answer"):
        assert not hasattr(context, attribute)
        # frozen + slots: CPython 3.11 raises TypeError from the generated
        # __setattr__ instead of FrozenInstanceError. Either way it is refused.
        with pytest.raises((AttributeError, TypeError, dataclasses.FrozenInstanceError)):
            setattr(context, attribute, "leak")
        assert not hasattr(context, attribute)


@pytest.mark.parametrize("keyword", ["gold_chunk_ids", "is_gold", "answer", "labels"])
def test_pool_context_refuses_a_gold_keyword_at_construction(keyword: str) -> None:
    with pytest.raises(TypeError):
        PoolContext(
            question="q",
            texts=("a",),
            token_counts=(1,),
            budget_tokens=16,
            dataset_id="hotpotqa",
            **{keyword: ["anything"]},
        )


def test_candidate_chunk_declares_no_gold_field_while_the_record_owns_it() -> None:
    chunk_fields = {field.name for field in dataclasses.fields(CandidateChunk)}
    assert not {name for name in chunk_fields if GOLD_WORDS.search(name)}
    record_fields = {field.name for field in dataclasses.fields(QuestionRecord)}
    assert "gold_chunk_ids" in record_fields
    assert "answer" in record_fields


# --------------------------------------------------------------------------
# A(c). Features first, gold afterwards - the runtime consequence
# --------------------------------------------------------------------------


def test_features_are_identical_whatever_the_gold_set_is() -> None:
    baseline = make_record(gold_titles=GOLD_VARIANTS[0])
    baseline_features = [dict(chunk.features) for chunk in baseline.pool]
    seen_gold_sets = {baseline.gold_chunk_ids}

    for titles in GOLD_VARIANTS[1:]:
        variant = make_record(gold_titles=titles)
        assert [dict(c.features) for c in variant.pool] == baseline_features
        assert [c.chunk_id for c in variant.pool] == [c.chunk_id for c in baseline.pool]
        assert [c.token_count for c in variant.pool] == [c.token_count for c in baseline.pool]
        seen_gold_sets.add(variant.gold_chunk_ids)

    # Not vacuous: the gold sets really did differ across the variants.
    assert len(seen_gold_sets) == len(GOLD_VARIANTS)


def test_a_record_with_no_supporting_facts_produces_the_same_features() -> None:
    with_gold = make_record(gold_titles=("Alpha Particle",))
    without_gold = make_record(gold_titles=())
    assert without_gold.gold_chunk_ids == frozenset()
    assert with_gold.gold_chunk_ids
    assert [dict(c.features) for c in without_gold.pool] == [
        dict(c.features) for c in with_gold.pool
    ]


def test_what_the_extractor_sees_does_not_depend_on_the_gold_set(monkeypatch) -> None:
    probe = ContextProbe()
    monkeypatch.setattr(hotpotqa, "REGISTRY", probe_registry(probe))

    for titles in GOLD_VARIANTS:
        hotpotqa.build_record(
            hotpot_row(gold_titles=titles),
            split="train",
            count_tokens=word_tokens,
            budget_tokens=512,
            feature_names=("relevance", "probe_signal"),
        )

    assert len(probe.contexts) == len(GOLD_VARIANTS)
    first = probe.contexts[0]
    assert all(context == first for context in probe.contexts)
    # And what it saw carries no side channel: no extras, and the answer string
    # is nowhere in the question the extractor receives.
    assert dict(first.extras) == {}
    assert "Rutherford" not in first.question
    assert first.size == 5


def test_a_feature_named_like_a_label_can_never_reach_a_chunk(monkeypatch) -> None:
    """Even if someone registers a leaking extractor, the schema stops it."""
    leaking = FeatureRegistry()
    for spec in REGISTRY.specs():
        leaking.register(spec)
    leaking.register(
        FeatureSpec(
            name="is_gold",
            inventory_id=15,
            tier="probe",
            justification=(
                "Test-only leak attempt: a registered feature whose name is the label "
                "itself, to prove the schema boundary still refuses it."
            ),
            source_datasets=("hotpotqa",),
            extractor=lambda context: [1.0] * context.size,
        )
    )
    monkeypatch.setattr(hotpotqa, "REGISTRY", leaking)

    with pytest.raises(ValueError, match="is a label, not an inference-time feature"):
        hotpotqa.build_record(
            hotpot_row(),
            split="train",
            count_tokens=word_tokens,
            budget_tokens=512,
            feature_names=("relevance", "is_gold"),
        )

    # Through the streaming API it RAISES too, and that is the point of the fix
    # made on 2026-09-19. The adapter used to catch a bare ValueError, so a
    # label-named feature - or any broken feature vector - made this generator
    # yield ZERO records in silence. Now only GoldNotInPool is swallowed, so a
    # genuine defect reaches the caller instead of looking like an empty dataset.
    with pytest.raises(ValueError, match="is a label, not an inference-time feature"):
        list(
            hotpotqa.build_records(
                [hotpot_row()],
                split="train",
                count_tokens=word_tokens,
                budget_tokens=512,
                feature_names=("relevance", "is_gold"),
            )
        )


# --------------------------------------------------------------------------
# A(c). Features first, gold afterwards - the ordering itself
# --------------------------------------------------------------------------


def _function_ast(function) -> ast.FunctionDef:
    source = inspect.getsource(function)
    return ast.parse(inspect.cleandoc(source)).body[0]  # type: ignore[return-value]


def _names_in(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            found.add(child.id)
        elif isinstance(child, ast.Attribute):
            found.add(child.attr)
        elif isinstance(child, ast.Constant) and isinstance(child.value, str):
            found.add(child.value)
    return found


def test_adapter_builds_features_before_it_knows_the_gold_set() -> None:
    """This is the test that fails if someone inverts the order in the adapter."""
    tree = _function_ast(hotpotqa.build_record)

    extract_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "extract_pool"
    ]
    assert len(extract_calls) == 1, "the adapter must extract the pool exactly once"

    gold_assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and GOLD_WORDS.search(target.id)
            for target in node.targets
        )
    ]
    assert gold_assignments, "the adapter must build a gold set somewhere"

    gold_ids = [
        node
        for node in gold_assignments
        if any(isinstance(t, ast.Name) and t.id == "gold_ids" for t in node.targets)
    ]
    assert len(gold_ids) == 1
    assert extract_calls[0].lineno < gold_ids[0].lineno, (
        "features must be computed BEFORE the gold set is attached; inverting this "
        "order is how the label reaches the selector"
    )


def test_nothing_gold_flows_into_the_pool_context_or_the_extraction_call() -> None:
    tree = _function_ast(hotpotqa.build_record)

    pool_context_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "PoolContext"
    ]
    assert len(pool_context_calls) == 1
    extract_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "extract_pool"
    ]

    for call in pool_context_calls + extract_calls:
        leaking = {name for name in _names_in(call) if GOLD_WORDS.search(name)}
        assert not leaking, f"a gold-bearing value is passed to the extractors: {leaking}"


def test_the_adapter_module_never_imports_a_gold_aware_helper() -> None:
    source = Path(inspect.getfile(hotpotqa)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert not {name for name in imported if GOLD_WORDS.search(name)}, imported


# --------------------------------------------------------------------------
# A. The label does not leak through the audit trail either
# --------------------------------------------------------------------------


def test_a_serialised_selection_trace_carries_no_label(record) -> None:
    trace = AdaptiveFuzzySelector().select(record.pool, ContextBudget(64))
    payload = json.loads(json.dumps(dataclasses.asdict(trace)))

    def walk(node) -> list[str]:
        keys: list[str] = []
        if isinstance(node, dict):
            for key, value in node.items():
                keys.append(key)
                keys.extend(walk(value))
        elif isinstance(node, (list, tuple)):
            for item in node:
                keys.extend(walk(item))
        return keys

    keys = walk(payload)
    assert keys
    assert not [key for key in keys if GOLD_WORDS.search(key)], sorted(set(keys))
    assert trace.total_tokens <= 64


def test_gold_lives_on_the_record_and_is_reported_as_evidence_recall(record) -> None:
    assert record.n_gold == 2
    assert all(chunk_id in {c.chunk_id for c in record.pool} for chunk_id in record.gold_chunk_ids)
    assert record.is_gold(sorted(record.gold_chunk_ids)[0])
    assert not record.is_gold("hotpotqa:q0001#99")
    assert 0 < record.gold_tokens < record.total_tokens


def test_records_whose_gold_paragraphs_are_absent_are_dropped_not_silently_kept() -> None:
    rows = [
        hotpot_row(row_id="keep", gold_titles=("Alpha Particle",)),
        hotpot_row(row_id="drop", gold_titles=("A Paragraph Not In The Pool",)),
    ]
    produced = list(
        hotpotqa.build_records(
            rows, split="train", count_tokens=word_tokens, budget_tokens=512
        )
    )
    assert [record.question_id for record in produced] == ["hotpotqa:keep"]
    assert all(record.gold_chunk_ids for record in produced)


def test_the_limit_is_counted_in_produced_records_not_in_rows_read() -> None:
    rows = [
        hotpot_row(row_id="drop", gold_titles=("Absent Title",)),
        hotpot_row(row_id="a", gold_titles=("Alpha Particle",)),
        hotpot_row(row_id="b", gold_titles=("Beta Decay",)),
    ]
    produced = list(
        hotpotqa.build_records(
            rows, split="train", count_tokens=word_tokens, budget_tokens=512, limit=1
        )
    )
    assert [record.question_id for record in produced] == ["hotpotqa:a"]
