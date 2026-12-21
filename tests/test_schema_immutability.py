"""``CandidateChunk.features`` is immutable AND serialisable at the same time.

Invariant B. The audit trail is the point of a ``SelectionTrace``, so the feature
mapping has to survive ``json.dumps``, ``dataclasses.asdict``, ``copy``,
``deepcopy`` and ``pickle`` - a ``MappingProxyType`` was tried here and broke
exactly that. It must still refuse every mutation, and the copy it hands back
must be immutable too, or the guarantee leaks through the serialisation path.

Invariant A(a) also lives here: a label name is refused at the schema boundary.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import pickle

import pytest

from fuzzy_context.schemas import (
    CandidateChunk,
    ContextBudget,
    FrozenFeatures,
    ScoredChunk,
)

FEATURES = {"relevance": 0.7, "reliability": 0.5, "recency": 0.5, "redundancy": 0.2,
            "token_cost": 0.1}

MUTATIONS = {
    "__setitem__": lambda m: m.__setitem__("relevance", 0.0),
    "__delitem__": lambda m: m.__delitem__("relevance"),
    "update": lambda m: m.update({"relevance": 0.0}),
    "update-kwargs": lambda m: m.update(relevance=0.0),
    "pop": lambda m: m.pop("relevance"),
    "popitem": lambda m: m.popitem(),
    "clear": lambda m: m.clear(),
    "setdefault": lambda m: m.setdefault("injected", 1.0),
    "subscript-new-key": lambda m: m.__setitem__("injected", 1.0),
}


def chunk(**overrides) -> CandidateChunk:
    fields: dict = {
        "chunk_id": "c01",
        "text": "an alpha particle is a helium nucleus",
        "token_count": 12,
        "features": dict(FEATURES),
        "question_id": "hotpotqa:q1",
        "dataset_id": "hotpotqa",
    }
    fields.update(overrides)
    return CandidateChunk(**fields)


# --------------------------------------------------------------------------
# B. Every mutating entry point is refused
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_feature_mapping_refuses_every_mutation(name: str) -> None:
    candidate = chunk()
    with pytest.raises(TypeError, match="immutable"):
        MUTATIONS[name](candidate.features)
    assert dict(candidate.features) == FEATURES


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_a_bare_frozen_features_refuses_the_same_mutations(name: str) -> None:
    mapping = FrozenFeatures(FEATURES)
    with pytest.raises(TypeError, match="immutable"):
        MUTATIONS[name](mapping)
    assert dict(mapping) == FEATURES


def test_the_source_dict_cannot_be_used_as_a_back_door() -> None:
    source = dict(FEATURES)
    candidate = chunk(features=source)
    source["relevance"] = 0.0
    source["is_gold_backdoor"] = 1.0
    assert candidate.features["relevance"] == 0.7
    assert "is_gold_backdoor" not in candidate.features


def test_reading_the_mapping_still_works_normally() -> None:
    candidate = chunk()
    assert candidate.feature("relevance") == 0.7
    assert candidate.has("relevance") and not candidate.has("dense_score")
    assert sorted(candidate.features) == sorted(FEATURES)
    assert candidate.relevance == 0.7 and candidate.token_cost == 0.1
    with pytest.raises(KeyError, match="carries no feature 'dense_score'"):
        candidate.feature("dense_score")


def test_inplace_union_is_also_refused() -> None:
    candidate = chunk()
    with pytest.raises(TypeError, match="immutable"):
        candidate.features.__ior__({"injected": 1.0})  # type: ignore[operator]


# --------------------------------------------------------------------------
# B. ... while every serialisation path still works
# --------------------------------------------------------------------------


def test_json_round_trip_preserves_the_features() -> None:
    candidate = chunk()
    encoded = json.dumps(candidate.features, sort_keys=True)
    assert json.loads(encoded) == FEATURES


def test_asdict_works_and_its_output_is_still_immutable() -> None:
    candidate = chunk()
    payload = dataclasses.asdict(candidate)
    assert payload["features"] == FEATURES
    assert payload["chunk_id"] == "c01"
    with pytest.raises(TypeError, match="immutable"):
        payload["features"]["relevance"] = 0.0


def test_asdict_of_a_nested_trace_object_survives() -> None:
    scored = ScoredChunk(
        candidate=chunk(),
        score=0.8,
        effective_redundancy=0.2,
        effective_token_cost=0.1,
    )
    payload = dataclasses.asdict(scored)
    assert payload["candidate"]["features"] == FEATURES
    assert json.loads(json.dumps(payload))["candidate"]["features"] == FEATURES


@pytest.mark.parametrize("clone", [copy.copy, copy.deepcopy])
def test_copies_are_equal_and_still_immutable(clone) -> None:
    candidate = chunk()
    copied = clone(candidate.features)
    assert copied == FEATURES
    assert isinstance(copied, FrozenFeatures)
    with pytest.raises(TypeError, match="immutable"):
        copied["relevance"] = 0.0
    # The original is untouched whatever the copy did.
    assert candidate.features["relevance"] == 0.7


def test_deepcopy_of_the_whole_chunk_keeps_the_guarantee() -> None:
    candidate = copy.deepcopy(chunk())
    assert isinstance(candidate.features, FrozenFeatures)
    with pytest.raises(TypeError, match="immutable"):
        candidate.features["relevance"] = 0.0


def test_pickle_round_trip_rebuilds_an_immutable_mapping() -> None:
    candidate = chunk()
    restored = pickle.loads(pickle.dumps(candidate))
    assert restored == candidate
    assert dict(restored.features) == FEATURES
    assert isinstance(restored.features, FrozenFeatures)
    with pytest.raises(TypeError, match="immutable"):
        restored.features["relevance"] = 0.0


def test_pickle_round_trip_of_the_bare_mapping() -> None:
    restored = pickle.loads(pickle.dumps(FrozenFeatures(FEATURES)))
    assert isinstance(restored, FrozenFeatures)
    assert dict(restored) == FEATURES
    with pytest.raises(TypeError, match="immutable"):
        restored.update({"relevance": 0.0})


# --------------------------------------------------------------------------
# A(a). No label name gets through the schema boundary
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    ["is_gold", "gold", "label", "y", "target", "correct", "answer", "gold_answer"],
)
def test_label_named_features_are_refused(label: str) -> None:
    with pytest.raises(ValueError, match="is a label, not an inference-time feature"):
        chunk(features={**FEATURES, label: 1.0})


@pytest.mark.parametrize(
    "label",
    ["is_gold", "gold", "label", "y", "target", "correct", "answer", "gold_answer"],
)
def test_a_label_is_refused_even_as_the_only_feature(label: str) -> None:
    with pytest.raises(ValueError, match="gold lives in QuestionRecord"):
        chunk(features={label: 0.0})


def test_label_names_are_refused_whatever_their_spelling() -> None:
    for label in ("IS_GOLD", "isGold", "Gold", "is gold", " gold "):
        with pytest.raises(ValueError, match="is a label"):
            chunk(features={**FEATURES, label: 1.0})


# --------------------------------------------------------------------------
# Edge cases that break real software
# --------------------------------------------------------------------------


def test_empty_feature_mapping_is_refused() -> None:
    with pytest.raises(ValueError, match="features must not be empty"):
        chunk(features={})


def test_a_single_feature_chunk_is_valid() -> None:
    candidate = chunk(features={"relevance": 0.4})
    assert dict(candidate.features) == {"relevance": 0.4}
    with pytest.raises(KeyError):
        candidate.reliability


@pytest.mark.parametrize(
    "value", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")]
)
def test_feature_values_outside_the_unit_interval_are_refused(value: float) -> None:
    with pytest.raises(ValueError, match="finite and in"):
        chunk(features={"relevance": value})


@pytest.mark.parametrize("value", [True, False, "0.5", None, [0.5]])
def test_non_numeric_feature_values_are_refused(value: object) -> None:
    with pytest.raises(TypeError, match="must be a real number"):
        chunk(features={"relevance": value})


@pytest.mark.parametrize("name", ["", "   "])
def test_blank_feature_names_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match="feature name"):
        chunk(features={name: 0.5})


def test_features_must_be_a_mapping_not_a_sequence() -> None:
    with pytest.raises(TypeError, match="mapping of feature name to value"):
        chunk(features=[0.5, 0.5])


def test_unicode_survives_ids_and_text() -> None:
    candidate = chunk(
        chunk_id="hotpotqa:ação#00",
        text="partícula α — 日本語 — \U0001f600",
        question_id="hotpotqa:questão",
    )
    assert candidate.chunk_id == "hotpotqa:ação#00"
    assert json.loads(json.dumps(dataclasses.asdict(candidate)))["text"] == candidate.text
    assert hash(candidate) == hash(chunk(
        chunk_id="hotpotqa:ação#00", question_id="hotpotqa:questão"
    ))


def test_a_huge_token_count_is_accepted_and_the_budget_still_binds() -> None:
    candidate = chunk(token_count=10**12)
    assert candidate.token_count == 10**12
    assert ContextBudget(max_tokens=0).max_tokens == 0


def test_chunk_identity_is_the_id_triple_not_the_mapping() -> None:
    a = chunk()
    b = chunk(features={"relevance": 0.1})
    assert hash(a) == hash(b)
    assert a != b
    assert len({a, b}) == 2
