"""Identity invariants pin model, decoding, prompt, scorer and their digests.

These tests are deliberately offline: an experiment identity must be fully
auditable before an executor is allowed to load a model or contact any service.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from fuzzy_context.evaluation.protocol import EvaluationIdentity
from fuzzy_context.llm.identity import (
    DecodingConfig,
    ModelSnapshot,
    RunIdentity,
    sha256_mapping,
)
from fuzzy_context.llm.prompts import ANSWER_WITH_CONTEXT_V1, TEMPLATES
from fuzzy_context.llm.scorer import SCORER_VERSION


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_REVISION = "0123456789abcdef0123456789abcdef01234567"


def snapshot() -> ModelSnapshot:
    return ModelSnapshot(repository="research/tiny-model", revision=_REVISION)


def identity(template: str = ANSWER_WITH_CONTEXT_V1) -> RunIdentity:
    return RunIdentity(
        snapshot=snapshot(),
        prompt_template=template,
        decoding=DecodingConfig(),
        scorer_version=SCORER_VERSION,
    )


@pytest.mark.parametrize("revision", ["", "   ", "main", "master", "HEAD", "latest"])
def test_model_snapshot_refuses_every_moving_pointer(revision: str) -> None:
    with pytest.raises(ValueError, match="moving pointer"):
        ModelSnapshot(repository="research/tiny-model", revision=revision)


@pytest.mark.parametrize(
    "revision",
    [
        "a" * 39,
        "a" * 41,
        "A" * 40,
        "g" * 40,
        "0" * 39 + "-",
    ],
    ids=["short", "long", "uppercase", "non-hex-letter", "non-hex-symbol"],
)
def test_model_snapshot_refuses_malformed_commit_sha(revision: str) -> None:
    with pytest.raises(ValueError, match="40-char lowercase sha"):
        ModelSnapshot(repository="research/tiny-model", revision=revision)


@pytest.mark.parametrize("field", ["temperature", "top_p"])
def test_greedy_decoding_refuses_sampling_parameters_that_mislead_the_reader(
    field: str,
) -> None:
    values = {"temperature": None, "top_p": None, field: 0.8}
    with pytest.raises(ValueError, match="greedy decoding"):
        DecodingConfig(do_sample=False, **values)


def test_sampling_requires_an_explicit_temperature() -> None:
    with pytest.raises(ValueError, match="state its temperature"):
        DecodingConfig(do_sample=True, temperature=None, top_p=0.9)


def test_decoding_digest_is_stable_in_a_fresh_process() -> None:
    config = DecodingConfig(
        max_new_tokens=47,
        do_sample=True,
        temperature=0.65,
        top_p=0.92,
        seed=17,
    )
    script = (
        "from fuzzy_context.llm.identity import DecodingConfig; "
        "print(DecodingConfig(max_new_tokens=47, do_sample=True, "
        "temperature=0.65, top_p=0.92, seed=17).digest)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_PROJECT_ROOT),
        env={**os.environ, "PYTHONPATH": str(_PROJECT_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == config.digest


@pytest.mark.parametrize(
    "field, changed_value",
    [
        ("max_new_tokens", 48),
        ("do_sample", False),
        ("temperature", 0.66),
        ("top_p", 0.91),
        ("seed", 18),
    ],
)
def test_decoding_digest_includes_every_declared_field(
    field: str, changed_value: object
) -> None:
    config = DecodingConfig(
        max_new_tokens=47,
        do_sample=True,
        temperature=0.65,
        top_p=0.92,
        seed=17,
    )
    changed = config.describe()
    changed[field] = changed_value

    # Hashing the serialized declaration directly isolates one field at a time,
    # including do_sample whose valid constructor states constrain temperature.
    assert sha256_mapping(changed) != config.digest


def test_sha256_mapping_is_canonical_across_key_order() -> None:
    forward = {"model": "tiny", "seed": 17, "nested": {"enabled": True}}
    backward = {"nested": {"enabled": True}, "seed": 17, "model": "tiny"}
    assert sha256_mapping(forward) == sha256_mapping(backward)


@pytest.mark.parametrize(
    "template",
    [
        "Question: {question}",
        "Context: {context}",
        "Question and context are described only in prose.",
    ],
    ids=["missing-context", "missing-question", "missing-both"],
)
def test_run_identity_requires_both_template_placeholders(template: str) -> None:
    with pytest.raises(ValueError, match=r"must contain \{context\} and \{question\}"):
        identity(template)


@pytest.mark.parametrize("version", ["", "   "])
def test_run_identity_requires_a_nonempty_scorer_version(version: str) -> None:
    with pytest.raises(ValueError, match="scorer must be versioned"):
        RunIdentity(
            snapshot=snapshot(),
            prompt_template=ANSWER_WITH_CONTEXT_V1,
            decoding=DecodingConfig(),
            scorer_version=version,
        )


def test_run_identity_bridges_to_a_valid_evaluation_identity() -> None:
    run = identity()
    evaluation = run.as_evaluation_identity()

    assert isinstance(evaluation, EvaluationIdentity)
    assert evaluation.model_snapshot == run.snapshot.identifier
    assert evaluation.prompt_sha256 == run.prompt_digest
    assert evaluation.decoding_sha256 == run.decoding.digest
    assert evaluation.scorer_version == SCORER_VERSION
    assert len(evaluation.prompt_sha256) == len(evaluation.decoding_sha256) == 64


@pytest.mark.parametrize("name, template", TEMPLATES.items())
def test_every_versioned_template_declares_inputs_and_builds_an_identity(
    name: str, template: str
) -> None:
    assert name
    assert "{context}" in template
    assert "{question}" in template
    assert isinstance(identity(template).as_evaluation_identity(), EvaluationIdentity)
