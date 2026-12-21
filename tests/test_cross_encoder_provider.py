from __future__ import annotations

import math
import sys

import pytest

from fuzzy_context.data.cross_encoder_provider import (
    CROSS_ENCODER_BATCH_SIZE,
    CROSS_ENCODER_MAX_LENGTH,
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_CROSS_ENCODER_REVISION,
    TransformerCrossEncoderScorer,
    stable_sigmoid,
)


def test_provider_is_lazy_and_identity_freezes_the_offline_run() -> None:
    scorer = TransformerCrossEncoderScorer()
    assert scorer._model is None and scorer._tokenizer is None
    identity = scorer.identity
    assert identity["cross_encoder_model_id"] == DEFAULT_CROSS_ENCODER_MODEL
    assert identity["cross_encoder_model_revision"] == DEFAULT_CROSS_ENCODER_REVISION
    assert identity["cross_encoder_local_files_only"] is True
    assert identity["cross_encoder_use_safetensors"] is True
    assert identity["cross_encoder_device"] == "cpu"
    assert identity["cross_encoder_dtype"] == "float32"
    assert identity["cross_encoder_max_length"] == CROSS_ENCODER_MAX_LENGTH == 512
    assert identity["cross_encoder_batch_size"] == CROSS_ENCODER_BATCH_SIZE == 32
    assert len(identity["cross_encoder_config_sha256"]) == 64
    assert len(identity["cross_encoder_weights_sha256"]) == 64


def test_empty_pool_does_not_load_any_runtime() -> None:
    scorer = TransformerCrossEncoderScorer()
    before = set(sys.modules)
    assert scorer.score("valid question", ()) == []
    assert scorer._model is None
    assert not ({"torch", "transformers"} - before) & set(sys.modules)


@pytest.mark.parametrize("logit", [-1000.0, -1.0, 0.0, 1.0, 1000.0])
def test_stable_sigmoid_is_finite_and_monotone(logit: float) -> None:
    score = stable_sigmoid(logit)
    assert math.isfinite(score) and 0.0 <= score <= 1.0


def test_stable_sigmoid_extremes_do_not_overflow() -> None:
    assert stable_sigmoid(-1000.0) == 0.0
    assert stable_sigmoid(1000.0) == 1.0
    with pytest.raises(ValueError, match="not finite"):
        stable_sigmoid(float("nan"))


def test_empty_question_is_rejected_before_loading() -> None:
    scorer = TransformerCrossEncoderScorer()
    with pytest.raises(ValueError, match="non-empty"):
        scorer.score(" ", ("paragraph",))
    assert scorer._model is None
