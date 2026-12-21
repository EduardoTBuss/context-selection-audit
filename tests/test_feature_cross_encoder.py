from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import make_record
from fuzzy_context.features import (
    CROSS_ENCODER_SCORE_EXTRA,
    PoolContext,
    REGISTRY,
    validate_cross_encoder_scores,
)


def context(scores=(0.1, 0.9)) -> PoolContext:
    return PoolContext(
        question="which paragraph answers this",
        texts=("first", "second"),
        token_counts=(1, 1),
        budget_tokens=256,
        dataset_id="hotpotqa",
        extras={CROSS_ENCODER_SCORE_EXTRA: scores},
    )


def test_feature_11_is_registered_and_preserves_provider_scores() -> None:
    spec = REGISTRY.get("cross_encoder")
    assert spec.inventory_id == 11
    assert spec.requires_extras == (CROSS_ENCODER_SCORE_EXTRA,)
    assert spec.budget_dependent is False
    assert spec.extract(context()) == (0.1, 0.9)


def test_missing_cross_encoder_scores_fail_loudly_without_fallback() -> None:
    bare = PoolContext(
        question="question", texts=("a",), token_counts=(1,),
        budget_tokens=256, dataset_id="hotpotqa",
    )
    with pytest.raises(KeyError, match="cross_encoder_score"):
        REGISTRY.get("cross_encoder").extract(bare)


@pytest.mark.parametrize("scores", [(0.1,), (float("nan"), 0.2), (-0.1, 0.2), (0.2, 1.1)])
def test_malformed_scores_are_rejected(scores) -> None:
    with pytest.raises(ValueError):
        validate_cross_encoder_scores(scores, 2)


def test_adapter_carries_cross_encoder_in_pool_order() -> None:
    values = [0.8, 0.1, 0.6, 0.2, 0.4]
    record = make_record(
        feature_names=("cross_encoder",),
        extras={CROSS_ENCODER_SCORE_EXTRA: values},
    )
    assert [chunk.feature("cross_encoder") for chunk in record.pool] == values


def test_importing_features_does_not_import_model_runtimes() -> None:
    root = Path(__file__).resolve().parents[1]
    probe = (
        "import sys; import fuzzy_context.features; "
        "print('torch' in sys.modules, 'transformers' in sys.modules, "
        "'fuzzy_context.data.cross_encoder_provider' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False False"
