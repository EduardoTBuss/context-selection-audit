"""Offline, pinned inference provider for the Item 12 cross-encoder.

Construction is deliberately cheap and imports no model runtime.  The tokenizer
and model are loaded from the local Hugging Face snapshot on the first non-empty
scoring call.  Every inference choice below is frozen by the 2026-09-22 Item 12
implementation decision; callers cannot tune it through this provider.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import exp, isfinite
from typing import Protocol

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_CROSS_ENCODER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
CROSS_ENCODER_CONFIG_SHA256 = (
    "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc"
)
CROSS_ENCODER_WEIGHTS_SHA256 = (
    "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
)
UPSTREAM_CONFIG_NAME_OR_PATH = "cross-encoder/ms-marco-MiniLM-L-12-v2"
CROSS_ENCODER_MAX_LENGTH = 512
CROSS_ENCODER_BATCH_SIZE = 32


def stable_sigmoid(logit: float) -> float:
    """Numerically stable scalar sigmoid with an explicit finite contract."""
    value = float(logit)
    if not isfinite(value):
        raise ValueError(f"cross-encoder logit {value} is not finite")
    if value >= 0.0:
        z = exp(-value)
        score = 1.0 / (1.0 + z)
    else:
        z = exp(value)
        score = z / (1.0 + z)
    if not isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"cross-encoder sigmoid produced invalid score {score}")
    return score


class CrossEncoderScorer(Protocol):
    """The runner-facing contract for one question and its candidate pool."""

    @property
    def identity(self) -> dict[str, object]:
        ...

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """Return sigmoid scores in pool order."""
        ...

    def score_with_logits(
        self, question: str, texts: Sequence[str]
    ) -> tuple[list[float], list[float]]:
        """Return ``(logits, sigmoid_scores)`` from one inference pass."""
        ...


class TransformerCrossEncoderScorer:
    """Frozen MS MARCO cross-encoder inference on CPU in float32."""

    def __init__(self) -> None:
        self._tokenizer = None
        self._model = None

    @property
    def identity(self) -> dict[str, object]:
        """Complete JSON-serialisable inference identity for the run manifest."""
        return {
            "cross_encoder_model_id": DEFAULT_CROSS_ENCODER_MODEL,
            "cross_encoder_model_revision": DEFAULT_CROSS_ENCODER_REVISION,
            "cross_encoder_config_sha256": CROSS_ENCODER_CONFIG_SHA256,
            "cross_encoder_weights_file": "model.safetensors",
            "cross_encoder_weights_sha256": CROSS_ENCODER_WEIGHTS_SHA256,
            "cross_encoder_upstream_config_name_or_path": UPSTREAM_CONFIG_NAME_OR_PATH,
            "cross_encoder_device": "cpu",
            "cross_encoder_dtype": "float32",
            "cross_encoder_local_files_only": True,
            "cross_encoder_use_safetensors": True,
            "cross_encoder_pair_order": ["question", "paragraph"],
            "cross_encoder_max_length": CROSS_ENCODER_MAX_LENGTH,
            "cross_encoder_truncation": "longest_first",
            "cross_encoder_padding": "longest_in_batch",
            "cross_encoder_batch_size": CROSS_ENCODER_BATCH_SIZE,
            "cross_encoder_output": "single_logit",
            "cross_encoder_score_transform": "stable_sigmoid",
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            DEFAULT_CROSS_ENCODER_MODEL,
            revision=DEFAULT_CROSS_ENCODER_REVISION,
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            DEFAULT_CROSS_ENCODER_MODEL,
            revision=DEFAULT_CROSS_ENCODER_REVISION,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
        )
        model.to(device="cpu", dtype=torch.float32)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model

    def score_logits(self, question: str, texts: Sequence[str]) -> list[float]:
        """Return exactly one finite logit per pair, preserving pool order."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        paragraphs = list(texts)
        if any(not isinstance(text, str) for text in paragraphs):
            raise TypeError("cross-encoder paragraphs must be strings")
        if not paragraphs:
            return []

        import torch

        self._ensure_loaded()
        logits: list[float] = []
        for start in range(0, len(paragraphs), CROSS_ENCODER_BATCH_SIZE):
            batch_texts = paragraphs[start : start + CROSS_ENCODER_BATCH_SIZE]
            encoded = self._tokenizer(  # type: ignore[misc]
                [question] * len(batch_texts),
                batch_texts,
                padding=True,
                truncation="longest_first",
                max_length=CROSS_ENCODER_MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {
                key: value.to("cpu") if hasattr(value, "to") else value
                for key, value in encoded.items()
            }
            with torch.inference_mode():
                output = self._model(**encoded)  # type: ignore[misc]
            tensor = output.logits
            if tensor.ndim != 2 or tuple(tensor.shape) != (len(batch_texts), 1):
                raise ValueError(
                    "cross-encoder must return exactly one logit per pair; "
                    f"got shape {tuple(tensor.shape)}"
                )
            batch_logits = (
                tensor[:, 0]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .tolist()
            )
            for value in batch_logits:
                numeric = float(value)
                if not isfinite(numeric):
                    raise ValueError(f"cross-encoder logit {numeric} is not finite")
                logits.append(numeric)

        if len(logits) != len(paragraphs):
            raise RuntimeError("cross-encoder returned an incomplete pool")
        return logits

    def score_with_logits(
        self, question: str, texts: Sequence[str]
    ) -> tuple[list[float], list[float]]:
        logits = self.score_logits(question, texts)
        return logits, [stable_sigmoid(logit) for logit in logits]

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return self.score_with_logits(question, texts)[1]


# Concise alias for callers that do not need to name the implementation detail.
CrossEncoderProvider = TransformerCrossEncoderScorer
