"""The embedding pass behind feature 7, isolated from the feature itself.

Lives in the data layer, not in ``fuzzy_context.features``, for two reasons that
are both load-bearing:

1. ``features`` must not depend on ``data`` - the dependency runs one way, and it
   is what lets ``import fuzzy_context.features`` work with no torch installed.
2. A model is an EXPERIMENTAL IDENTITY, not a utility. The exact repository id
   and revision have to land in the run manifest next to the tokenizer id, the
   seed and the commit, or a dense score is an unreproducible number.

Nothing here is called at import time and nothing here is called by the test
suite: tests supply dense scores through ``PoolContext.extras`` directly, which
is the same path the adapter uses. That keeps the suite offline and fast.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

# A small, permissively licensed bi-encoder that runs on CPU. Chosen for cost,
# not for quality: this is the dense CHANNEL, and the claim under test is that a
# second channel disagrees with BM25, not that this particular encoder is good.
DEFAULT_DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Resolved and pinned on 2026-09-19. ``main`` moves; a run that recorded only the
# repository id cannot be rerun, so the commit sha is the default and not a hint.
DEFAULT_DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class DenseScorer(Protocol):
    """Anything that can score a question against a pool of texts."""

    @property
    def identity(self) -> dict[str, str]:
        """Model id, revision and pooling, for the run manifest."""
        ...

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """Raw similarities, one per text, in pool order. NOT scaled."""
        ...


class TransformerDenseScorer:
    """Mean-pooled bi-encoder cosine similarity, on CPU.

    ``revision`` is not optional decoration. ``main`` moves; a run that recorded
    only the repository id cannot be rerun. Resolve it once and record it.

    The weights load LAZILY, on the first call, and stay loaded: constructing the
    scorer must be free so a caller can build one, write the manifest and only
    then decide to run.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_DENSE_MODEL,
        *,
        revision: str = DEFAULT_DENSE_REVISION,
        max_length: int = 256,
    ) -> None:
        if max_length < 8:
            raise ValueError("max_length must be at least 8 tokens")
        self.model_id = model_id
        self.revision = revision
        self.max_length = max_length
        self._tokenizer = None
        self._model = None

    @property
    def identity(self) -> dict[str, str]:
        return {
            "dense_model_id": self.model_id,
            "dense_model_revision": self.revision,
            "dense_pooling": "mean",
            "dense_similarity": "cosine",
            "dense_max_length": str(self.max_length),
        }

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, revision=self.revision
        )
        model = AutoModel.from_pretrained(self.model_id, revision=self.revision)
        model.eval()
        self._model = model

    def _embed(self, texts: Sequence[str]):
        import torch

        self._ensure_loaded()
        batch = self._tokenizer(  # type: ignore[misc]
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = self._model(**batch).last_hidden_state  # type: ignore[misc]
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """Cosine of the question against each candidate, in pool order."""
        if not texts:
            return []
        embeddings = self._embed([question, *texts])
        query, pool = embeddings[0], embeddings[1:]
        return [float(value) for value in (pool @ query)]
