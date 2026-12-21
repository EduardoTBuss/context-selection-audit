"""Numeric primitives behind the registered features.

These live in the ``features`` package, below the registry, so that nothing in
``fuzzy_context.features`` has to import ``fuzzy_context.data`` - the dependency
runs one way only.

Only inference-time signals. Nothing here may read ``gold_chunk_ids``; the
adapter builds features before it attaches the gold set, and the test suite
pins that ordering.

Section 38.2 of the design note: on HotpotQA and MuSiQue two of the five
signals have no source in the data. They are set to a DECLARED CONSTANT here
rather than fabricated, and ``DEGENERATE_SIGNALS`` records which ones, so the
paper can state it instead of the reader discovering it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

DEGENERATE_SIGNALS: dict[str, dict[str, str]] = {
    "hotpotqa": {
        "reliability": "constant 0.5 - no provenance annotation in the source",
        "recency": "constant 0.5 - the corpus has no temporal axis",
    },
    "musique": {
        "reliability": "constant 0.5 - no provenance annotation in the source",
        "recency": "constant 0.5 - the corpus has no temporal axis",
    },
}

_CONSTANT_SIGNAL = 0.5
# Unicode-aware on purpose: the ASCII-only [a-z0-9]+ silently destroyed accented
# text ("Acao" -> [a, o]) while the selector kept it, so the exported redundancy
# and the redundancy that actually drives admission disagreed on the tokens
# themselves, on top of the declared static/dynamic difference.
_WORD = re.compile(r"\w+", flags=re.UNICODE)
_BM25_K1 = 1.5
_BM25_B = 0.75


def tokenize_lexical(text: str) -> list[str]:
    """Case-folded word tokens. This is the IR tokenizer, not the LLM tokenizer.

    Single source of truth: BM25, the static redundancy of the exported table and
    the selector's dynamic redundancy all tokenize through here.
    """
    return _WORD.findall(text.casefold())


def minmax_unit(scores: Sequence[float]) -> list[float]:
    """Min-max scale raw scores into [0, 1], the SINGLE scaler of this project.

    A pool where every candidate scores the same maps to 0.5 for all of them
    rather than to an arbitrary winner: an unmeasurable ordering must not be
    reported as a decided one.

    BM25 (feature 1) and the dense channel (feature 7) both scale through here.
    A duplicated "cosmetic" helper already moved a published number once in this
    project (the tokenizer divergence of 2026-09-19), so pool scaling gets one
    implementation and only one.
    """
    values = list(scores)
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [_CONSTANT_SIGNAL] * len(values)
    return [(value - lo) / (hi - lo) for value in values]


def bm25_relevance(question: str, texts: Sequence[str]) -> list[float]:
    """Okapi BM25 of each text against the question, min-max scaled to [0, 1].

    Scaling is per pool because the fuzzy rules read ``relevance`` as a degree,
    not as a raw retrieval score. A pool where every candidate scores the same
    maps to 0.5 for all of them rather than to an arbitrary winner.
    """
    query = tokenize_lexical(question)
    docs = [tokenize_lexical(text) for text in texts]
    if not docs:
        return []
    n_docs = len(docs)
    avgdl = sum(len(doc) for doc in docs) / n_docs or 1.0
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(doc))

    scores: list[float] = []
    for doc in docs:
        freqs = Counter(doc)
        length = len(doc) or 1
        total = 0.0
        for term in query:
            if term not in freqs:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            tf = freqs[term]
            total += idf * (tf * (_BM25_K1 + 1.0)) / (
                tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * length / avgdl)
            )
        scores.append(total)

    return minmax_unit(scores)


def jaccard(a: str, b: str) -> float:
    """Lexical overlap. A proxy for semantic redundancy, not an equivalent.

    A text with no lexical tokens (punctuation only) yields 0.0, the conservative
    choice: an unmeasurable overlap must not be reported as maximum redundancy,
    which would suppress the chunk.
    """
    return jaccard_terms(set(tokenize_lexical(a)), set(tokenize_lexical(b)))


def jaccard_terms(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard over pre-tokenized term sets, so callers can cache tokenization."""
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def static_redundancy(texts: Sequence[str]) -> list[float]:
    """Max pairwise Jaccard against the rest of the pool.

    This is the UPSTREAM estimate stored on the chunk. The adaptive selector
    overrides it with redundancy against what it has already admitted
    (section 43), which is the value that actually drives admission.
    """
    return [
        max((jaccard(text, other) for j, other in enumerate(texts) if j != i), default=0.0)
        for i, text in enumerate(texts)
    ]


def token_cost(token_counts: Sequence[int], budget_tokens: int) -> list[float]:
    """Each candidate's share of the budget, clipped to [0, 1]."""
    if budget_tokens <= 0:
        raise ValueError("budget_tokens must be positive")
    return [min(1.0, count / budget_tokens) for count in token_counts]


def constant_signal() -> float:
    """The declared filler for a signal the dataset does not carry."""
    return _CONSTANT_SIGNAL
