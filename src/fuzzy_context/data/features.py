"""Deprecated location. The feature primitives moved to
``fuzzy_context.features.primitives`` on 2026-09-19.

Why: ``fuzzy_context.features`` needs this maths, and ``fuzzy_context.data``
needs the registry, which made the two packages import each other in a cycle -
``import fuzzy_context.features`` failed on its own unless ``fuzzy_context.data``
happened to be imported first. The dependency now runs one way only:
``data`` depends on ``features``, never the reverse.

This module is kept so the pre-refactor scripts keep working. Import from
``fuzzy_context.features.primitives`` in new code.
"""

from __future__ import annotations

from ..features.primitives import (
    DEGENERATE_SIGNALS,
    bm25_relevance,
    constant_signal,
    jaccard,
    static_redundancy,
    token_cost,
    tokenize_lexical,
)

__all__ = [
    "DEGENERATE_SIGNALS",
    "bm25_relevance",
    "constant_signal",
    "jaccard",
    "static_redundancy",
    "token_cost",
    "tokenize_lexical",
]
