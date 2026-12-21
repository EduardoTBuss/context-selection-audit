"""Evaluation-side discipline: frozen splits, guardrails and closed-book checks.

Everything here may see the gold label. Nothing here may be imported by a
selector or by a feature extractor - that direction is the contract.
"""

from .protocol import (
    ClosedBookRecord,
    EvaluationIdentity,
    QueryKey,
    QuerySplitRecord,
    closed_book_error_queries,
    validate_query_splits,
)
from .splits import (
    DEFAULT_RATIOS,
    SPLIT_NAMES,
    SplitManifest,
    assign_split,
    build_manifest,
    freeze_manifest,
    load_manifest,
    partition,
)

__all__ = [
    "DEFAULT_RATIOS",
    "SPLIT_NAMES",
    "ClosedBookRecord",
    "EvaluationIdentity",
    "QueryKey",
    "QuerySplitRecord",
    "SplitManifest",
    "assign_split",
    "build_manifest",
    "closed_book_error_queries",
    "freeze_manifest",
    "load_manifest",
    "partition",
    "validate_query_splits",
]
