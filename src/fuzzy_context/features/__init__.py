"""Declared features, named subsets and their entry order.

This package is the structural piece of the dimensionality axis: the feature set
becomes DATA (declared, justified, ordered on purpose) instead of being frozen
into the schema and into the rule base.
"""

from .answer_type import answer_type_census, infer_answer_type
from .connectivity import pool_connectivity
from .coverage import question_term_coverage
from .cross_encoder import CROSS_ENCODER_SCORE_EXTRA, validate_cross_encoder_scores
from .dense import DENSE_SCORE_EXTRA, scale_dense_scores
from .extractors import DECLARED_CONSTANT, REGISTRY
from .positional import pool_position, position_gold_correlation
from .registry import Extractor, FeatureRegistry, FeatureSpec, PoolContext
from .subsets import (
    CORE5,
    DIMENSION_LADDER,
    FeatureSubset,
    declared_ranking_order,
    inventory_order,
    ladder,
    randomized_orders,
)

__all__ = [
    "CORE5",
    "CROSS_ENCODER_SCORE_EXTRA",
    "DECLARED_CONSTANT",
    "DENSE_SCORE_EXTRA",
    "DIMENSION_LADDER",
    "Extractor",
    "FeatureRegistry",
    "FeatureSpec",
    "FeatureSubset",
    "PoolContext",
    "REGISTRY",
    "answer_type_census",
    "declared_ranking_order",
    "infer_answer_type",
    "inventory_order",
    "ladder",
    "pool_connectivity",
    "pool_position",
    "position_gold_correlation",
    "question_term_coverage",
    "randomized_orders",
    "scale_dense_scores",
    "validate_cross_encoder_scores",
]
