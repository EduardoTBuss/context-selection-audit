"""Feature 11: the frozen cross-encoder relevance score.

The expensive pair classifier lives in :mod:`fuzzy_context.data.cross_encoder_provider`.
This module is intentionally pure: it only validates the precomputed probabilities
carried by ``PoolContext.extras`` and preserves their pool order.  In particular,
it does not rescale them within a pool; the provider's sigmoid is already the
preregistered mapping to ``[0, 1]`` and is part of the model identity.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

CROSS_ENCODER_SCORE_EXTRA = "cross_encoder_score"


def validate_cross_encoder_scores(
    raw_scores: Sequence[float], size: int
) -> list[float]:
    """Return one finite probability per candidate, without changing its value."""
    values = [float(score) for score in raw_scores]
    if len(values) != size:
        raise ValueError(
            f"extras[{CROSS_ENCODER_SCORE_EXTRA!r}] has {len(values)} scores "
            f"for a pool of {size}"
        )
    for value in values:
        if not isfinite(value):
            raise ValueError(f"cross-encoder score {value} is not finite")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"cross-encoder score {value} is outside [0, 1]")
    return values
