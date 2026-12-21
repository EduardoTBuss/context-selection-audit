"""Feature 7 - the dense retrieval channel, kept separate from BM25.

Inventory entry 7 of section 6.2. BM25 and a bi-encoder disagree exactly where
the interesting cases are: BM25 misses a paragraph that paraphrases the question
without repeating its words, and the dense model rewards topical similarity that
shares no rare term. Collapsing them into one "relevance" input would hide that
disagreement inside a single number, and the disagreement is the information.

This module is PURE. It never loads a model. The embedding pass lives in
``fuzzy_context.data.dense_provider`` because the ``features`` package must not
import the data layer, and because a feature that silently downloads weights when
imported is a feature nobody can test offline.

No fallback, on purpose
-----------------------
When a pool carries no dense scores, this raises. It does NOT fall back to BM25
and it does NOT substitute a constant. A silent fallback would make a 7-feature
run secretly a 6-feature run, and the whole dimensionality axis of section 6
depends on a run having the features it says it has. Compare feature 4
(``reliability``), which IS allowed a constant - but only where the constant is
DECLARED per dataset in ``constant_on`` and therefore reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

from .primitives import minmax_unit

# The key a ``PoolContext`` must carry in ``extras`` for this feature to run.
DENSE_SCORE_EXTRA = "dense_score"


def scale_dense_scores(raw_scores: Sequence[float], size: int) -> list[float]:
    """Min-max the raw question-candidate similarities into [0, 1].

    Scaled with the SAME helper BM25 uses, so "0.8 of relevance" and "0.8 of
    dense score" mean the same thing to a rule: both are pool-relative degrees.
    Raw cosines would not be - they sit in a narrow, model-specific band and the
    three linguistic terms would never leave ``medium``.
    """
    values = [float(score) for score in raw_scores]
    if len(values) != size:
        raise ValueError(
            f"extras[{DENSE_SCORE_EXTRA!r}] has {len(values)} scores for a pool of {size}"
        )
    for value in values:
        if not isfinite(value):
            raise ValueError(f"dense score {value} is not finite")
    return minmax_unit(values)
