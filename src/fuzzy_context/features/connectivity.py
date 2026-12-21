"""Feature 9 - how connected a candidate is to the rest of the pool.

Inventory entry 9 of section 6.2. Multi-hop questions (HotpotQA, MuSiQue) are
answered by a CHAIN of paragraphs, and the bridge paragraph of a chain often has
a mediocre score against the question on its own - its value is that it links
two other candidates. A per-candidate score cannot see that; a pool-level degree
can.

Not a rename of ``redundancy``, and the difference is deliberate:

| | ``redundancy`` (feature 2) | ``connectivity`` (feature 9) |
|---|---|---|
| shape | MAX over pairs | COUNT over pairs |
| driven by | the single most similar candidate | how many candidates it touches |
| high value means | this is probably a duplicate | this is probably a hub |
| a duplicated pair | 1.0 for both | 1/(n-1) for both, i.e. near 0 |

A duplicate in an otherwise unrelated pool is the case that separates them: it
saturates redundancy and barely moves connectivity.

⚠️ They are still both lexical overlap and CAN correlate on real pools. That is
an empirical question, not something this docstring may settle: the confounding
grid of item 6 must report the correlation between the two columns, and a
feature that turns out to be a relabelled redundancy has to be dropped, not
defended.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .primitives import tokenize_lexical

# Terms above this document frequency link everything to everything ("the",
# "was", the dataset's own boilerplate) and would make every pool fully
# connected. Same cut as ``coverage``, same reason, and also a parameter.
DEFAULT_MAX_DF_RATIO = 0.9

# How many discriminative terms two candidates must share to count as linked.
# 1 is the permissive default; raising it makes the graph sparser.
DEFAULT_MIN_SHARED_TERMS = 1

# Below this pool size the document-frequency cut is not applicable: see the
# comment in _discriminative_sets. Three is the smallest pool where a term can
# be in "most but not all" documents, which is what the ratio is asking about.
_MIN_POOL_FOR_DF_CUT = 3


def _discriminative_sets(
    texts: Sequence[str], max_df_ratio: float
) -> list[frozenset[str]]:
    documents = [frozenset(tokenize_lexical(text)) for text in texts]
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(document)
    # 🔴 The document-frequency cut DOES NOT APPLY to a pool of two, and that is
    # a property of the statistic, not a threshold to tune. With n = 2 the set
    # "appears in almost every document" and the set "is what links the pair" are
    # the SAME SET, so any ratio <= 1 deletes exactly the evidence the feature
    # exists to read. Before this was fixed, connectivity was the constant 0.0 on
    # EVERY two-candidate pool whatever its content - an undeclared constant
    # input, which is the failure that killed 16 of 20 rules in item 3.
    #
    # An earlier attempt capped the cutoff at n-1 instead. That was worse: it
    # silently overrode an explicit max_df_ratio=1.0, which means "no filtering"
    # and is a deliberate escape hatch. A parameter a caller sets must not be
    # quietly ignored.
    if len(documents) < _MIN_POOL_FOR_DF_CUT:
        return documents
    cutoff = max_df_ratio * len(documents)
    keep = {term for term, count in document_frequency.items() if count <= cutoff}
    return [document & keep for document in documents]


def pool_connectivity(
    texts: Sequence[str],
    *,
    max_df_ratio: float = DEFAULT_MAX_DF_RATIO,
    min_shared_terms: int = DEFAULT_MIN_SHARED_TERMS,
) -> list[float]:
    """Normalised degree of each candidate in the pool's co-occurrence graph.

    Two candidates are linked when they share at least ``min_shared_terms``
    discriminative terms. The value is ``degree / (n - 1)``, so 0.0 means an
    isolated candidate and 1.0 means one linked to every other.
    """
    if not 0.0 < max_df_ratio <= 1.0:
        raise ValueError("max_df_ratio must be in (0, 1]")
    if min_shared_terms < 1:
        raise ValueError("min_shared_terms must be at least 1")
    size = len(texts)
    if size < 2:
        # A candidate with nobody to connect to is isolated, not neutral.
        return [0.0] * size
    reduced = _discriminative_sets(texts, max_df_ratio)
    degrees = [0] * size
    for i in range(size):
        for j in range(i + 1, size):
            if len(reduced[i] & reduced[j]) >= min_shared_terms:
                degrees[i] += 1
                degrees[j] += 1
    return [degree / (size - 1) for degree in degrees]
