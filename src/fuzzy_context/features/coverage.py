"""Feature 8 - how much of the question a candidate covers.

Inventory entry 8 of section 6.2. The obvious objection is "this is relevance
again". It is not, and the difference is structural rather than cosmetic:

* BM25 (feature 1) is tf-idf weighted, length-normalised, and then MIN-MAX
  SCALED WITHIN THE POOL. It is a RELATIVE ordering: in a pool where every
  candidate is useless, the least useless one still scores 1.0.
* Coverage is an ABSOLUTE proportion of the question's discriminative terms.
  In that same useless pool it stays near 0.0 for everybody.

So coverage is the signal that can say "none of these answer the question",
which a pool-relative score cannot say by construction. That is also what makes
it worth having under a budget: it is the only cheap input that supports a rule
of the form "spend nothing when nothing covers the question".

Stopwords without a stopword list
---------------------------------
Unweighted coverage would be dominated by function words ("the", "of", "was").
Importing an external stopword list would add a dependency and an undeclared
lexicon. Instead the cut is made FROM THE POOL ITSELF: a question term that
appears in more than ``max_df_ratio`` of the candidates cannot discriminate
between them, so it is dropped. The threshold is a parameter, not a hidden
constant, and a reviewer can move it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from .primitives import tokenize_lexical

# A question term present in more than this fraction of the pool tells the
# selector nothing about WHICH candidate to take. Declared default, overridable.
DEFAULT_MAX_DF_RATIO = 0.9

# Returned when the question and the pool share no discriminative term at all:
# the feature cannot order these candidates, and 0.5 is this project's standing
# convention for "undecided", the same one ``bm25_relevance`` uses on a flat pool.
_UNDISCRIMINATING = 0.5


def discriminative_question_terms(
    question: str,
    texts: Sequence[str],
    *,
    max_df_ratio: float = DEFAULT_MAX_DF_RATIO,
) -> frozenset[str]:
    """Question terms that at least one, but not almost every, candidate has."""
    if not 0.0 < max_df_ratio <= 1.0:
        raise ValueError("max_df_ratio must be in (0, 1]")
    query = set(tokenize_lexical(question))
    if not query or not texts:
        return frozenset()
    document_frequency: Counter[str] = Counter()
    for text in texts:
        document_frequency.update(set(tokenize_lexical(text)))
    cutoff = max_df_ratio * len(texts)
    return frozenset(term for term in query if document_frequency[term] <= cutoff)


def question_term_coverage(
    question: str,
    texts: Sequence[str],
    *,
    max_df_ratio: float = DEFAULT_MAX_DF_RATIO,
) -> list[float]:
    """Fraction of the question's discriminative terms present in each candidate.

    Absolute, not pool-scaled: every candidate can score 0.0, and every candidate
    can score 1.0.
    """
    terms = discriminative_question_terms(question, texts, max_df_ratio=max_df_ratio)
    if not terms:
        return [_UNDISCRIMINATING] * len(texts)
    size = len(terms)
    return [len(terms & set(tokenize_lexical(text))) / size for text in texts]
