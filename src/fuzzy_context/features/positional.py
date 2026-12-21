"""Feature 6 - position in the candidate pool.

Inventory entry 6 of section 6.2, justified by "Lost in the Middle" (Liu et al.,
TACL 2024): a model's use of evidence depends on WHERE the evidence sits, not
only on whether it is present.

Design decision, written here so it is a decision and not an accident: this
feature is the RAW normalised position, not a U-shaped "positional prominence".
Encoding the U shape inside the feature would bake the Lost-in-the-Middle
FINDING into the input and leave the rule base nothing to discover. A three-term
partition over raw position (low / medium / high) can already express the U
shape - "low position good, medium position bad, high position acceptable" is
three rules - so the feature measures and the rules interpret.

Risk, declared before any measurement: pool order is a property of the SOURCE.
In HotpotQA distractor the ten paragraphs arrive in the dataset's own order, and
if that order correlates with goldness the feature becomes a construction
artefact rather than a signal. ``position_gold_correlation`` exists so item 6 can
report that correlation instead of assuming it away. Item 3 already measured a
related symptom: 36.4% of questions had an exact top score tie broken by pool
order, and that tie-break was unrelated to gold.
"""

from __future__ import annotations

from collections.abc import Sequence

# A pool of one has no relative position. It is the first candidate, so 0.0.
_SINGLETON_POSITION = 0.0


def pool_position(size: int) -> list[float]:
    """Normalised index of each candidate, ``i / (size - 1)``, in pool order.

    0.0 is the head of the pool, 1.0 the tail. No re-ranking, no assumption
    about which end is better.
    """
    if size < 1:
        raise ValueError("a pool must have at least one candidate")
    if size == 1:
        return [_SINGLETON_POSITION]
    last = size - 1
    return [index / last for index in range(size)]


def position_gold_correlation(
    positions: Sequence[float], is_gold: Sequence[bool]
) -> float:
    """Mean position of gold candidates minus mean position of the others.

    EVALUATION-ONLY. It takes the gold flags as an explicit argument because it
    is called from analysis code that already holds the ``QuestionRecord``; no
    extractor can reach it, since ``PoolContext`` carries no gold field.

    0.0 means pool order says nothing about goldness. A value far from 0.0 means
    feature 6 is partly reading how the dataset was built, and any effect
    attributed to it has to be discounted accordingly.
    """
    if len(positions) != len(is_gold):
        raise ValueError("positions and is_gold must have the same length")
    gold = [p for p, flag in zip(positions, is_gold) if flag]
    rest = [p for p, flag in zip(positions, is_gold) if not flag]
    if not gold or not rest:
        raise ValueError("need at least one gold and one non-gold candidate")
    return sum(gold) / len(gold) - sum(rest) / len(rest)
