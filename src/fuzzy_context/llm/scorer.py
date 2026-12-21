"""Answer scoring, versioned, with its normalisation stated in the open.

Every scorer here carries a version string that travels into the run identity.
Two artefacts scored by different versions are not comparable, and the only way
a reader can tell is if the version is recorded - so it is required, not optional.

What this measures is EXACT MATCH after normalisation. It is a coarse metric and
it is known to punish correct answers phrased differently. It is used because it
has no free parameter and no model of its own; a learned scorer would add a
second system whose errors nobody audited.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Sequence

SCORER_VERSION = "exact_match_v1"

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCTUATION = str.maketrans("", "", string.punctuation)
_WHITESPACE = re.compile(r"\s+")

# The literal the prompt tells the model to use when the context is insufficient.
REFUSAL = "unknown"


def normalize_answer(text: str) -> str:
    """Lowercase, drop articles and punctuation, collapse whitespace.

    This is the SQuAD/HotpotQA convention, kept deliberately, so the numbers are
    comparable with what those papers report rather than with a private variant.
    """
    lowered = text.casefold()
    lowered = lowered.translate(_PUNCTUATION)
    lowered = _ARTICLES.sub(" ", lowered)
    return _WHITESPACE.sub(" ", lowered).strip()


def is_refusal(prediction: str) -> bool:
    """Did the model say it could not answer?

    Counted SEPARATELY from a wrong answer. A refusal under a tight budget is a
    selection failure the selector is responsible for; a confident wrong answer
    is a hallucination. Collapsing the two hides which one the harness caused.
    """
    return normalize_answer(prediction) == REFUSAL


def exact_match(prediction: str, gold_answers: Sequence[str]) -> bool:
    """True when the normalised prediction equals any accepted gold form.

    ``gold_answers`` is a sequence because datasets carry aliases ('Jan 2, 2022'
    and '2 January 2022' are the same date in RGB). Accepting only the first
    would undercount correct answers.
    """
    if not gold_answers:
        raise ValueError("scoring needs at least one gold answer")
    normalized = normalize_answer(prediction)
    return any(normalized == normalize_answer(gold) for gold in gold_answers)


# ---------------------------------------------------------------------------
# Tolerant scorers
#
# Measured on a real 20-question smoke with Qwen2.5-0.5B: the model ignores
# "reply with the answer only" and answers in full sentences. Gold "1,400" came
# back as "1,400 people"; gold "yes" as "Yes, Local H and For Against are both
# from the United States." Exact match scored 2/20, so it was measuring
# FORMATTING, not knowledge and certainly not context selection.
#
# 🔴 The rule these exist under: every scorer is reported SIDE BY SIDE on the
# same row, never one replacing another. Picking the metric after seeing which
# one favours your method is the classic way to fake a result. Tolerance is
# declared in advance and all of it is published.
#
# Both metrics below are standard (SQuAD/HotpotQA) and have NO free parameter.
# That is deliberate: a hand-tuned similarity threshold would be a knob that can
# be turned until the numbers look good, and no reader could tell it had been.

TOKEN_F1_VERSION = "token_f1_v1"
CONTAINMENT_VERSION = "containment_v1"


def _tokens(text: str) -> list[str]:
    return normalize_answer(text).split()


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Token-level F1 against the BEST gold alias. The SQuAD companion to EM.

    Rewards a verbose answer that contains the right content without giving full
    credit for burying it in noise: precision falls as the answer gets padded.
    """
    if not gold_answers:
        raise ValueError("scoring needs at least one gold answer")
    predicted = _tokens(prediction)
    best = 0.0
    for gold in gold_answers:
        truth = _tokens(gold)
        if not predicted or not truth:
            # Both empty is a match; one empty is not. Matches the SQuAD rule.
            best = max(best, float(predicted == truth))
            continue
        common = Counter(predicted) & Counter(truth)
        overlap = sum(common.values())
        if overlap == 0:
            continue
        precision = overlap / len(predicted)
        recall = overlap / len(truth)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def containment(prediction: str, gold_answers: Sequence[str]) -> bool:
    """True when a gold alias appears as a CONTIGUOUS token run in the answer.

    Contiguous, not "shares some words". That is the whole difference between a
    tolerant metric and a generous one: "1,400 people" contains "1,400", and
    "Yes, Local H and For Against are both from the United States" contains
    "yes" - but a long wrong answer that happens to reuse a few of the gold's
    words does not contain it, and must not score.

    ⚠️ ASYMMETRIC, on purpose, and this is why ``token_f1`` is reported next to
    it rather than instead of it. Containment forgives a prediction that says
    MORE than the gold; it does not forgive one that says LESS. Predicting
    "New York City" for gold "Greenwich Village, New York City" scores 0 here
    and 0.75 on F1. The two metrics disagree exactly where the answer is
    partially right, which is the case a single metric would hide.
    """
    if not gold_answers:
        raise ValueError("scoring needs at least one gold answer")
    predicted = _tokens(prediction)
    for gold in gold_answers:
        truth = _tokens(gold)
        if not truth:
            continue
        span = len(truth)
        for start in range(len(predicted) - span + 1):
            if predicted[start : start + span] == truth:
                return True
    return False


def score_all(prediction: str, gold_answers: Sequence[str]) -> dict[str, object]:
    """Every scorer at once, so none of them can be chosen after the fact.

    ``refused`` is NOT an accuracy. It stays its own column because a refusal is
    a SELECTOR failure - the context did not carry the answer - while a confident
    wrong answer is a MODEL failure. Merging them hides which one the harness
    caused, and telling them apart is the point of this project.
    """
    return {
        "exact_match": exact_match(prediction, gold_answers),
        "token_f1": token_f1(prediction, gold_answers),
        "containment": containment(prediction, gold_answers),
        "refused": is_refusal(prediction),
    }


SCORER_VERSIONS = (SCORER_VERSION, TOKEN_F1_VERSION, CONTAINMENT_VERSION)
"""Every scorer applied, in the order ``score_all`` reports them.

This tuple is what travels into ``RunIdentity.scorer_version``. Two artefacts
scored by different versions are not comparable, and the only way a reader can
tell is if the versions are recorded.
"""
