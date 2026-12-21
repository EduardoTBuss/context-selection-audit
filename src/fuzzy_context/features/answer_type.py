"""Feature 10 - does the candidate contain the KIND of thing the question asks for.

Inventory entry 10 of section 6.2: "cheap, and it is what a human uses". A reader
looking for a year skims for four digits before reading a word of prose.

🔴 THE RULE THIS FILE EXISTS UNDER. The expected answer TYPE is inferred from the
QUESTION ONLY. The gold answer string is never read, here or anywhere below. That
is structural and not a promise: ``PoolContext`` carries the question, the texts,
the token counts, the budget and the dataset id, and has no answer field and no
gold field, so this module has nothing to leak from. ``QuestionRecord.answer``
exists on the evaluation side and is not reachable from an extractor.

What it is worth, stated up front
---------------------------------
This is a surface heuristic, not named-entity recognition. It will call any
capitalised bigram a person and any four-digit number a year. It is registered
as tier ``extended``, which means it earns its place in the ablation of item 6 or
it leaves. Two failure modes are known in advance and must be reported, not
discovered by a reviewer:

1. **Unknown type.** Comparison and yes/no questions ("Are both X and Y ...")
   match no cue. Those return the declared neutral 0.5 for the whole pool, which
   is exactly the degeneracy that killed 16 of the 20 rules on HotpotQA (item 3).
   ``answer_type_census`` exists so the share of unknown questions is MEASURED
   before this feature is allowed to carry any claim.
2. **Saturation.** Long paragraphs contain more of everything. The count is
   capped at ``saturation_count`` matches so length does not silently become the
   signal.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

# Cues are tried IN ORDER: "how many" has to win before a generic "how" ever
# could, and "what year" before a generic "what".
QUESTION_CUES: tuple[tuple[str, str], ...] = (
    # COMPOUND CUES FIRST, and the order is load-bearing rather than tidy.
    # A multi-hop question routinely carries a relative clause: "What country
    # is the director who made X from?" asks for a LOCATION, but a bare `who`
    # cue placed above the compound `what country` cue types it as a person,
    # and the pool then gets scored for capitalised bigrams instead of place
    # names. Relative "who" is common in exactly the questions this project
    # targets, so specific-before-generic is enforced here and pinned by a test.
    (r"\bhow\s+(?:many|much|long|old|far|tall)\b", "number"),
    (r"\b(?:what|which)\s+year\b", "date"),
    (r"\bwhat\s+(?:date|decade|century)\b", "date"),
    (r"\b(?:what|which)\s+(?:city|country|state|town|province|region)\b", "location"),
    (r"\b(?:what|which)\s+(?:person|actor|author|singer|director|player)\b", "person"),
    # --- generic cues below, reached only when no compound cue matched ------
    (r"\bwhen\b", "date"),
    (r"\bwhere\b", "location"),
    (r"\b(?:who|whom|whose)\b", "person"),
)

_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|"
    "november|december"
)

# Surface evidence for each type. Deliberately coarse and deliberately visible:
# a reviewer who disagrees edits this table, it is not buried in a function.
EVIDENCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "date": re.compile(rf"\b(?:1[0-9]{{3}}|20[0-9]{{2}}|{_MONTHS})\b", re.IGNORECASE),
    "number": re.compile(r"\b\d+(?:[.,]\d+)*\b"),
    "person": re.compile(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b"),
    "location": re.compile(r"\b(?:in|at|near|from)\s+[A-Z][a-z]+\b"),
}

# Matches beyond this add no information; capping keeps paragraph length from
# becoming the feature. Declared parameter.
DEFAULT_SATURATION_COUNT = 3

# Returned for every candidate when the question matches no cue: the feature has
# nothing to say, and saying nothing is 0.5 by this project's convention.
_UNKNOWN_TYPE_VALUE = 0.5


def infer_answer_type(
    question: str, cues: Sequence[tuple[str, str]] = QUESTION_CUES
) -> str | None:
    """The kind of answer the QUESTION asks for, or None when no cue matches."""
    lowered = question.casefold()
    for pattern, answer_type in cues:
        if re.search(pattern, lowered):
            return answer_type
    return None


def answer_type_match(
    question: str,
    texts: Sequence[str],
    *,
    saturation_count: int = DEFAULT_SATURATION_COUNT,
    cues: Sequence[tuple[str, str]] = QUESTION_CUES,
    patterns: dict[str, re.Pattern[str]] | None = None,
) -> list[float]:
    """Capped density of expected-type evidence in each candidate, in [0, 1]."""
    if saturation_count < 1:
        raise ValueError("saturation_count must be at least 1")
    answer_type = infer_answer_type(question, cues)
    if answer_type is None:
        return [_UNKNOWN_TYPE_VALUE] * len(texts)
    table = EVIDENCE_PATTERNS if patterns is None else patterns
    pattern = table[answer_type]
    return [
        min(1.0, len(pattern.findall(text)) / saturation_count) for text in texts
    ]


def answer_type_census(
    questions: Iterable[str], cues: Sequence[tuple[str, str]] = QUESTION_CUES
) -> dict[str, int]:
    """How often each type is inferred, with ``unknown`` counted explicitly.

    The share of ``unknown`` is the feature's own degeneracy rate on a dataset.
    Item 3 showed what happens when a declared-constant input is not reported:
    16 rules die in silence. This makes the same failure visible in advance.
    """
    counts: Counter[str] = Counter()
    for question in questions:
        counts[infer_answer_type(question, cues) or "unknown"] += 1
    return dict(counts)
