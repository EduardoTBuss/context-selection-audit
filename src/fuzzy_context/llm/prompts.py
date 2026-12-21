"""Prompt templates, versioned because the prompt IS part of the measurement.

A template lives here as a module constant with a name and a version in the
name. It is never built by string concatenation at a call site: the identity of
a run hashes the template, and a template assembled on the fly has no stable
hash and therefore no identity.

Changing a template is changing the experiment. Add a new constant; do not edit
an existing one, or artefacts already on disk will claim a hash they no longer
match.
"""

from __future__ import annotations

# v1: closed instruction, evidence first, explicit refusal option. The refusal
# option matters for this project specifically: a selector under a tight budget
# WILL sometimes hand over a context with no answer in it, and a model that is
# forced to guess turns a selection failure into a hallucination, which then
# scores as a wrong answer for the wrong reason.
ANSWER_WITH_CONTEXT_V1 = (
    "Answer the question using only the context below.\n"
    "If the context does not contain the answer, reply exactly: UNKNOWN.\n"
    "Reply with the answer only, no explanation.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

# B-null (section 36): the same instruction with no context at all, to measure
# what the model already knows. The template still declares {context} so it goes
# through the same identity machinery; the caller passes an empty string and the
# ClosedBookRecord guardrail enforces zero context tokens.
CLOSED_BOOK_V1 = (
    "Answer the question from memory.\n"
    "If you do not know, reply exactly: UNKNOWN.\n"
    "Reply with the answer only, no explanation.\n"
    "{context}"
    "Question: {question}\n"
    "Answer:"
)

TEMPLATES = {
    "answer_with_context_v1": ANSWER_WITH_CONTEXT_V1,
    "closed_book_v1": CLOSED_BOOK_V1,
}
