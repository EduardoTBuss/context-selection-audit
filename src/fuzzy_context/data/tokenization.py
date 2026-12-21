"""The ONE way this project counts tokens.

``token_cost`` is budget-relative and the whole selection problem is a budget
constraint, so a two-token offset per chunk decides what fits and what does not.
That makes token counting a place where a duplicated helper moves results - and
this project has already been bitten once, on 2026-09-19, when a lexical
tokenizer existed in two spellings and shifted a published number in its fourth
decimal (section 45.9).

So the convention lives here, in one function, instead of being re-spelled at
every call site:

    count_tokens = llm_token_counter(tokenizer)

``add_special_tokens=False`` is the convention, and it is a real decision rather
than a default: what is being measured is the cost of the PASSAGE, not the cost
of the chat scaffolding the runtime will wrap around it. The scaffolding is
counted once per prompt, by the executor, not once per candidate.

Measured on 2026-09-19 over 1 992 real HotpotQA paragraphs with
``Qwen/Qwen2.5-0.5B-Instruct``: the two spellings give identical counts, because
that tokenizer adds no BOS or EOS on a bare ``encode``. The divergence is
therefore latent, not active - which is exactly when it is cheap to remove.
"""

from __future__ import annotations

from collections.abc import Callable


def llm_token_counter(tokenizer) -> Callable[[str], int]:
    """A ``count_tokens`` callable bound to one tokenizer, for the adapters."""
    if not hasattr(tokenizer, "encode"):
        raise TypeError("tokenizer must expose .encode(text, add_special_tokens=...)")

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count_tokens
