"""The LLM side: identity, a hermetic executor and a versioned scorer.

Nothing here is a result. This package exists so that when a result is finally
produced, the model, the prompt, the decoding and the scorer that produced it
are on disk next to it.
"""

from .executor import (
    CallBudget,
    CallBudgetExceeded,
    Generation,
    LlmExecutor,
    LocalCausalExecutor,
    RecordingExecutor,
    default_decoding,
    default_snapshot,
)
from .identity import DecodingConfig, ModelSnapshot, RunIdentity, sha256_mapping, sha256_text
from .prompts import ANSWER_WITH_CONTEXT_V1, CLOSED_BOOK_V1, TEMPLATES
from .scorer import (
    SCORER_VERSION,
    SCORER_VERSIONS,
    containment,
    exact_match,
    is_refusal,
    normalize_answer,
    score_all,
    token_f1,
)

__all__ = [
    "ANSWER_WITH_CONTEXT_V1",
    "CLOSED_BOOK_V1",
    "SCORER_VERSION",
    "SCORER_VERSIONS",
    "TEMPLATES",
    "CallBudget",
    "CallBudgetExceeded",
    "DecodingConfig",
    "Generation",
    "LlmExecutor",
    "LocalCausalExecutor",
    "ModelSnapshot",
    "RecordingExecutor",
    "RunIdentity",
    "default_decoding",
    "default_snapshot",
    "containment",
    "exact_match",
    "is_refusal",
    "normalize_answer",
    "score_all",
    "token_f1",
    "sha256_mapping",
    "sha256_text",
]
