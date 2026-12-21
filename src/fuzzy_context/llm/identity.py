"""What has to be recorded before a single generation is allowed to happen.

Section 35.5: a run records the exact model id, the snapshot, the prompt, the
decoding and the scorer. ``evaluation/protocol.py`` already has the container -
``EvaluationIdentity``, with SHA-256 fields for prompt and decoding. What was
missing was the code that BUILDS one, so the hashes are computed from the real
objects instead of pasted by hand.

The design rule here: an identity is built FROM the artefacts, never described
alongside them. A prompt hash typed into a config file is a claim; a prompt hash
computed from the template that will actually be rendered is a fact.

Section 45.8-C also settles what counts as a model for this project: an
open-weight checkpoint with a resolvable revision. A chat subscription or an
editor runtime is NOT an endpoint - no snapshot id, no reproducibility.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from fuzzy_context.evaluation.protocol import EvaluationIdentity


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_mapping(mapping: Mapping[str, object]) -> str:
    """Canonical digest of a config: sorted keys, no whitespace.

    Two configs that mean the same thing must hash the same even if one was
    written by a different serializer, or the identity would change for reasons
    that have nothing to do with the experiment.
    """
    payload = json.dumps(dict(mapping), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_text(payload)


# Placement strategies. "auto" is what spreads a model that does not fit in one
# card across several - the case on a two-GPU box.
PLACEMENTS = frozenset({"cpu", "cuda", "auto"})

# Numeric precisions this project is willing to record.
DTYPES = frozenset({"float32", "float16", "bfloat16"})

# GPUs whose compute capability predates bfloat16 (Ampere, sm_80). Pascal cards
# such as the Titan X (sm_61) will either fall back to float32 in silence or
# crash, and a run whose manifest claims bfloat16 while the tensors are float32
# is an unreproducible run that LOOKS reproducible.
MIN_BFLOAT16_CAPABILITY = (8, 0)


@dataclass(frozen=True, slots=True)
class ModelSnapshot:
    """An open-weight checkpoint, pinned hard enough to be rerun.

    ``placement`` and ``dtype`` are REQUESTS that the executor must honour and
    then confirm. They used to be recorded and ignored, which is worse than not
    recording them: the manifest asserted a precision nobody applied. The
    executor now loads with them and writes back what actually happened
    (``resolved_placement``, ``resolved_dtype``), so the two can disagree
    visibly instead of silently.

    Scale is a parameter here, not a rewrite: the same class describes a 0.5B on
    a laptop CPU and a 13B spread over two GPUs. Only the fields change.
    """

    repository: str
    revision: str
    """A resolved commit sha. ``main`` is refused: it moves."""

    runtime: str = "transformers"
    placement: str = "cpu"
    dtype: str = "float32"
    max_memory: Mapping[str, str] | None = None
    """Per-device ceiling, e.g. ``{"0": "11GiB", "1": "11GiB"}``.

    Worth setting on a multi-GPU box: left to itself the sharding will fill the
    first card and leave no room for the KV cache, which fails at generation
    time rather than at load time - the expensive place to discover it.
    """

    def __post_init__(self) -> None:
        if not self.repository.strip():
            raise ValueError("a model snapshot needs a repository id")
        if self.placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {sorted(PLACEMENTS)}")
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
        if self.placement == "cpu" and self.dtype == "float16":
            raise ValueError(
                "float16 on CPU is a trap: most CPU kernels have no half-precision "
                "path, so it runs slower than float32 or falls back to it without "
                "saying so. Use float32 on CPU, or move the placement to a GPU."
            )
        if self.max_memory is not None and self.placement == "cpu":
            raise ValueError("max_memory only means something for GPU placement")
        revision = self.revision.strip()
        if revision in {"", "main", "master", "HEAD", "latest"}:
            raise ValueError(
                f"revision {self.revision!r} is a moving pointer, not a snapshot. "
                "Resolve it to a commit sha: a run recorded against a branch cannot "
                "be rerun, and section 37.2 refuses endpoints with no snapshot id."
            )
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"revision {revision!r} is not a 40-char lowercase sha")

    @property
    def identifier(self) -> str:
        return f"{self.repository}@{self.revision}"

    def describe(self) -> dict[str, object]:
        return {
            "repository": self.repository,
            "revision": self.revision,
            "runtime": self.runtime,
            "placement_requested": self.placement,
            "dtype_requested": self.dtype,
            "max_memory": dict(self.max_memory) if self.max_memory else None,
        }


@dataclass(frozen=True, slots=True)
class DecodingConfig:
    """How text is produced. Deterministic by default, and that is a decision.

    Greedy decoding removes sampling variance from the measurement. It is not
    "the best" decoding; it is the one whose result does not move between runs,
    which is what a harness needs before it can attribute a difference to a
    selector rather than to a random seed.
    """

    max_new_tokens: int = 32
    do_sample: bool = False
    temperature: float | None = None
    top_p: float | None = None
    seed: int = 20260919

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not self.do_sample and (self.temperature is not None or self.top_p is not None):
            raise ValueError(
                "greedy decoding with temperature or top_p set is a contradiction that "
                "silently misleads a reader; leave them None or set do_sample=True"
            )
        if self.do_sample and self.temperature is None:
            raise ValueError("sampling must state its temperature")

    def describe(self) -> dict[str, object]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }

    @property
    def digest(self) -> str:
        return sha256_mapping(self.describe())


@dataclass(frozen=True, slots=True)
class RunIdentity:
    """Model + prompt + decoding + scorer, hashed together.

    ``as_evaluation_identity`` hands it to the guardrails that already exist, so
    the LLM side and the closed-book side cannot drift apart.
    """

    snapshot: ModelSnapshot
    prompt_template: str
    decoding: DecodingConfig
    scorer_version: str
    extra: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "{context}" not in self.prompt_template or "{question}" not in self.prompt_template:
            raise ValueError(
                "the prompt template must contain {context} and {question}; a template "
                "that cannot receive the selected context is not measuring selection"
            )
        if not self.scorer_version.strip():
            raise ValueError("a scorer must be versioned, or its output is not comparable")

    @property
    def prompt_digest(self) -> str:
        return sha256_text(self.prompt_template)

    def as_evaluation_identity(self) -> EvaluationIdentity:
        return EvaluationIdentity(
            model_snapshot=self.snapshot.identifier,
            prompt_sha256=self.prompt_digest,
            decoding_sha256=self.decoding.digest,
            scorer_version=self.scorer_version,
        )

    def describe(self) -> dict[str, object]:
        return {
            "model": self.snapshot.describe(),
            "model_snapshot_id": self.snapshot.identifier,
            "prompt_template": self.prompt_template,
            "prompt_sha256": self.prompt_digest,
            "decoding": self.decoding.describe(),
            "decoding_sha256": self.decoding.digest,
            "scorer_version": self.scorer_version,
            **dict(self.extra),
        }
