"""The hermetic LLM executor: an interface, a hard call budget, and a local model.

Item 10 of the session plan. What it is for: proving the path from a selected
context to a scored answer runs end to end. What it is NOT for, stated here so
nobody has to infer it: it is not a grid, it is not a baseline, and nothing it
produces is a scientific result. Twenty calls on a 0.5B model on a laptop CPU
measure plumbing, not method.

Hermetic means three things, each enforced rather than promised:

1. **A hard call budget.** ``CallBudget`` raises when exhausted. A loop that was
   meant to make 20 calls and quietly makes 20 000 is how a "free" smoke test
   becomes a bill, and on a paid endpoint it is the only failure that costs
   money. The counter is structural, not a comment saying "keep it small".
2. **Offline by construction.** The local executor sets the hub to offline
   before it imports anything, so a missing checkpoint fails loudly instead of
   being downloaded mid-run at an unpinned revision.
3. **Identity first.** ``RunIdentity`` is required by the constructor, so a run
   cannot begin before the model, prompt, decoding and scorer are pinned.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .identity import MIN_BFLOAT16_CAPABILITY, DecodingConfig, ModelSnapshot, RunIdentity


class CallBudgetExceeded(RuntimeError):
    """Raised instead of making the call that would go over budget."""


@dataclass
class CallBudget:
    """A counter that refuses, rather than a convention that hopes."""

    limit: int
    used: int = 0

    def __post_init__(self) -> None:
        if self.limit < 1:
            raise ValueError("a call budget must allow at least one call")

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def spend(self, n: int = 1) -> None:
        if self.used + n > self.limit:
            raise CallBudgetExceeded(
                f"this run is capped at {self.limit} generations and has used "
                f"{self.used}; the {n} requested would exceed it. Raising the cap is a "
                "decision with a cost attached, so it has to be made explicitly."
            )
        self.used += n

    def describe(self) -> dict[str, int]:
        return {"limit": self.limit, "used": self.used, "remaining": self.remaining}


@dataclass(frozen=True, slots=True)
class Generation:
    """One answer, with everything needed to audit it."""

    question_id: str
    prompt: str
    text: str
    prompt_tokens: int
    completion_tokens: int


class LlmExecutor(Protocol):
    """Anything that turns a selected context into an answer string."""

    @property
    def identity(self) -> RunIdentity:
        ...

    @property
    def budget(self) -> CallBudget:
        ...

    def generate(self, question_id: str, question: str, context: str) -> Generation:
        ...


class LocalCausalExecutor:
    """An open-weight causal LM on local CPU, loaded from a pinned revision.

    The model loads LAZILY: constructing an executor must be free, so a caller
    can build it, write the manifest, check the budget and only then decide to
    run anything.
    """

    def __init__(
        self,
        identity: RunIdentity,
        *,
        budget: CallBudget,
        offline: bool = True,
    ) -> None:
        self._identity = identity
        self._budget = budget
        self._offline = offline
        self._tokenizer = None
        self._model = None
        self._resolved: dict = {}

    @property
    def identity(self) -> RunIdentity:
        return self._identity

    @property
    def budget(self) -> CallBudget:
        return self._budget

    def _check_hardware(self, snapshot) -> None:
        """Refuse a placement the machine cannot honour, BEFORE loading weights.

        A wrong dtype on the wrong card does not crash loudly; it falls back and
        the manifest goes on claiming a precision that was never applied. On a
        two-Titan-X box (Pascal, sm_61) bfloat16 is exactly that trap, so it is
        checked here rather than discovered in a result nobody can reproduce.
        """
        import torch

        if snapshot.placement == "cpu":
            return
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"placement={snapshot.placement!r} was requested but no CUDA device is "
                "visible. Falling back to CPU silently would make this run look like a "
                "GPU run in the manifest; declare placement='cpu' instead."
            )
        if snapshot.dtype == "bfloat16":
            capability = min(
                torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())
            )
            if capability < MIN_BFLOAT16_CAPABILITY:
                names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                raise RuntimeError(
                    f"bfloat16 needs compute capability >= {MIN_BFLOAT16_CAPABILITY}, but the "
                    f"weakest visible device is {capability} ({names}). Pascal cards such as "
                    "the Titan X either crash or fall back to float32 without saying so. "
                    "Use dtype='float16' there."
                )

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if self._offline:
            # Set BEFORE transformers resolves anything. A checkpoint that is not
            # in the cache must fail here, not be fetched at whatever revision
            # the hub happens to serve.
            os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        snapshot = self._identity.snapshot
        self._check_hardware(snapshot)

        self._tokenizer = AutoTokenizer.from_pretrained(
            snapshot.repository, revision=snapshot.revision, padding_side="left"
        )
        if self._tokenizer.pad_token_id is None:
            # Batched generation needs a pad token; many causal LMs ship without
            # one. Reusing EOS is the standard choice and is recorded, not assumed.
            self._tokenizer.pad_token = self._tokenizer.eos_token

        kwargs: dict = {"revision": snapshot.revision, "dtype": getattr(torch, snapshot.dtype)}
        if snapshot.placement == "auto":
            # Shards across every visible GPU. This is what lets a model larger
            # than one card run at all on a multi-GPU box.
            kwargs["device_map"] = "auto"
            if snapshot.max_memory:
                kwargs["max_memory"] = {
                    (int(k) if k.isdigit() else k): v for k, v in snapshot.max_memory.items()
                }
        elif snapshot.placement == "cuda":
            kwargs["device_map"] = {"": 0}

        model = AutoModelForCausalLM.from_pretrained(snapshot.repository, **kwargs)
        model.eval()
        self._model = model

        # What ACTUALLY happened, read off the loaded tensors. The requested
        # placement and dtype are a claim until this confirms them, and the two
        # are reported side by side so a disagreement is visible.
        first = next(model.parameters())
        self._resolved = {
            "resolved_dtype": str(first.dtype).replace("torch.", ""),
            "resolved_placement": str(first.device),
            "device_map": str(getattr(model, "hf_device_map", None)),
            "n_parameters": sum(p.numel() for p in model.parameters()),
        }
        if self._resolved["resolved_dtype"] != snapshot.dtype:
            raise RuntimeError(
                f"requested dtype {snapshot.dtype} but the loaded weights are "
                f"{self._resolved['resolved_dtype']}. A manifest that claims one and "
                "runs the other is worse than one that claims nothing."
            )

    @property
    def resolved(self) -> dict:
        """Hardware facts observed at load time, for the run manifest.

        Empty until the model loads, on purpose: reporting a placement before
        anything was placed would be reporting an intention as an observation.
        """
        return dict(self._resolved)

    def render(self, question: str, context: str) -> str:
        return self._identity.prompt_template.format(context=context, question=question)

    def _generate_many(
        self, items: Sequence[tuple[str, str, str]]
    ) -> list[Generation]:
        """Generate for several (question_id, question, context) triples at once.

        Batching is what makes a GPU worth using: one prompt at a time leaves
        the card mostly idle. It changes nothing about the measurement - greedy
        decoding is per-sequence - but it does need LEFT padding, which is why
        the tokenizer is built with ``padding_side="left"``. With right padding
        the pad tokens land between the prompt and the first generated token and
        the model continues from padding instead of from the question.
        """
        import torch

        self._budget.spend(len(items))  # spend BEFORE the call, so a crash still counts
        self._ensure_loaded()
        decoding = self._identity.decoding
        tokenizer = self._tokenizer
        assert tokenizer is not None

        prompts = [self.render(question, context) for _, question, context in items]
        rendered = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]
        inputs = tokenizer(rendered, return_tensors="pt", padding=True)
        # With device_map="auto" the embedding layer may not be on device 0, so
        # the inputs follow the model instead of a hard-coded device.
        target = next(self._model.parameters()).device  # type: ignore[union-attr]
        inputs = {key: value.to(target) for key, value in inputs.items()}

        torch.manual_seed(decoding.seed)
        with torch.no_grad():
            output = self._model.generate(  # type: ignore[union-attr]
                **inputs,
                max_new_tokens=decoding.max_new_tokens,
                do_sample=decoding.do_sample,
                temperature=decoding.temperature,
                top_p=decoding.top_p,
                pad_token_id=tokenizer.pad_token_id,
            )

        width = int(inputs["input_ids"].shape[1])
        results: list[Generation] = []
        for row, (question_id, _, _) in enumerate(items):
            completion = output[row][width:]
            text = tokenizer.decode(completion, skip_special_tokens=True)
            # Real prompt length excludes the left padding, or the recorded cost
            # of a short prompt in a batch would be the cost of the longest one.
            prompt_tokens = int(inputs["attention_mask"][row].sum())
            results.append(
                Generation(
                    question_id=question_id,
                    prompt=prompts[row],
                    text=text.strip(),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=int((completion != tokenizer.pad_token_id).sum()),
                )
            )
        return results

    def generate(self, question_id: str, question: str, context: str) -> Generation:
        return self._generate_many([(question_id, question, context)])[0]

    def generate_batch(
        self, items: Sequence[tuple[str, str, str]], *, batch_size: int = 1
    ) -> list[Generation]:
        """Same contract as ``generate``, in chunks of ``batch_size``.

        ``batch_size=1`` is the default and is bit-identical to calling
        ``generate`` in a loop, so moving to a GPU is a throughput decision and
        not a change of result. Anything larger is a performance knob whose value
        belongs in the manifest, because batch composition can change padding and
        therefore, in rare kernels, the last decimal.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        out: list[Generation] = []
        for start in range(0, len(items), batch_size):
            out.extend(self._generate_many(list(items[start : start + batch_size])))
        return out


class RecordingExecutor:
    """A test double that returns canned answers and still honours the budget.

    It exists so the contract of an executor - budget enforcement, identity,
    prompt rendering - is testable offline without a checkpoint. It is NOT a
    model and may never appear in a result: its ``scorer_version`` shows up in
    the identity, so an artefact produced with it is recognisable as a fixture.
    """

    def __init__(
        self, identity: RunIdentity, *, budget: CallBudget, answers: Sequence[str]
    ) -> None:
        self._identity = identity
        self._budget = budget
        self._answers = list(answers)
        self.prompts: list[str] = []

    @property
    def identity(self) -> RunIdentity:
        return self._identity

    @property
    def budget(self) -> CallBudget:
        return self._budget

    def generate(self, question_id: str, question: str, context: str) -> Generation:
        self._budget.spend()
        prompt = self._identity.prompt_template.format(context=context, question=question)
        self.prompts.append(prompt)
        index = len(self.prompts) - 1
        text = self._answers[index % len(self._answers)] if self._answers else ""
        return Generation(
            question_id=question_id,
            prompt=prompt,
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
        )


def default_snapshot() -> ModelSnapshot:
    """The development anchor: small, on CPU, so anyone can rerun the smoke.

    Section 45.8-C picks the Qwen family as the open-weight anchor. The 0.5B on
    CPU is the DEVELOPMENT rung, not the experimental one - see
    ``dual_gpu_snapshot`` for the lab machine.
    """
    return ModelSnapshot(
        repository="Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
    )


def dual_gpu_snapshot(
    repository: str,
    revision: str,
    *,
    per_gpu_memory: str = "11GiB",
    n_gpus: int = 2,
) -> ModelSnapshot:
    """A snapshot shaped for a multi-GPU box, e.g. two 12 GB Titan X cards.

    float16, not bfloat16: Pascal (sm_61) predates bfloat16 and would fall back
    to float32 without saying so. ``_check_hardware`` refuses bfloat16 there, so
    this default and that check agree instead of contradicting each other.

    The per-GPU ceiling is below the physical 12 GiB on purpose. Filling a card
    with weights leaves no room for the KV cache, and that failure arrives at
    generation time - after the load, after the warm-up, in the middle of a run.
    """
    return ModelSnapshot(
        repository=repository,
        revision=revision,
        placement="auto",
        dtype="float16",
        max_memory={str(index): per_gpu_memory for index in range(n_gpus)},
    )


def default_decoding() -> DecodingConfig:
    return DecodingConfig(max_new_tokens=32, do_sample=False)
