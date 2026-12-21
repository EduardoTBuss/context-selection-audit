"""The declared catalogue of models this project may run.

A short alias instead of a six-flag command line, and - more importantly - one
place where the exact revision of every model lives. ``ModelSnapshot`` refuses a
moving pointer (``main``, ``HEAD``, ``latest``), so an entry either carries a
resolved 40-character sha or it is explicitly PENDING and cannot be run.

That distinction is the point of this file. A catalogue that silently fell back
to ``main`` would turn "I ran llama8b" into a claim nobody can check six months
later, which is exactly what section 37.2 refuses.

Resolving a pending entry needs network, so it is done ONCE, deliberately, and
written down here:

    python -c "from huggingface_hub import HfApi; print(HfApi().model_info('<repo>').sha)"

Hardware note that shapes every large entry. The lab machine has two Titan X
cards: Pascal, sm_61, 12 GB each. Pascal predates bfloat16, so large entries
declare ``float16``; ``LocalCausalExecutor._check_hardware`` refuses bfloat16
there rather than letting it fall back to float32 while the manifest goes on
claiming bfloat16. The per-GPU ceiling is set below the physical 12 GiB because
weights that fill a card leave no room for the KV cache, and that failure
arrives at generation time.
"""

from __future__ import annotations

from dataclasses import dataclass

from .executor import dual_gpu_snapshot
from .identity import ModelSnapshot

PENDING = "PENDING"
"""Marker for an entry whose revision has not been resolved yet.

Deliberately NOT a placeholder sha and NOT ``main``: the entry must be
unrunnable until a human resolves it, instead of runnable and unreproducible.
"""


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """One runnable (or explicitly pending) model configuration."""

    alias: str
    repository: str
    revision: str
    placement: str
    dtype: str
    batch_size: int
    fits_on: str
    """Which machine this entry is sized for. Documentation for a human."""

    @property
    def resolved(self) -> bool:
        return self.revision != PENDING

    def snapshot(self) -> ModelSnapshot:
        """Build the snapshot, refusing an unresolved entry by name."""
        if not self.resolved:
            raise ValueError(
                f"model {self.alias!r} has no resolved revision yet. Resolve it with "
                f"HfApi().model_info({self.repository!r}).sha and write the sha into "
                "catalog.py. Running against a moving pointer would produce a result "
                "nobody can reproduce, which section 37.2 refuses."
            )
        if self.placement == "auto":
            return dual_gpu_snapshot(self.repository, self.revision)
        return ModelSnapshot(
            repository=self.repository,
            revision=self.revision,
            placement=self.placement,
            dtype=self.dtype,
        )

    def describe(self) -> dict[str, object]:
        return {
            "alias": self.alias,
            "repository": self.repository,
            "revision": self.revision,
            "resolved": self.resolved,
            "placement": self.placement,
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "fits_on": self.fits_on,
        }


CATALOG: dict[str, CatalogEntry] = {
    # --- resolved and runnable today, on a laptop CPU ----------------------
    "qwen05b": CatalogEntry(
        alias="qwen05b",
        repository="Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        placement="cpu",
        dtype="float32",
        batch_size=1,
        fits_on="any CPU; the development rung, not the experimental one",
    ),
    # --- pending: sized for the lab machine, revision not resolved yet -----
    # These cannot run until someone resolves the sha. That is intentional.
    "qwen7b": CatalogEntry(
        alias="qwen7b",
        repository="Qwen/Qwen2.5-7B-Instruct",
        revision=PENDING,
        placement="auto",
        dtype="float16",
        batch_size=4,
        fits_on="2x Titan X 12GB in float16 (~15GB of weights, sharded)",
    ),
    "qwen14b": CatalogEntry(
        alias="qwen14b",
        repository="Qwen/Qwen2.5-14B-Instruct",
        revision=PENDING,
        placement="auto",
        dtype="float16",
        batch_size=2,
        fits_on="2x Titan X 12GB in float16 (~28GB): TIGHT, verify before trusting",
    ),
    "qwen3b": CatalogEntry(
        alias="qwen3b",
        repository="Qwen/Qwen2.5-3B-Instruct",
        revision=PENDING,
        placement="auto",
        dtype="float16",
        batch_size=8,
        fits_on="a single Titan X 12GB in float16",
    ),
}


def get(alias: str) -> CatalogEntry:
    try:
        return CATALOG[alias]
    except KeyError:
        raise KeyError(
            f"unknown model alias {alias!r}; declared: {sorted(CATALOG)}"
        ) from None


def runnable_aliases() -> tuple[str, ...]:
    """Aliases with a resolved revision, in declaration order.

    This is what ``--all`` iterates. A pending entry is skipped loudly by the
    launcher rather than silently: "ran all models" has to mean something.
    """
    return tuple(alias for alias, entry in CATALOG.items() if entry.resolved)


def pending_aliases() -> tuple[str, ...]:
    return tuple(alias for alias, entry in CATALOG.items() if not entry.resolved)
