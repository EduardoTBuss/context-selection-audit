"""HotpotQA cache input, always validated against the frozen question split."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from fuzzy_context.data.hotpotqa import DATASET_ID, build_record
from fuzzy_context.data.tokenization import llm_token_counter
from fuzzy_context.evaluation.splits import SplitManifest

from .identity import ModelSnapshot
from .planning import EvalConfig

DATASET_REPOSITORY = "hotpotqa/hotpot_qa"
DATASET_CONFIGURATION = "distractor"
DATASET_SOURCE_SPLIT = "validation"


def select_frozen_rows(rows: Iterable[dict], manifest: SplitManifest, *, split: str,
                       limit: int | None) -> list[dict]:
    """Validate ALL supplied IDs, even outside the requested prefix/split."""
    if manifest.dataset_id != DATASET_ID:
        raise ValueError("the HotpotQA loader requires a HotpotQA split manifest")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive")
    manifest.question_ids(split)  # validate split without assigning anything
    selected, seen = [], set()
    for row in rows:
        question_id = f"{DATASET_ID}:{row['id']}"
        assigned = manifest.split_of(question_id)
        if question_id in seen:
            raise ValueError(f"duplicate dataset question: {question_id}")
        seen.add(question_id)
        if assigned == split and (limit is None or len(selected) < limit):
            selected.append(row)
    if not selected:
        raise ValueError("no questions in the requested frozen split")
    return selected


def load_cached_records(manifest: SplitManifest, snapshot: ModelSnapshot,
                        config: EvalConfig, limit: int | None):
    # Force, rather than setdefault: an inherited OFFLINE=0 must not enable I/O.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from datasets import load_dataset
    from transformers import AutoTokenizer

    rows = load_dataset(DATASET_REPOSITORY, DATASET_CONFIGURATION,
                        split=DATASET_SOURCE_SPLIT, revision=manifest.dataset_revision)
    # datasets may choose the LATEST cache when offline, even with revision=.
    # Refuse that fallback unless the cache actually belongs to the frozen SHA.
    cache_files = [Path(entry["filename"]) for entry in rows.cache_files]
    if not cache_files or any(manifest.dataset_revision not in p.parts for p in cache_files):
        raise ValueError("offline dataset cache does not confirm the frozen revision")
    selected = select_frozen_rows(rows, manifest, split=config.split, limit=limit)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot.repository, revision=snapshot.revision, local_files_only=True,
    )
    count_tokens = llm_token_counter(tokenizer)
    records = [build_record(row, split=config.split, count_tokens=count_tokens,
                            budget_tokens=max(config.budgets)) for row in selected]
    return records, {
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_configuration": DATASET_CONFIGURATION,
        "dataset_source_split": DATASET_SOURCE_SPLIT,
        "dataset_revision": manifest.dataset_revision,
        "dataset_fingerprint": getattr(rows, "_fingerprint", None),
        "tokenizer_repository": snapshot.repository, "tokenizer_revision": snapshot.revision,
        "token_count_convention": "data.tokenization.llm_token_counter",
        "limit": limit, "n_discarded": 0, "offline": True,
    }
