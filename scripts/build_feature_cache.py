"""Build the feature cache the item-11 curve, the item-12 reranker and item 13 read.

Item 11, decision D7. The expensive part of this project is not the experiment,
it is the feature pass: BM25 over every pool plus a dense encoder over every
paragraph. The curve fits 77 cells x 4 budgets of tiny models on top of the same
vectors, and the reranker run of item 12 reads the same pools again. Recomputing
the features inside each of those would cost hours AND - far worse - would give
the project a second place where a feature is produced. This project has already
paid once for a helper that existed twice (the tokenizer divergence of
2026-09-19 moved the fourth decimal of a published number).

So: one pass, one artefact, every downstream run a reader.

    python scripts/build_feature_cache.py --out artifacts/cache
    python scripts/build_feature_cache.py --limit 50 --out /tmp/smoke
    python scripts/build_feature_cache.py --dataset musique --only-split dev --out /tmp/smoke

Item 13 (F4a): the loop now lives in ``fuzzy_context.experiments.cache_builder``
behind a ``DatasetSource`` protocol; this script only parses flags, constructs
the models and writes the manifest. ``--dataset hotpotqa`` (the default) writes
the same bytes as before. ``--dataset musique`` reads the pinned
``musique_ans_v1.0_dev.jsonl`` through the item-13 loader and the frozen
evaluation manifest (``artifacts/musique_eval/manifest.json``).

WHAT IS IN THE CACHE, AND WHAT IS DELIBERATELY NOT

``token_cost`` is NOT cached. It is the one feature with
``budget_dependent=True``, so the same paragraph has a different value at 256
and at 1024 tokens. It is recomputed per budget by the registry itself, which is
the single source (D7).

``is_gold`` IS in the cache, in its own column, and the loader puts it in
``QuestionRecord`` and never in ``CandidateChunk``.

Metric downstream: gold-paragraph recall. Not task accuracy. No LLM here.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Cache-only and network-free, exactly as replicate_tie.py and run_confound_grid.py.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from fuzzy_context.data.hotpotqa import DATASET_ID as HOTPOTQA_ID
from fuzzy_context.data.musique import DATASET_ID as MUSIQUE_ID
from fuzzy_context.data.musique_source import resolve_eval_file
from fuzzy_context.evaluation.splits import SPLIT_NAMES
from fuzzy_context.experiments.cache_builder import (
    BUILD_BUDGET_TOKENS,
    CACHE_COLUMNS,
    TOKENIZER_ID,
    BuildModels,
    DatasetSource,
    build,
    cache_manifest,
    manifest_filename,
)
from fuzzy_context.experiments.cache_sources import hotpotqa_source, musique_source
from fuzzy_context.experiments.runtime import (
    sha256_file,
    snapshot_environment_at_start,
    write_json,
)

DEFAULT_OUT = "artifacts/cache"
DEFAULT_SPLITS = {
    HOTPOTQA_ID: "artifacts/splits/hotpotqa_splits.json",
    MUSIQUE_ID: "artifacts/musique_eval/manifest.json",
}

__all__ = ["BUILD_BUDGET_TOKENS", "CACHE_COLUMNS", "build", "main"]


def make_source(args: argparse.Namespace) -> DatasetSource:
    """The dataset side, fully verified BEFORE any model is loaded."""
    splits_path = Path(args.splits or DEFAULT_SPLITS[args.dataset])
    if args.dataset == HOTPOTQA_ID:
        return hotpotqa_source(splits_path)
    eval_file = (
        Path(args.musique_file)
        if args.musique_file
        else resolve_eval_file(None if args.hub_cache is None else Path(args.hub_cache))
    )
    return musique_source(splits_path, eval_file)


def load_models() -> BuildModels:
    """The only place this pipeline constructs a tokenizer and a dense encoder."""
    from transformers import AutoTokenizer

    from fuzzy_context.data.dense_provider import TransformerDenseScorer
    from fuzzy_context.data.tokenization import llm_token_counter

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    return BuildModels(
        count_tokens=llm_token_counter(tokenizer),
        dense=TransformerDenseScorer(),
        tokenizer_id=TOKENIZER_ID,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DEFAULT_SPLITS), default=HOTPOTQA_ID)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--splits",
        default=None,
        help="Frozen split manifest (default per dataset: " + ", ".join(
            f"{k} -> {v}" for k, v in DEFAULT_SPLITS.items()
        ) + ").",
    )
    parser.add_argument("--only-split", choices=SPLIT_NAMES, default=None)
    parser.add_argument("--musique-file", default=None)
    parser.add_argument("--hub-cache", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=250)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # FIRST line of work: a manifest written at the end records the commit of the
    # end, and a long pass moves the commit under it (this happened on
    # 2026-09-19 and pointed a real artefact at code that did not produce it).
    environment = snapshot_environment_at_start()

    source = make_source(args)
    out_dir = Path(args.out)
    summary = build(
        source,
        out_dir=out_dir,
        models=load_models(),
        limit=args.limit,
        progress_every=args.progress_every,
        only_split=args.only_split,
    )
    write_json(
        cache_manifest(source, summary, environment=environment, sha256_of=sha256_file),
        out_dir / manifest_filename(source.dataset_id),
    )
    print(json.dumps({k: summary[k] for k in (
        "dataset_id",
        "only_split",
        "questions_cached",
        "skipped_gold_not_in_pool",
        "skipped_absent_from_split_manifest",
        "skipped_other_split",
        "manifest_questions_absent_from_source",
        "gold_chunks_census",
        "elapsed_seconds",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
