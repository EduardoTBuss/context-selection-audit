"""Run the frozen Item-13 HotpotQA to MuSiQue transfer experiment."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from fuzzy_context.data.musique_source import resolve_eval_file
from fuzzy_context.experiments.transfer_runner import (
    DEFAULT_EVAL_MANIFEST, DEFAULT_HOTPOTQA_CACHE, DEFAULT_HOTPOTQA_MANIFEST,
    DEFAULT_HOTPOTQA_RERANKER_MANIFEST, DEFAULT_HOTPOTQA_SCORES,
    DEFAULT_MUSIQUE_CACHE, DEFAULT_MUSIQUE_MANIFEST, DEFAULT_OUT, run,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-golden", type=Path, required=True)
    parser.add_argument("--hotpotqa-cache", type=Path, default=Path(DEFAULT_HOTPOTQA_CACHE))
    parser.add_argument("--hotpotqa-cache-manifest", type=Path, default=Path(DEFAULT_HOTPOTQA_MANIFEST))
    parser.add_argument("--hotpotqa-reranker-scores", type=Path, default=Path(DEFAULT_HOTPOTQA_SCORES))
    parser.add_argument("--hotpotqa-reranker-manifest", type=Path, default=Path(DEFAULT_HOTPOTQA_RERANKER_MANIFEST))
    parser.add_argument("--musique-cache", type=Path, default=Path(DEFAULT_MUSIQUE_CACHE))
    parser.add_argument("--musique-cache-manifest", type=Path, default=Path(DEFAULT_MUSIQUE_MANIFEST))
    parser.add_argument("--musique-eval-manifest", type=Path, default=Path(DEFAULT_EVAL_MANIFEST))
    parser.add_argument("--musique-file", type=Path)
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--smoke-dev", action="store_true")
    args = parser.parse_args(argv)
    return run(
        repository=Path(__file__).resolve().parents[1], out=args.out,
        refit_golden=args.refit_golden, hotpotqa_cache=args.hotpotqa_cache,
        hotpotqa_cache_manifest=args.hotpotqa_cache_manifest,
        hotpotqa_reranker_scores=args.hotpotqa_reranker_scores,
        hotpotqa_reranker_manifest=args.hotpotqa_reranker_manifest,
        musique_cache=args.musique_cache, musique_cache_manifest=args.musique_cache_manifest,
        musique_eval_manifest=args.musique_eval_manifest,
        musique_file=args.musique_file or resolve_eval_file(), smoke_dev=args.smoke_dev,
    )


if __name__ == "__main__":
    raise SystemExit(main())
