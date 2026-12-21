"""CLI configuration only; selection, persistence and execution live elsewhere."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from fuzzy_context.evaluation.splits import SPLIT_NAMES, load_manifest
from fuzzy_context.experiments.runtime import sha256_file

from .executor import CallBudget, LocalCausalExecutor, default_snapshot, dual_gpu_snapshot
from . import catalog
from .identity import DTYPES, PLACEMENTS, DecodingConfig, ModelSnapshot, RunIdentity
from .inputs import load_cached_records
from .planning import EvalConfig
from .prompts import ANSWER_WITH_CONTEXT_V1, CLOSED_BOOK_V1
from .runner import run_evaluation
from .scorer import SCORER_VERSIONS


def _positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Offline checkpointed LLM evaluation. Produces data, NOT scientific results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    result.add_argument("--max-calls", type=_positive, required=True, default=argparse.SUPPRESS,
                        help="REQUIRED explicit generation cap for the entire run, including resume")
    result.add_argument("--dry-run", action="store_true",
                        help="write exact call plan, manifest and example; load no model, spend zero calls")
    result.add_argument("--limit", type=_positive, help="first N questions within the frozen split")
    result.add_argument("--selector", choices=("topk", "fuzzy", "aggregate"), default="topk")
    result.add_argument("--split", choices=SPLIT_NAMES, default="dev",
                        help="mandatory frozen assignment; never assigned at runtime")
    result.add_argument("--split-manifest", type=Path,
                        default=Path("artifacts/splits/hotpotqa_splits.json"))
    result.add_argument("--budgets", "--budget-tokens", type=int, nargs="+", default=[1024],
                        help="passage token budgets (not total prompt tokens)")
    result.add_argument("--batch-size", type=_positive, default=1)
    result.add_argument("--closed-book", action="store_true",
                        help="B-null: empty context, one call/question and budget 0, regardless of --budgets")
    result.add_argument("--out", type=Path, default=Path("artifacts/llm_eval"),
                        help="resume directory; use a separate directory for a different run")
    result.add_argument("--model", help="alias from the declared catalogue, e.g. qwen05b")
    result.add_argument("--model-id", help="cached model repository; requires --revision")
    result.add_argument("--revision", help="40-character model commit; requires --model-id")
    result.add_argument("--placement", choices=sorted(PLACEMENTS), default="cpu")
    result.add_argument("--dtype", choices=sorted(DTYPES),
                        help="default float32 on CPU, float16 on GPU")
    result.add_argument("--n-gpus", type=_positive, default=2,
                        help="device count for placement=auto via dual_gpu_snapshot")
    result.add_argument("--per-gpu-memory", default="11GiB",
                        help="per-device weight ceiling for placement=auto")
    result.add_argument("--max-new-tokens", type=_positive, default=32)
    result.add_argument("--seed", type=int, default=20260919)
    return result


def configured_snapshot(args: argparse.Namespace) -> ModelSnapshot:
    """Resolve the model from the catalogue alias, or from explicit flags.

    The alias is a SHORTCUT, never a replacement: the explicit flags still work
    and still win, so a one-off model does not need a catalogue entry. Mixing
    the two is refused rather than silently resolved, because "which revision
    did that run use" must have exactly one answer.
    """
    if (args.model_id is None) != (args.revision is None):
        raise ValueError("--model-id and --revision must be supplied together")
    if getattr(args, "model", None):
        if args.model_id is not None:
            raise ValueError(
                "--model (catalogue alias) and --model-id (explicit) both given; "
                "pick one, so the recorded revision has a single source"
            )
        return catalog.get(args.model).snapshot()
    anchor = default_snapshot()
    repository = args.model_id or anchor.repository
    revision = args.revision or anchor.revision
    if args.placement == "auto":
        snapshot = dual_gpu_snapshot(repository, revision, n_gpus=args.n_gpus,
                                     per_gpu_memory=args.per_gpu_memory)
        return replace(snapshot, dtype=args.dtype) if args.dtype else snapshot
    return ModelSnapshot(repository=repository, revision=revision, placement=args.placement,
                         dtype=args.dtype or ("float32" if args.placement == "cpu" else "float16"))


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[3]
    paths = sorted((root / "src" / "fuzzy_context").rglob("*.py"))
    paths.extend((root / "scripts" / "run_llm_eval.py", root / "pyproject.toml"))
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in paths}


def main(argv: list[str] | None = None) -> int:
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    try:
        config = EvalConfig(selector=args.selector, split=args.split,
                            budgets=tuple(args.budgets), batch_size=args.batch_size,
                            closed_book=args.closed_book)
        snapshot = configured_snapshot(args)
        split_manifest = load_manifest(args.split_manifest)
        identity = RunIdentity(
            snapshot=snapshot,
            prompt_template=CLOSED_BOOK_V1 if args.closed_book else ANSWER_WITH_CONTEXT_V1,
            decoding=DecodingConfig(max_new_tokens=args.max_new_tokens, seed=args.seed),
            scorer_version="+".join(SCORER_VERSIONS),
        )
        records, provenance = load_cached_records(split_manifest, snapshot, config, args.limit)
        provenance.update(split_manifest_sha256=sha256_file(args.split_manifest),
                          source_sha256=source_hashes())
        executor = LocalCausalExecutor(identity, budget=CallBudget(args.max_calls), offline=True)
        manifest = run_evaluation(records, split_manifest=split_manifest, config=config,
                                  executor=executor, out=args.out, dry_run=args.dry_run,
                                  provenance=provenance)
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as error:
        argument_parser.exit(1, f"[llm-eval] {type(error).__name__}: {error}\n")
    print("[llm-eval] data production only; NOT a scientific result")
    print(f"[llm-eval] {manifest['status']}: questions={manifest['n_questions']}, "
          f"planned_calls={manifest['planned_calls']}, "
          f"completed_calls={manifest['completed_calls']}, "
          f"calls_used={manifest['budget']['used']}/{manifest['budget']['limit']}")
    print(f"[llm-eval] manifest: {(args.out / 'manifest.json').resolve()}")
    print(f"[llm-eval] example: {(args.out / 'example_prompt.txt').resolve()}")
    return 0
