"""Preregistered replication of HotpotQA gold-paragraph recall differences.

This script compares two selectors on identical question pools and token budgets.
Gold labels are consulted only after selection, by the evaluation functions here.
Gold-paragraph recall is not task accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# The task is explicitly cache-only and network-free.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np
from datasets import load_dataset
from scipy.stats import wilcoxon
from transformers import AutoTokenizer

from fuzzy_context.data.tokenization import llm_token_counter
from fuzzy_context.data.hotpotqa import DATASET_ID, build_record
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector

DATASET_REPOSITORY = "hotpotqa/hotpot_qa"
DATASET_CONFIGURATION = "distractor"
DATASET_SPLIT = "validation"
RECORD_SPLIT = "dev"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_LIMIT = 1000
BUDGETS = (256, 512, 1024, 2048)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20_260_919
CONFIDENCE_LEVEL = 0.95
EQUIVALENCE_MARGIN = 0.02
WILCOXON_ALPHA = 0.05
DEFAULT_OUT = "artifacts/replication"
SELECTOR_NAMES = ("topk_relevance", "fuzzy_20rules")


def paired_differences(rows: Sequence[Mapping[str, object]], budget: int) -> dict[str, float]:
    """Return fuzzy-minus-top-k recall once per complete question pair."""
    by_question: dict[str, dict[str, float]] = {}
    for row in rows:
        if int(row["budget"]) != budget:
            continue
        question_id = str(row["question_id"])
        selector = str(row["selector"])
        if selector in by_question.setdefault(question_id, {}):
            raise ValueError(f"duplicate selector row for {question_id}, budget {budget}")
        by_question[question_id][selector] = float(row["gold_recall"])

    differences: dict[str, float] = {}
    expected = set(SELECTOR_NAMES)
    for question_id, pair in by_question.items():
        if set(pair) != expected:
            raise ValueError(f"incomplete selector pair for {question_id}, budget {budget}")
        differences[question_id] = pair["fuzzy_20rules"] - pair["topk_relevance"]
    if not differences:
        raise ValueError(f"no paired rows for budget {budget}")
    return differences


def grouped_question_bootstrap(
    differences: Mapping[str, float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    return_draws: bool = False,
) -> tuple[float, float] | tuple[float, float, tuple[tuple[str, ...], ...]]:
    """Percentile CI by sampling whole question IDs with replacement.

    Each question contributes its already-paired difference. No selector rows are
    sampled independently, so pairing cannot be broken by the bootstrap.
    """
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    question_ids = tuple(differences)
    if not question_ids:
        raise ValueError("differences must not be empty")
    values = np.asarray([differences[qid] for qid in question_ids], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("differences must be finite")

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=float)
    captured: list[tuple[str, ...]] = []
    chunk_size = 256
    offset = 0
    while offset < n_resamples:
        width = min(chunk_size, n_resamples - offset)
        indices = rng.integers(0, len(question_ids), size=(width, len(question_ids)))
        means[offset : offset + width] = values[indices].mean(axis=1)
        if return_draws:
            captured.extend(tuple(question_ids[i] for i in draw) for draw in indices)
        offset += width

    alpha = 1.0 - CONFIDENCE_LEVEL
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    if return_draws:
        return float(low), float(high), tuple(captured)
    return float(low), float(high)


def holm_adjust(pvalues: Mapping[int, float]) -> dict[int, float]:
    """Holm adjusted p-values for the preregistered family of budgets."""
    ordered = sorted(pvalues, key=lambda budget: (pvalues[budget], budget))
    adjusted: dict[int, float] = {}
    running = 0.0
    family_size = len(ordered)
    for rank, budget in enumerate(ordered):
        candidate = min(1.0, (family_size - rank) * pvalues[budget])
        running = max(running, candidate)
        adjusted[budget] = running
    return adjusted


def decision(ci_low: float, ci_high: float) -> str:
    """Apply the literal preregistered decision rule."""
    contains_zero = ci_low <= 0.0 <= ci_high
    inside_margin = ci_low >= -EQUIVALENCE_MARGIN and ci_high <= EQUIVALENCE_MARGIN
    if contains_zero and inside_margin:
        return "empate sobrevive"
    if not contains_zero:
        return "empate nao sobrevive"
    return "indeterminado"


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return result.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_records(limit: int | None, count_tokens) -> tuple[list, dict[str, int], int]:
    rows = load_dataset(
        DATASET_REPOSITORY,
        DATASET_CONFIGURATION,
        split=DATASET_SPLIT,
        download_mode="reuse_dataset_if_exists",
    )
    records = []
    discarded: Counter[str] = Counter()
    examined = 0
    for row in rows:
        if limit is not None and len(records) >= limit:
            break
        examined += 1
        try:
            record = build_record(
                row,
                split=RECORD_SPLIT,
                count_tokens=count_tokens,
                budget_tokens=max(BUDGETS),
            )
        except ValueError as exc:
            discarded[f"build_record ValueError: {exc}"] += 1
            continue
        if not record.gold_chunk_ids:
            discarded["no gold paragraph present in candidate pool"] += 1
            continue
        records.append(record)
    return records, dict(sorted(discarded.items())), examined


def _evaluate(records: Sequence) -> list[dict[str, object]]:
    selectors = {
        "topk_relevance": BaselineTopKSelector(),
        "fuzzy_20rules": AdaptiveFuzzySelector(),
    }
    output: list[dict[str, object]] = []
    for record in records:
        gold = set(record.gold_chunk_ids)
        for budget_tokens in BUDGETS:
            budget = ContextBudget(max_tokens=budget_tokens)
            binds = record.total_tokens > budget_tokens
            for selector_name, selector in selectors.items():
                trace = selector.select(record.pool, budget)
                chosen = set(trace.selected_chunk_ids)
                hits = len(chosen & gold)
                output.append(
                    {
                        "question_id": record.question_id,
                        "budget": budget_tokens,
                        "selector": selector_name,
                        "gold_recall": hits / record.n_gold,
                        "gold_precision": hits / len(chosen) if chosen else 0.0,
                        "tokens_used": trace.total_tokens,
                        "chunks_kept": len(chosen),
                        "budget_binds": binds,
                        "pool_tokens": record.total_tokens,
                        "pool_chunks": len(record.pool),
                        "gold_chunks": record.n_gold,
                    }
                )
    return output


def _write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    raw_by_budget: dict[int, dict[str, object]] = {}
    pvalues: dict[int, float] = {}
    for budget in BUDGETS:
        differences = paired_differences(rows, budget)
        values = list(differences.values())
        mean_difference = statistics.fmean(values)
        ci_low, ci_high = grouped_question_bootstrap(
            differences, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        zero_pairs = sum(value == 0.0 for value in values)
        sample_sd = statistics.stdev(values) if len(values) > 1 else 0.0
        cohen_dz = mean_difference / sample_sd if sample_sd > 0 else None
        if zero_pairs == len(values):
            statistic, pvalue = 0.0, 1.0
            wilcoxon_note = "all paired differences are exactly zero"
        else:
            test = wilcoxon(
                values,
                zero_method="wilcox",
                correction=False,
                alternative="two-sided",
                method="auto",
            )
            statistic, pvalue = float(test.statistic), float(test.pvalue)
            wilcoxon_note = None
        pvalues[budget] = pvalue
        selector_means = {
            selector: statistics.fmean(
                float(row["gold_recall"])
                for row in rows
                if int(row["budget"]) == budget and row["selector"] == selector
            )
            for selector in SELECTOR_NAMES
        }
        raw_by_budget[budget] = {
            "n_questions": len(values),
            "mean_gold_recall": selector_means,
            "paired_mean_difference_fuzzy_minus_topk": mean_difference,
            "bootstrap_95_percent_ci": {"low": ci_low, "high": ci_high},
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "cohen_dz": cohen_dz,
            "cohen_dz_note": "undefined because paired-difference SD is zero"
            if cohen_dz is None
            else None,
            "wilcoxon": {
                "statistic": statistic,
                "pvalue_raw": pvalue,
                "zero_method": "wilcox",
                "pairs_exactly_zero": zero_pairs,
                "note": wilcoxon_note,
            },
            "equivalence_margin_recall_points": EQUIVALENCE_MARGIN,
            "verdict": decision(ci_low, ci_high),
        }

    adjusted = holm_adjust(pvalues)
    for budget in BUDGETS:
        raw_by_budget[budget]["wilcoxon"]["pvalue_holm"] = adjusted[budget]
        raw_by_budget[budget]["wilcoxon"]["reject_after_holm_at_0.05"] = (
            adjusted[budget] < WILCOXON_ALPHA
        )
    return {
        "experiment": "preregistered_hotpotqa_fuzzy_topk_tie_replication",
        "metric": "gold paragraph recall per question (not task accuracy)",
        "paired_difference": "fuzzy_20rules minus topk_relevance",
        "confidence_interval": "question-grouped percentile bootstrap",
        "holm_family": list(BUDGETS),
        "budgets": {str(budget): raw_by_budget[budget] for budget in BUDGETS},
    }


def _write_json(payload: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--suffix",
        default="",
        help="optional filename suffix, e.g. _full; does not alter the experiment",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative (0 means the entire split)")
    if args.suffix and not args.suffix.startswith("_"):
        parser.error("--suffix must be empty or start with an underscore")

    started = datetime.now(timezone.utc)
    monotonic_start = time.perf_counter()
    command_argv = [sys.executable, *sys.argv]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"tie_per_question{args.suffix}.csv"
    summary_path = out_dir / f"tie_summary{args.suffix}.json"
    manifest_path = out_dir / f"manifest{args.suffix}.json"

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    count_tokens = llm_token_counter(tokenizer)
    requested_limit = None if args.limit == 0 else args.limit
    records, discard_reasons, examined = _load_records(requested_limit, count_tokens)
    if not records:
        raise RuntimeError("no valid questions were loaded")
    if requested_limit is not None and len(records) != requested_limit:
        raise RuntimeError(
            f"requested {requested_limit} valid questions but loaded only {len(records)}"
        )

    raw_rows = _evaluate(records)
    expected_rows = len(records) * len(BUDGETS) * len(SELECTOR_NAMES)
    if len(raw_rows) != expected_rows:
        raise RuntimeError(f"matrix incomplete: expected {expected_rows}, got {len(raw_rows)}")
    _write_csv(raw_rows, raw_path)
    summary = _summarize(raw_rows)
    _write_json(summary, summary_path)

    ended = datetime.now(timezone.utc)
    dirty = bool(_git("status", "--porcelain"))
    manifest = {
        "project": "fuzzy-context-harness",
        "experiment": "preregistered_hotpotqa_fuzzy_topk_tie_replication",
        "preregistration": "docs/preregistro/item2_replicacao_empate.md",
        "git": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("branch", "--show-current"),
            "dirty_worktree_at_manifest_time": dirty,
        },
        "execution": {
            "command_argv": command_argv,
            "command_display": subprocess.list2cmdline(command_argv),
            "working_directory": str(Path.cwd()),
            "started_utc": started.isoformat(),
            "ended_utc": ended.isoformat(),
            "elapsed_seconds": time.perf_counter() - monotonic_start,
            "exit_status": 0,
            "timeout_policy": "no per-trial timeout; full split only if the 1000-question run is under 600 seconds",
        },
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "packages": {
                name: version(name) for name in ("datasets", "transformers", "scipy", "numpy")
            },
            "network": "disabled; HuggingFace dataset and tokenizer loaded from local cache",
            "gpu": "not used",
        },
        "dataset": {
            "id": DATASET_REPOSITORY,
            "configuration": DATASET_CONFIGURATION,
            "split": DATASET_SPLIT,
            "granularity": "paragraph",
            "ordering": "deterministic source split order",
            "preprocessing": "src/fuzzy_context/data/hotpotqa.py build_record",
            "dataset_hash": None,
            "dataset_hash_note": "not exposed by the cached datasets API used in this run",
            "questions_consumed": len(records),
            "source_rows_examined": examined,
            "rows_discarded": sum(discard_reasons.values()),
            "discard_reasons": discard_reasons,
        },
        "tokenizer": {"id": TOKENIZER_ID, "add_special_tokens": False},
        "matrix": {
            "selectors": list(SELECTOR_NAMES),
            "budgets_tokens": list(BUDGETS),
            "questions": len(records),
            "planned_rows": expected_rows,
            "completed_rows": len(raw_rows),
            "missing_combinations": 0,
            "repetitions": 1,
        },
        "statistics": {
            "unit": "question",
            "primary_effect": "mean paired gold-paragraph recall difference (fuzzy minus top-k)",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_level": CONFIDENCE_LEVEL,
            "secondary_effect": "Cohen dz on paired differences",
            "test": "paired Wilcoxon signed-rank with Holm correction over four budgets",
        },
        "outputs": {
            str(raw_path): {"sha256": _sha256(raw_path), "kind": "raw"},
            str(summary_path): {"sha256": _sha256(summary_path), "kind": "summary"},
        },
        "known_limitations": [
            "single execution is one observation, not proof of reproducibility",
            "gold-paragraph recall is not task accuracy",
            "comparison with top-k alone does not identify a specifically fuzzy effect",
            "HotpotQA has declared-constant reliability and recency signals",
        ],
        "failed_or_missing_trials": [],
    }
    _write_json(manifest, manifest_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"raw: {raw_path}")
    print(f"summary: {summary_path}")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
