"""Explore MuSiQue-Ans at paragraph granularity without any LLM calls.

This script is descriptive only. MuSiQue is the transfer dataset, so nothing in
this pass fits, calibrates, tunes or selects a project parameter from its rows.

Run:  python scripts/explore_musique.py --limit 50
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from fuzzy_context.data.tokenization import llm_token_counter
from fuzzy_context.data import describe_table, write_csv
from fuzzy_context.data.musique import DATASET_ID, build_records
from fuzzy_context.experiments.runtime import environment, sha256_file, write_json
from fuzzy_context.features import DECLARED_CONSTANT
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector

DATASET_REPOSITORY = "dgslibisey/MuSiQue"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BUDGETS = (256, 512, 1024, 2048)


def describe(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("cannot describe an empty collection")
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p25": statistics.quantiles(ordered, n=4)[0] if len(ordered) > 3 else ordered[0],
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "p75": statistics.quantiles(ordered, n=4)[2] if len(ordered) > 3 else ordered[-1],
        "max": ordered[-1],
    }


def _source_schema(rows) -> dict[str, object]:
    """Serialize the schema actually loaded, rather than copying it by memory."""
    features = rows.features
    return features.to_dict() if hasattr(features, "to_dict") else {"repr": repr(features)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--out", default="artifacts/musique")
    # Default to the project-wide HF cache. A script with its OWN cache can
    # silently read a DIFFERENT snapshot revision than every other script, which
    # is the single-source rule broken one layer above the code.
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    rows = load_dataset(
        DATASET_REPOSITORY,
        split=args.split,
        cache_dir=str(cache_dir) if cache_dir else None,
        revision=args.revision,
    )
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, cache_dir=cache_dir)
    count_tokens = llm_token_counter(tokenizer)
    records = list(
        build_records(
            rows,
            split=args.split,
            count_tokens=count_tokens,
            budget_tokens=max(BUDGETS),
            limit=args.limit,
        )
    )
    if not records:
        raise RuntimeError("MuSiQue produced no record with a supporting paragraph")

    pool_sizes = [len(record.pool) for record in records]
    gold_counts = [record.n_gold for record in records]
    full_tokens = [record.total_tokens for record in records]
    gold_tokens = [record.gold_tokens for record in records]
    chunk_tokens = [float(chunk.token_count) for record in records for chunk in record.pool]

    report: dict[str, object] = {
        "dataset": DATASET_ID,
        "repository": DATASET_REPOSITORY,
        "source_split": args.split,
        "record_split": records[0].split,
        "revision_requested": args.revision,
        "dataset_fingerprint": getattr(rows, "_fingerprint", "unknown"),
        "source_schema": _source_schema(rows),
        "tokenizer": TOKENIZER_ID,
        "n_questions": len(records),
        "transfer_policy": "no retuning on MuSiQue",
        "declared_constants": {
            name: reasons[DATASET_ID]
            for name, reasons in DECLARED_CONSTANT.items()
            if DATASET_ID in reasons
        },
        "pool_size": describe([float(value) for value in pool_sizes]),
        "gold_paragraphs_per_question": describe([float(value) for value in gold_counts]),
        "tokens_full_pool": describe([float(value) for value in full_tokens]),
        "tokens_oracle_only": describe([float(value) for value in gold_tokens]),
        "tokens_per_paragraph": describe(chunk_tokens),
        "budget_binds_fraction": {
            str(budget): sum(1 for total in full_tokens if total > budget) / len(records)
            for budget in BUDGETS
        },
        "selectors": {},
        "metric_warning": "gold paragraph recall is evidence recall, not task accuracy",
    }

    selectors = {
        "topk_relevance": BaselineTopKSelector(),
        "fuzzy_20rules": AdaptiveFuzzySelector(),
    }
    selector_report: dict[str, object] = {}
    for name, selector in selectors.items():
        per_budget: dict[str, object] = {}
        for budget_tokens in BUDGETS:
            budget = ContextBudget(max_tokens=budget_tokens)
            recalls: list[float] = []
            used: list[float] = []
            for record in records:
                trace = selector.select(record.pool, budget)
                chosen = set(trace.selected_chunk_ids)
                hits = len(chosen & record.gold_chunk_ids)
                recalls.append(hits / record.n_gold)
                used.append(float(trace.total_tokens))
            per_budget[str(budget_tokens)] = {
                "gold_paragraph_recall_mean": statistics.fmean(recalls),
                "tokens_used_mean": statistics.fmean(used),
            }
        selector_report[name] = per_budget
    report["selectors"] = selector_report

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_json(report, out_dir / "musique_exploration.json")
    csv_path = out_dir / "musique_features.csv"
    n_rows = write_csv(records, csv_path)

    manifest = {
        "source": {
            "repository": DATASET_REPOSITORY,
            "split": args.split,
            "revision_requested": args.revision,
            "dataset_fingerprint": getattr(rows, "_fingerprint", "unknown"),
        },
        "limit": args.limit,
        "n_records": len(records),
        "n_feature_rows": n_rows,
        "feature_table": describe_table(),
        "artifacts": {
            report_path.name: {"sha256": sha256_file(report_path)},
            csv_path.name: {"sha256": sha256_file(csv_path)},
        },
        "environment": environment(),
    }
    manifest_path = write_json(manifest, out_dir / "manifest.json")

    print(f"exploracao: {report_path}")
    print(f"tabela ANFIS: {n_rows} linhas em {csv_path}")
    print(f"manifesto: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
