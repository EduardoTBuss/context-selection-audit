"""Exploratory pass over HotpotQA (distractor): pool shape, token budget, recall.

This measures everything that does NOT need an LLM:
  1. what the candidate pool looks like (size, gold count, token spread);
  2. what the context actually costs - full pool vs. oracle vs. a budget;
  3. how much of the evidence each selector keeps at a given budget.

Gold recall at a budget is the free proxy for downstream accuracy. It is NOT
accuracy: a selector can keep every gold paragraph and the model still answer
wrong. Nothing here may be reported as task accuracy.

Run:  python scripts/explore_hotpotqa.py --limit 300
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from fuzzy_context.data.tokenization import llm_token_counter
from fuzzy_context.data import write_csv
from fuzzy_context.features import DECLARED_CONSTANT
from fuzzy_context.data.hotpotqa import DATASET_ID, build_records
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BUDGETS = (256, 512, 1024, 2048)


def describe(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p25": statistics.quantiles(ordered, n=4)[0] if len(ordered) > 3 else ordered[0],
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "p75": statistics.quantiles(ordered, n=4)[2] if len(ordered) > 3 else ordered[-1],
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--out", default="artifacts/exploration")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    count_tokens = llm_token_counter(tokenizer)

    rows = load_dataset("hotpotqa/hotpot_qa", "distractor", split=args.split)
    records = list(
        build_records(
            rows,
            split="dev",
            count_tokens=count_tokens,
            budget_tokens=max(BUDGETS),
            limit=args.limit,
        )
    )

    pool_sizes = [len(r.pool) for r in records]
    gold_counts = [r.n_gold for r in records]
    full_tokens = [r.total_tokens for r in records]
    gold_tokens = [r.gold_tokens for r in records]
    chunk_tokens = [float(c.token_count) for r in records for c in r.pool]
    compression = [r.gold_tokens / r.total_tokens for r in records]

    report: dict = {
        "dataset": DATASET_ID,
        "split": args.split,
        "tokenizer": TOKENIZER_ID,
        "n_questions": len(records),
        "degenerate_signals": {
            name: reason[DATASET_ID]
            for name, reason in DECLARED_CONSTANT.items()
            if DATASET_ID in reason
        },
        "pool_size": describe([float(v) for v in pool_sizes]),
        "gold_paragraphs_per_question": describe([float(v) for v in gold_counts]),
        "tokens_full_pool": describe([float(v) for v in full_tokens]),
        "tokens_oracle_only": describe([float(v) for v in gold_tokens]),
        "tokens_per_paragraph": describe(chunk_tokens),
        "oracle_share_of_full_context": describe(compression),
        "selectors": {},
    }

    # Does the budget even bind? A budget above the full pool selects everything.
    report["budget_binds_fraction"] = {
        str(b): sum(1 for t in full_tokens if t > b) / len(records) for b in BUDGETS
    }

    selectors = {
        "topk_relevance": BaselineTopKSelector(),
        "fuzzy_20rules": AdaptiveFuzzySelector(),
    }
    for name, selector in selectors.items():
        per_budget = {}
        for budget_tokens in BUDGETS:
            budget = ContextBudget(max_tokens=budget_tokens)
            recalls, precisions, used, kept = [], [], [], []
            for record in records:
                trace = selector.select(record.pool, budget)
                chosen = set(trace.selected_chunk_ids)
                hits = len(chosen & set(record.gold_chunk_ids))
                recalls.append(hits / record.n_gold)
                precisions.append(hits / len(chosen) if chosen else 0.0)
                used.append(float(trace.total_tokens))
                kept.append(float(len(chosen)))
            per_budget[str(budget_tokens)] = {
                "gold_recall_mean": statistics.fmean(recalls),
                "perfect_recall_fraction": sum(1 for r in recalls if r == 1.0) / len(recalls),
                "gold_precision_mean": statistics.fmean(precisions),
                "tokens_used_mean": statistics.fmean(used),
                "chunks_kept_mean": statistics.fmean(kept),
            }
        report["selectors"][name] = per_budget

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hotpotqa_exploration.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    n_rows = write_csv(records, out_dir / "hotpotqa_features.csv")

    print(json.dumps(report, indent=2))
    print(f"\ntabela ANFIS: {n_rows} linhas em {out_dir / 'hotpotqa_features.csv'}")


if __name__ == "__main__":
    main()
