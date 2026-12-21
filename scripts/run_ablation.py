"""Item 3: why does the fuzzy selector tie with, and lose to, top-k on HotpotQA?

Tests the falsifiable predictions P1-P6 of docs/preregistro/item3_ablacao_features.md.
Measures three things on real pools:

  1. rule-activation census - which of the 20 rules ever fire;
  2. per-feature ablation   - pin one feature to a constant, count changed decisions;
  3. score saturation       - how much score range survives among top candidates.

Gold labels are read only by the evaluation code here, never by a selector.
Gold-paragraph recall is not task accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from datasets import load_dataset
from transformers import AutoTokenizer

from fuzzy_context.data.tokenization import llm_token_counter
from fuzzy_context.analysis import ABLATABLE_FEATURES, AblatedEngine, CountingEngine, NEUTRAL_VALUE
from fuzzy_context.data.hotpotqa import build_record
from fuzzy_context.engine.fuzzy_rules import CENTRAL_RULES, FuzzyInferenceEngine
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors._common import normalized_token_cost
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector

DATASET_REPOSITORY = "hotpotqa/hotpot_qa"
DATASET_CONFIGURATION = "distractor"
DATASET_SPLIT = "validation"
RECORD_SPLIT = "dev"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_LIMIT = 1000
BUDGETS = (256, 512, 1024, 2048)
HIGH_RELEVANCE_THRESHOLD = 0.75
TIE_TOLERANCE = 1e-9
DEFAULT_OUT = "artifacts/ablation"


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], check=True, capture_output=True, text=True, encoding="utf-8")
    return out.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(limit: int, count_tokens):
    rows = load_dataset(DATASET_REPOSITORY, DATASET_CONFIGURATION, split=DATASET_SPLIT)
    records, discarded = [], Counter()
    for row in rows:
        if len(records) >= limit:
            break
        try:
            record = build_record(
                row, split=RECORD_SPLIT, count_tokens=count_tokens, budget_tokens=max(BUDGETS)
            )
        except ValueError as exc:
            discarded[f"build_record ValueError: {exc}"] += 1
            continue
        if not record.gold_chunk_ids:
            discarded["no gold paragraph in pool"] += 1
            continue
        records.append(record)
    return records, dict(discarded)


def rule_census(records, budgets):
    """P1: how many of the 20 rules ever fire, over a known denominator."""
    census = {}
    for budget_tokens in budgets:
        engine = CountingEngine()
        selector = AdaptiveFuzzySelector(engine=engine)
        budget = ContextBudget(max_tokens=budget_tokens)
        for record in records:
            selector.select(record.pool, budget)
        census[str(budget_tokens)] = {
            "scoring_events": engine.events,
            "firings_by_rule": {
                rule.rule_id: engine.rule_firings.get(rule.rule_id, 0) for rule in CENTRAL_RULES
            },
            "rules_that_never_fired": sorted(
                rule.rule_id
                for rule in CENTRAL_RULES
                if engine.rule_firings.get(rule.rule_id, 0) == 0
            ),
        }
    return census


def ablation(records, budgets):
    """P2-P4: pin one feature to a constant and count changed decisions."""
    rows = []
    for budget_tokens in budgets:
        budget = ContextBudget(max_tokens=budget_tokens)
        intact = AdaptiveFuzzySelector(engine=AblatedEngine(None))
        baseline = {}
        for record in records:
            trace = intact.select(record.pool, budget)
            baseline[record.question_id] = frozenset(trace.selected_chunk_ids)

        for feature in (None, *ABLATABLE_FEATURES):
            selector = AdaptiveFuzzySelector(engine=AblatedEngine(feature))
            recalls, changed, jaccards = [], 0, []
            for record in records:
                trace = selector.select(record.pool, budget)
                chosen = frozenset(trace.selected_chunk_ids)
                recalls.append(len(chosen & set(record.gold_chunk_ids)) / record.n_gold)
                reference = baseline[record.question_id]
                if chosen != reference:
                    changed += 1
                union = chosen | reference
                jaccards.append(len(chosen & reference) / len(union) if union else 1.0)
            rows.append(
                {
                    "budget": budget_tokens,
                    "ablated_feature": feature or "none_intact_control",
                    "constant_used": NEUTRAL_VALUE if feature else "",
                    "n_questions": len(records),
                    "gold_recall_mean": statistics.fmean(recalls),
                    "questions_with_changed_selection": changed,
                    "fraction_changed": changed / len(records),
                    "selection_jaccard_vs_intact_mean": statistics.fmean(jaccards),
                }
            )
    return rows


def saturation(records, budgets):
    """P5: how much score range survives among high-relevance candidates."""
    engine = FuzzyInferenceEngine()
    report = {}
    for budget_tokens in budgets:
        budget = ContextBudget(max_tokens=budget_tokens)
        spans, tied_at_top, high_counts, all_spans = [], 0, [], []
        for record in records:
            # First admission step: nothing selected yet, so redundancy is 0 for
            # every candidate. This is the step that picks the single most
            # important chunk, and it is where a tie is most damaging.
            scores = []
            for chunk in record.pool:
                score = engine.score_chunk(
                    chunk, redundancy=0.0, token_cost=normalized_token_cost(chunk, budget)
                ).score
                scores.append((score, chunk.relevance))
            all_scores = [s for s, _ in scores]
            all_spans.append(max(all_scores) - min(all_scores))
            high = [s for s, rel in scores if rel >= HIGH_RELEVANCE_THRESHOLD]
            high_counts.append(len(high))
            if len(high) >= 2:
                spans.append(max(high) - min(high))
            top = max(all_scores)
            if sum(1 for s in all_scores if abs(s - top) <= TIE_TOLERANCE) >= 2:
                tied_at_top += 1
        report[str(budget_tokens)] = {
            "n_questions": len(records),
            "high_relevance_threshold": HIGH_RELEVANCE_THRESHOLD,
            "mean_high_relevance_chunks_per_pool": statistics.fmean(high_counts),
            "questions_with_2plus_high_relevance": len(spans),
            "score_span_within_high_relevance_mean": statistics.fmean(spans) if spans else None,
            "score_span_within_high_relevance_max": max(spans) if spans else None,
            "score_span_whole_pool_mean": statistics.fmean(all_spans),
            "questions_with_exact_tie_at_top": tied_at_top,
            "fraction_with_exact_tie_at_top": tied_at_top / len(records),
            "tie_tolerance": TIE_TOLERANCE,
            "note": "first admission step, redundancy=0 for every candidate by construction",
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    started = datetime.now(timezone.utc)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)


    records, discarded = load_records(args.limit, count_tokens)
    if len(records) != args.limit:
        raise RuntimeError(f"requested {args.limit} questions, loaded {len(records)}")

    census = rule_census(records, BUDGETS)
    ablation_rows = ablation(records, BUDGETS)
    saturation_report = saturation(records, BUDGETS)

    census_path = out_dir / "rule_activation_census.json"
    ablation_path = out_dir / "feature_ablation.csv"
    saturation_path = out_dir / "score_saturation.json"
    manifest_path = out_dir / "manifest.json"

    census_path.write_text(json.dumps(census, indent=2) + "\n", encoding="utf-8")
    saturation_path.write_text(json.dumps(saturation_report, indent=2) + "\n", encoding="utf-8")
    with ablation_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ablation_rows[0]))
        writer.writeheader()
        writer.writerows(ablation_rows)

    manifest = {
        "project": "fuzzy-context-harness",
        "experiment": "item3_feature_ablation_and_rule_census",
        "preregistration": "docs/preregistro/item3_ablacao_features.md",
        "metric": "gold paragraph recall per question (NOT task accuracy)",
        "git": {"commit": _git("rev-parse", "HEAD"), "branch": _git("branch", "--show-current")},
        "execution": {
            "command_display": subprocess.list2cmdline([sys.executable, *sys.argv]),
            "started_utc": started.isoformat(),
            "ended_utc": datetime.now(timezone.utc).isoformat(),
        },
        "environment": {"platform": platform.platform(), "python": platform.python_version()},
        "dataset": {
            "id": DATASET_REPOSITORY,
            "configuration": DATASET_CONFIGURATION,
            "split": DATASET_SPLIT,
            "questions_consumed": len(records),
            "ordering": "deterministic split prefix; the same prefix used by scripts/replicate_tie.py",
            "rows_discarded": sum(discarded.values()),
            "discard_reasons": discarded,
        },
        "tokenizer": {"id": TOKENIZER_ID},
        "ablation": {
            "method": "pin one feature to a constant so it cannot discriminate",
            "constant": NEUTRAL_VALUE,
            "constant_rationale": "neutral point of the partition: low(.5)=0, medium(.5)=1, high(.5)=0",
        },
        "outputs": {
            str(census_path): _sha256(census_path),
            str(ablation_path): _sha256(ablation_path),
            str(saturation_path): _sha256(saturation_path),
        },
        "limitations": [
            "gold-paragraph recall is not task accuracy",
            "single dataset; HotpotQA has declared-constant reliability and recency",
            "ablation to a constant measures decision influence in THIS dataset, not causal importance elsewhere",
            "the 20 rules are an implementation proposal, never approved by the coauthor",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({"census": census, "saturation": saturation_report}, indent=2))
    for row in ablation_rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
