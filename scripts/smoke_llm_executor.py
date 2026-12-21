"""Item 10 — prove the selected-context -> answer path runs, and nothing more.

🔴 READ THIS BEFORE QUOTING ANY NUMBER THIS SCRIPT PRINTS.

This is a SMOKE TEST. It makes at most 20 generations with a 0.5B model on a
laptop CPU. It is not a baseline, not an ablation and not a result. Section 44.3
and the metric discipline of this project both apply: gold-paragraph recall is
not task accuracy, and neither is an exact-match count over twenty questions.
The number exists to show the wiring is connected.

What it DOES establish, and what nothing else so far established:

* a context selected by the harness can be rendered into a prompt, generated
  against, and scored, without a human in the loop;
* the identity (model repository, resolved revision, prompt hash, decoding hash,
  scorer version) is recorded automatically from the objects that were actually
  used, not pasted by hand;
* the call budget refuses the twenty-first call.

    python scripts/smoke_llm_executor.py
    python scripts/smoke_llm_executor.py --n 5 --budget-tokens 512

No paid endpoint. No grid. No network: the checkpoint must already be cached at
the pinned revision, and the executor fails loudly if it is not.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from fuzzy_context.data.tokenization import llm_token_counter
from fuzzy_context.data.hotpotqa import build_record
from fuzzy_context.experiments.runtime import environment, sha256_file, write_json
from fuzzy_context.llm import (
    ANSWER_WITH_CONTEXT_V1,
    SCORER_VERSION,
    CallBudget,
    LocalCausalExecutor,
    RunIdentity,
    default_decoding,
    default_snapshot,
    exact_match,
    is_refusal,
)
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector

# Hard ceiling for this script, written in the session plan: at most 20 calls.
# The flag can lower it and cannot raise it.
MAX_CALLS = 20
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_OUT = "artifacts/llm_smoke"


def assemble_context(chunks, selected_ids) -> str:
    """Selected chunks in POOL ORDER, which is the canonical prompt order.

    Not score order. Reordering by score would silently add a second treatment -
    position in the prompt - on top of selection, and "Lost in the Middle" says
    that treatment is not neutral. Feature 6 exists to study that deliberately;
    the prompt assembler must not do it by accident.
    """
    chosen = [chunk for chunk in chunks if chunk.chunk_id in set(selected_ids)]
    return "\n\n".join(chunk.text for chunk in chosen)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=MAX_CALLS)
    parser.add_argument("--budget-tokens", type=int, default=1024)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.n > MAX_CALLS:
        parser.error(
            f"--n is capped at {MAX_CALLS} by the session plan. Raising it is a "
            "decision with a cost attached and belongs in a dated note, not a flag."
        )

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    count_tokens = llm_token_counter(tokenizer)
    rows = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    identity = RunIdentity(
        snapshot=default_snapshot(),
        prompt_template=ANSWER_WITH_CONTEXT_V1,
        decoding=default_decoding(),
        scorer_version=SCORER_VERSION,
        extra={
            "purpose": "SMOKE TEST of the end-to-end path. NOT a scientific result.",
            "selector": "adaptive_fuzzy (20 approved rules, core five features)",
            "context_budget_tokens": args.budget_tokens,
        },
    )
    budget = CallBudget(limit=args.n)
    executor = LocalCausalExecutor(identity, budget=budget)
    selector = AdaptiveFuzzySelector()

    results = []
    for index in range(args.n):
        row = rows[index]
        record = build_record(
            row,
            split="dev",
            count_tokens=count_tokens,
            budget_tokens=args.budget_tokens,
        )
        trace = selector.select(record.pool, ContextBudget(max_tokens=args.budget_tokens))
        context = assemble_context(record.pool, trace.selected_chunk_ids)
        generation = executor.generate(record.question_id, record.question, context)

        # Gold-paragraph recall and answer correctness are recorded SIDE BY SIDE
        # and never merged. They answer different questions: one is about the
        # selector, the other about the model.
        kept = sum(1 for cid in trace.selected_chunk_ids if cid in record.gold_chunk_ids)
        results.append(
            {
                "question_id": record.question_id,
                "question": record.question,
                "gold_answer": record.answer,
                "prediction": generation.text,
                "exact_match": exact_match(generation.text, [record.answer]),
                "refused": is_refusal(generation.text),
                "gold_paragraph_recall": kept / len(record.gold_chunk_ids),
                "n_selected": len(trace.selected_chunk_ids),
                "context_tokens": trace.total_tokens,
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
            }
        )
        print(f"[{index + 1}/{args.n}] {record.question_id} -> {generation.text!r}")

    out = Path(args.out)
    n_match = sum(1 for r in results if r["exact_match"])
    n_refused = sum(1 for r in results if r["refused"])
    write_json(
        {
            "WARNING": (
                "SMOKE TEST, not a result. n is at most 20, the model is 0.5B on CPU, "
                "and there is no baseline, no control and no statistic. Quoting the "
                "exact-match count below as a finding would be misreporting."
            ),
            "identity": identity.describe(),
            "budget": budget.describe(),
            "n_questions": len(results),
            "n_exact_match": n_match,
            "n_refused": n_refused,
            "mean_gold_paragraph_recall": (
                sum(r["gold_paragraph_recall"] for r in results) / len(results)
            ),
            "metric_note": (
                "gold_paragraph_recall is about the SELECTOR; exact_match is about the "
                "MODEL. They are reported separately and must never be merged."
            ),
            "results": results,
            "environment": environment(),
        },
        out / "smoke_results.json",
    )
    write_json(
        {
            "smoke_results.json": sha256_file(out / "smoke_results.json"),
        },
        out / "manifest.json",
    )
    print(f"\nexact match {n_match}/{len(results)}, refused {n_refused} "
          f"-- SMOKE ONLY, not a result")
    print(f"calls used {budget.used}/{budget.limit} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
