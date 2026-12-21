"""Deterministic, model-free planning and evaluation for the LLM runner."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.evaluation.protocol import ClosedBookRecord, QueryKey
from fuzzy_context.evaluation.splits import SPLIT_NAMES, SplitManifest
from fuzzy_context.features import CORE5
from fuzzy_context.schemas import ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector
from fuzzy_context.selectors.aggregate_selector import AggregateSelector
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector

from .executor import Generation
from .identity import RunIdentity, sha256_mapping
from .prompts import ANSWER_WITH_CONTEXT_V1, CLOSED_BOOK_V1
from .scorer import SCORER_VERSIONS, exact_match, is_refusal, score_all


@dataclass(frozen=True)
class EvalConfig:
    selector: str = "topk"
    split: str = "dev"
    budgets: tuple[int, ...] = (1024,)
    batch_size: int = 1
    closed_book: bool = False

    def __post_init__(self) -> None:
        if self.selector not in {"topk", "fuzzy", "aggregate"}:
            raise ValueError("unknown selector")
        if self.split not in SPLIT_NAMES:
            raise ValueError(f"split must be one of {SPLIT_NAMES}")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not self.budgets or len(set(self.budgets)) != len(self.budgets):
            raise ValueError("budgets must be nonempty and unique")
        for budget in self.budgets:
            ContextBudget(budget)

    @property
    def effective_budgets(self) -> tuple[int, ...]:
        # B-null is one call per question, not one identical paid call per budget.
        return (0,) if self.closed_book else self.budgets

    def describe(self) -> dict:
        selector = make_selector(self.selector)
        detail = {"name": self.selector, "features": list(CORE5.names)}
        if isinstance(selector, AggregateSelector):
            detail.update(selector.describes)
        elif isinstance(selector, AdaptiveFuzzySelector):
            detail.update(t_norm=selector.engine.t_norm,
                          rule_ids=[r.rule_id for r in selector.engine.rules])
        else:
            detail.update(k=selector.k, ranking="relevance only")
        return {
            "selector_requested": detail,
            "selector_applied": "none" if self.closed_book else self.selector,
            "split": self.split,
            "budgets_requested": list(self.budgets),
            "budgets": list(self.effective_budgets),
            "batch_size": self.batch_size,
            "closed_book": self.closed_book,
            "context_order": "original pool order",
            "context_separator": "\n\n",
            "budget_scope": "sum of passage tokens; excludes separators/chat/question/output",
        }


def make_selector(name: str):
    if name == "topk":
        return BaselineTopKSelector()
    if name == "fuzzy":
        return AdaptiveFuzzySelector()
    if name == "aggregate":
        return AggregateSelector(CORE5.names)
    raise ValueError(f"unknown selector: {name}")


def check_closed_book(
    identity: RunIdentity, query: QueryKey, context: str, context_tokens: int,
    *, correct: bool | None = None,
) -> ClosedBookRecord:
    """Use the existing guardrail both before generation and after scoring."""
    record = ClosedBookRecord(
        query=query, identity=identity.as_evaluation_identity(),
        status="error" if correct is None else "ok", correct=correct,
        context_tokens=context_tokens,
    )
    if context != "":
        raise ValueError("closed-book requires an empty context string")
    return record


def prepare_plan(
    records: Sequence[QuestionRecord], manifest: SplitManifest,
    config: EvalConfig, identity: RunIdentity,
) -> dict:
    """Selectors receive only pools; labels are attached after each selection."""
    expected_template = CLOSED_BOOK_V1 if config.closed_book else ANSWER_WITH_CONTEXT_V1
    # The identity must name EVERY scorer that will be applied, joined in the
    # order score_all reports them. Naming only one while writing three columns
    # would let an artefact claim it was scored by a metric it was not.
    expected_scorer = "+".join(SCORER_VERSIONS)
    if identity.prompt_template != expected_template:
        raise ValueError("runner identity must use the selected v1 prompt")
    if identity.scorer_version != expected_scorer:
        raise ValueError(
            f"runner identity declares scorer {identity.scorer_version!r} but this "
            f"runner applies {expected_scorer!r}; an artefact may not claim a "
            "scoring it did not receive"
        )
    if not records:
        raise ValueError("no questions in the requested frozen split")
    seen: set[str] = set()
    for record in records:
        assigned = manifest.split_of(record.question_id)
        if record.dataset_id != manifest.dataset_id:
            raise ValueError("record dataset does not match frozen manifest")
        if assigned != config.split or record.split != assigned:
            raise ValueError(f"{record.question_id} is outside the requested frozen split")
        if record.question_id in seen:
            raise ValueError(f"duplicate question: {record.question_id}")
        seen.add(record.question_id)

    selector = make_selector(config.selector)
    tasks = []
    input_digests = []
    for record in records:
        for budget in config.effective_budgets:
            if config.closed_book:
                selected_ids, context_tokens, context = [], 0, ""
                check_closed_book(identity, QueryKey(
                    record.dataset_id, manifest.dataset_revision, record.question_id,
                ), context, context_tokens)
            else:
                trace = selector.select(record.pool, ContextBudget(budget))
                selected_ids = list(trace.selected_chunk_ids)
                chosen = set(selected_ids)
                context = "\n\n".join(c.text for c in record.pool if c.chunk_id in chosen)
                context_tokens = trace.total_tokens
            # Evaluation-only data. No selector or executor ever receives this dict.
            if not record.gold_chunk_ids:
                raise ValueError(f"{record.question_id} has no gold paragraphs; refusing silent exclusion")
            recall = len(set(selected_ids) & record.gold_chunk_ids) / len(record.gold_chunk_ids)
            tasks.append({
                "question_id": record.question_id, "dataset_id": record.dataset_id,
                "budget_tokens": budget, "question": record.question, "context": context,
                "context_tokens": context_tokens, "selected_ids": selected_ids,
                "gold_paragraph_recall": recall, "gold_answer": record.answer,
            })
        input_digests.append(sha256_mapping({
            "question_id": record.question_id, "question": record.question,
            "answer": record.answer, "gold_ids": sorted(record.gold_chunk_ids),
            "pool": [dict(chunk_id=c.chunk_id, text=c.text, token_count=c.token_count,
                          features=dict(c.features)) for c in record.pool],
        }))
    return {"tasks": tasks, "input_sha256": sha256_mapping({"records": input_digests})}


def score_generation(task: dict, generation: Generation, *, identity: RunIdentity,
                     manifest: SplitManifest, config: EvalConfig, batch_id: int) -> dict:
    prompt = identity.prompt_template.format(question=task["question"], context=task["context"])
    if generation.question_id != task["question_id"] or generation.prompt != prompt:
        raise ValueError("executor response does not match the requested question/prompt")
    if any(type(n) is not int or n < 0
           for n in (generation.prompt_tokens, generation.completion_tokens)):
        raise ValueError("executor token counts must be nonnegative integers")
    # Every scorer at once. They go on the SAME ROW, side by side: choosing a
    # metric after seeing which one favours the method is the classic way to
    # fake a result, and the only defence is publishing all of them.
    scores = score_all(generation.text, [task["gold_answer"]])
    correct = bool(scores["exact_match"])
    if config.closed_book:
        check_closed_book(identity, QueryKey(
            manifest.dataset_id, manifest.dataset_revision, task["question_id"],
        ), task["context"], task["context_tokens"], correct=correct)
    return {
        "question_id": task["question_id"], "dataset_id": task["dataset_id"],
        "split": config.split, "budget_tokens": task["budget_tokens"],
        "selector": "closed_book" if config.closed_book else config.selector,
        "prediction": generation.text, "gold_answer": task["gold_answer"],
        "exact_match": correct, "token_f1": scores["token_f1"],
        "containment": scores["containment"], "refused": scores["refused"],
        "gold_paragraph_recall": task["gold_paragraph_recall"],
        "n_selected": len(task["selected_ids"]), "context_tokens": task["context_tokens"],
        "prompt_tokens": generation.prompt_tokens,
        "completion_tokens": generation.completion_tokens, "batch_id": batch_id,
    }
