"""Tabular export - the handoff artifact for ANFIS training (P2).

The hand-designed rules of P1 and the ANFIS of P2 must read the SAME feature
vectors, or the two are not comparable and the data-efficiency curve of
section 38.3 measures nothing. This module is that contract.

Two things changed on 2026-09-19, and both are contract repairs:

1. **Variable columns.** The table no longer hard-codes five signals. It emits
   exactly the named subset the caller declares, so the 5-, 7-, 10- and
   15-feature runs of the dimensionality axis all export through this one path.

2. **One row per (chunk, budget).** 🔴 The previous version exported a STATIC
   ``token_cost`` normalised by the construction budget only. Measured on the
   492 rows of the earlier export: they matched budget 2048 in 492/492 cases and
   budgets 256/512/1024 in 0/492. At 256 tokens the selector sees a mean cost of
   0.5419 with 9.6% of chunks saturated at 1.0, while that table said 0.0738 and
   nothing saturated. An ANFIS trained on it would have learned from a vector the
   P1 rules never see. Budget-dependent features are now RECOMPUTED per budget
   with the same registry extractor the adapter uses.

Known, declared divergence that this module does NOT repair: ``redundancy`` here
is the static approximation (section 38.5), while the adaptive selector overrides
it with redundancy against what it has already admitted (section 43). That is a
design decision recorded in the feature's own justification, not an oversight.

Split discipline (section 38.6): rows are grouped by question. A question never
straddles splits, so a caller that filters by ``split`` cannot leak an answer.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

from ..features import CORE5, PoolContext, REGISTRY
from .records import QuestionRecord

# The P1 budget grid. 2048 is the loose-budget control: only ~10% of HotpotQA
# questions exceed it.
DEFAULT_BUDGETS: tuple[int, ...] = (256, 512, 1024, 2048)

IDENTITY_COLUMNS = ("dataset_id", "split", "question_id", "chunk_id", "budget_tokens")
TRAILING_COLUMNS = ("token_count", "is_gold")


def columns(feature_names: Sequence[str] = CORE5.names) -> tuple[str, ...]:
    """The exact header for a given feature subset."""
    return (*IDENTITY_COLUMNS, *feature_names, *TRAILING_COLUMNS)


def to_rows(
    records: Iterable[QuestionRecord],
    *,
    feature_names: Sequence[str] = CORE5.names,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
) -> Iterable[dict]:
    """One row per candidate per budget, with X = the named features, y = is_gold.

    Budget-dependent features are recomputed for each budget through the same
    registry extractor the selector's adapter uses, so a row is bit-for-bit the
    vector the selector reads at that budget.
    """
    if not feature_names:
        raise ValueError("feature_names must not be empty")
    if not budgets:
        raise ValueError("budgets must not be empty")
    unknown = [name for name in feature_names if name not in REGISTRY]
    if unknown:
        raise KeyError(f"unregistered features requested: {unknown}")

    budget_dependent = tuple(
        name for name in feature_names if REGISTRY.get(name).budget_dependent
    )

    for record in records:
        texts = tuple(chunk.text for chunk in record.pool)
        token_counts = tuple(chunk.token_count for chunk in record.pool)
        for budget_tokens in budgets:
            recomputed: dict[str, tuple[float, ...]] = {}
            if budget_dependent:
                context = PoolContext(
                    question=record.question,
                    texts=texts,
                    token_counts=token_counts,
                    budget_tokens=budget_tokens,
                    dataset_id=record.dataset_id,
                )
                for name in budget_dependent:
                    recomputed[name] = REGISTRY.get(name).extract(context)

            for index, chunk in enumerate(record.pool):
                row = {
                    "dataset_id": record.dataset_id,
                    "split": record.split,
                    "question_id": record.question_id,
                    "chunk_id": chunk.chunk_id,
                    "budget_tokens": budget_tokens,
                }
                for name in feature_names:
                    row[name] = (
                        recomputed[name][index] if name in recomputed else chunk.feature(name)
                    )
                row["token_count"] = chunk.token_count
                # The label goes in LAST and comes from the record, never from
                # the chunk: the chunk has no gold field by construction.
                row["is_gold"] = int(record.is_gold(chunk.chunk_id))
                yield row


def write_csv(
    records: Iterable[QuestionRecord],
    path: str | Path,
    *,
    feature_names: Sequence[str] = CORE5.names,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
) -> int:
    """Write the ANFIS-ready table. Returns the number of rows written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = list(columns(feature_names))
    written = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in to_rows(records, feature_names=feature_names, budgets=budgets):
            writer.writerow(row)
            written += 1
    return written


def describe_table(
    feature_names: Sequence[str] = CORE5.names,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
) -> dict:
    """Self-describing manifest for the exported table.

    The P2 side must be able to read what each column MEANS and where the signal
    came from without asking a person.
    """
    return {
        "columns": list(columns(feature_names)),
        "target": "is_gold",
        "grouping_key": "question_id",
        "budgets_tokens": list(budgets),
        "rows_per_chunk": len(budgets),
        "features": REGISTRY.describe(feature_names),
        "contract": (
            "X is the exact vector the P1 selector reads at the given budget_tokens. "
            "Budget-dependent features are recomputed per budget."
        ),
        "declared_divergences": [
            "redundancy is the static pool approximation (section 38.5); the adaptive "
            "selector overrides it with redundancy against already-admitted chunks "
            "(section 43)",
        ],
        "limits": [
            "is_gold is a paragraph-level evidence label, NOT task accuracy",
            "a question never straddles splits (section 38.6); group by question_id",
        ],
    }
