"""Run the two confound-control series of section 6.3 (item 6).

Pre-registration: ``docs/preregistro/item6_controles_confundimento.md``, dated and
committed BEFORE this script was ever run. Read it first; it says what the
predictions are and what the decision rule is, and neither may be edited after
seeing an output.

Metric: gold-paragraph recall. NOT task accuracy. No LLM call anywhere here.

The run is checkpointed: every cell appends to its CSV and updates
``progress.json``, so an interrupted grid resumes at the cell after the last one
recorded instead of starting over.

    python scripts/run_confound_grid.py --limit 1000
    python scripts/run_confound_grid.py --limit 50 --series a --n-draws 2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

# Cache-only and network-free for the dataset, exactly as replicate_tie.py.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from fuzzy_context.data.tokenization import llm_token_counter
from fuzzy_context.data.hotpotqa import DATASET_ID, build_record
from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.engine.fuzzy_rules import FuzzyInferenceEngine
from fuzzy_context.experiments import (
    CONTROL_BUDGETS,
    FAMILY_BUDGETS,
    EscalationLedger,
    series_a_cells,
    series_b_cells,
)
from fuzzy_context.experiments.runtime import (
    environment,
    sha256_file,
    snapshot_environment_at_start,
    write_json,
)
from fuzzy_context.features import REGISTRY, answer_type_census, position_gold_correlation
from fuzzy_context.features.dense import DENSE_SCORE_EXTRA
from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector
from fuzzy_context.selectors.aggregate_selector import AggregateSelector
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector

DATASET_REPOSITORY = "hotpotqa/hotpot_qa"
DATASET_CONFIGURATION = "distractor"
DATASET_SPLIT = "validation"
RECORD_SPLIT = "dev"
TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ALL_BUDGETS = (*FAMILY_BUDGETS, *CONTROL_BUDGETS)
DEFAULT_OUT = "artifacts/confound"
CORE5_NAMES = ("relevance", "reliability", "recency", "redundancy", "token_cost")
ITEM6_EXCLUDED_TIERS = frozenset({"reranker"})


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_records(
    limit: int | None, feature_names: Sequence[str], dense_scorer
) -> tuple[list[QuestionRecord], int]:
    """Build every record ONCE, carrying every feature the grid may need.

    Rebuilding per cell would recompute BM25 and the dense pass hundreds of
    times, and - worse - would give the grid a second place where a feature is
    computed. One build, then projections.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    rows = load_dataset(DATASET_REPOSITORY, DATASET_CONFIGURATION, split=DATASET_SPLIT)
    count_tokens = llm_token_counter(tokenizer)


    records: list[QuestionRecord] = []
    discarded = 0
    for row in rows:
        if limit is not None and len(records) >= limit:
            break
        extras: dict[str, object] = {}
        if dense_scorer is not None:
            titles = list(row["context"]["title"])
            sentences = [list(item) for item in row["context"]["sentences"]]
            texts = [f"{t}: {''.join(s).strip()}" for t, s in zip(titles, sentences)]
            extras[DENSE_SCORE_EXTRA] = dense_scorer.score(row["question"], texts)
        try:
            record = build_record(
                row,
                split=RECORD_SPLIT,
                count_tokens=count_tokens,
                budget_tokens=max(ALL_BUDGETS),
                feature_names=tuple(feature_names),
                extras=extras,
            )
        except ValueError:
            discarded += 1
            continue
        if not record.gold_chunk_ids:
            discarded += 1
            continue
        records.append(record)
    return records, discarded


def project_pool(
    record: QuestionRecord, feature_names: Sequence[str]
) -> tuple[CandidateChunk, ...]:
    """Rebuild the pool carrying ONLY the named features.

    Not cosmetic. The registry docstring states the guarantee that a seven-feature
    experiment cannot accidentally carry a signal from the ten-feature run; the
    guarantee has to hold at selection time too, and trimming the chunk is how it
    holds structurally rather than by the selector's good manners.
    """
    names = tuple(feature_names)
    return tuple(
        CandidateChunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            token_count=chunk.token_count,
            features={name: chunk.feature(name) for name in names},
            question_id=chunk.question_id,
            dataset_id=chunk.dataset_id,
        )
        for chunk in record.pool
    )


ProjectedPools = Mapping[str, tuple[CandidateChunk, ...]]


class ProjectionCache:
    """Projected pools per feature set, with a BOUNDED footprint.

    Pinned feature sets (CORE5, used by the reference arms and series A) are kept
    for the whole run. Every other feature set occupies a single slot: asking for
    a new one evicts the previous. Series B visits ~95 distinct subsets, and an
    unbounded cache kept all of them alive until the end of the grid (the OOM of
    2026-09-23). Rebuilding a projection is cheap and deterministic, so eviction
    can never change a number; it only changes what stays in memory.
    """

    POLICY = "pinned CORE5 + 1 current subset; previous subset evicted on key change"

    def __init__(
        self,
        records: Sequence[QuestionRecord],
        pinned: Sequence[Sequence[str]] = (CORE5_NAMES,),
        project: Callable[[QuestionRecord, Sequence[str]], tuple[CandidateChunk, ...]] = project_pool,
    ) -> None:
        self._records = records
        self._pinned_keys = frozenset(tuple(names) for names in pinned)
        self._project = project
        self._pinned: dict[tuple[str, ...], ProjectedPools] = {}
        self._current_key: tuple[str, ...] | None = None
        self._current: ProjectedPools | None = None

    def _build(self, key: tuple[str, ...]) -> ProjectedPools:
        return {r.question_id: self._project(r, key) for r in self._records}

    def get(self, names: Sequence[str]) -> ProjectedPools:
        key = tuple(names)
        if key in self._pinned_keys:
            if key not in self._pinned:
                self._pinned[key] = self._build(key)
            return self._pinned[key]
        if key != self._current_key:
            # Drop the old projection BEFORE building the new one, so the peak
            # holds one transient subset, not two.
            self._current_key, self._current = None, None
            self._current = self._build(key)
            self._current_key = key
        assert self._current is not None
        return self._current

    def cached_keys(self) -> list[tuple[str, ...]]:
        keys = list(self._pinned)
        if self._current_key is not None:
            keys.append(self._current_key)
        return keys

    def __len__(self) -> int:
        return len(self.cached_keys())


def gold_recall(record: QuestionRecord, selected_ids: Sequence[str]) -> float:
    """Fraction of gold paragraphs kept. Gold is read HERE, after selection."""
    if not record.gold_chunk_ids:
        raise ValueError(f"{record.question_id} has no gold")
    kept = sum(1 for chunk_id in selected_ids if chunk_id in record.gold_chunk_ids)
    return kept / len(record.gold_chunk_ids)


# ---------------------------------------------------------------------------
# Cell evaluation
# ---------------------------------------------------------------------------


def evaluate_cell(
    records: Sequence[QuestionRecord],
    pools: Mapping[str, tuple[CandidateChunk, ...]],
    selector_factory: Callable[[], object],
    budgets: Sequence[int],
) -> list[dict[str, object]]:
    """One row per (question, budget) for a single selector configuration."""
    selector = selector_factory()
    rows: list[dict[str, object]] = []
    for record in records:
        pool = pools[record.question_id]
        for budget_tokens in budgets:
            trace = selector.select(pool, ContextBudget(max_tokens=budget_tokens))  # type: ignore[attr-defined]
            rows.append(
                {
                    "question_id": record.question_id,
                    "budget_tokens": budget_tokens,
                    "in_family": int(budget_tokens in FAMILY_BUDGETS),
                    "gold_recall": gold_recall(record, trace.selected_chunk_ids),
                    "selected_tokens": trace.total_tokens,
                    "n_selected": len(trace.selected_chunk_ids),
                }
            )
    return rows


class CheckpointedCsv:
    """Append-only CSV plus a done-set, so an interrupted grid resumes.

    With ``expected_rows_per_cell`` the done-set is only trusted after a row
    count per cell: a process killed in the middle of ``append`` leaves the LAST
    cell torn, and that cell is cut from the file (atomic rewrite) so it is run
    again. A wrong count on any other cell is not a torn append but a corrupt or
    foreign file, and raises without touching it.
    """

    def __init__(
        self,
        path: Path,
        header: Sequence[str],
        expected_rows_per_cell: int | None = None,
    ) -> None:
        self.path = path
        self.header = list(header)
        self.done: set[str] = set()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and expected_rows_per_cell is not None:
            self.done = self._verify_and_repair(expected_rows_per_cell)
        elif path.exists():
            with path.open("r", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    self.done.add(row["cell_id"])
        else:
            with path.open("w", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=self.header).writeheader()

    def _verify_and_repair(self, expected: int) -> set[str]:
        """Count rows per cell on raw lines; cut a torn last cell; return done-set."""
        if expected <= 0:
            raise ValueError(f"expected_rows_per_cell must be positive, got {expected}")
        data = self.path.read_bytes()
        lines = data.splitlines(keepends=True)
        if not lines:
            raise ValueError(f"{self.path}: empty file, no header")
        header_line, body = lines[0], lines[1:]
        # An unterminated final line is a half-written row: it belongs to the
        # torn cell whatever its (possibly truncated) cell_id reads.
        dangling = bool(body) and not body[-1].endswith((b"\n", b"\r"))
        complete = body[:-1] if dangling else body
        cell_col = self.header.index("cell_id")

        order: list[str] = []
        counts: dict[str, int] = {}
        line_cells: list[str] = []
        for raw in complete:
            cell_id = next(csv.reader([raw.decode("utf-8")]))[cell_col]
            if cell_id not in counts:
                order.append(cell_id)
                counts[cell_id] = 0
            counts[cell_id] += 1
            line_cells.append(cell_id)

        bad = [c for c in order[:-1] if counts[c] != expected]
        if bad:
            raise ValueError(
                f"{self.path}: non-final cell(s) with row count != {expected}: "
                + ", ".join(f"{c}={counts[c]}" for c in bad[:5])
            )
        torn: str | None = None
        if order and counts[order[-1]] > expected:
            raise ValueError(
                f"{self.path}: last cell {order[-1]} has {counts[order[-1]]} rows > {expected}"
            )
        if order and counts[order[-1]] < expected:
            torn = order[-1]
        if torn is None and not dangling:
            return set(order)

        kept = [raw for raw, cell_id in zip(complete, line_cells) if cell_id != torn]
        tmp = self.path.with_name(self.path.name + ".repair.tmp")
        with tmp.open("wb") as handle:
            handle.write(header_line)
            handle.writelines(kept)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.path)
        dropped = len(complete) - len(kept) + int(dangling)
        print(
            f"[resume] {self.path.name}: torn last cell "
            f"{torn if torn is not None else '(partial line only)'} removed "
            f"({dropped} line(s) dropped, {len(kept)} kept); it will be rerun"
        )
        return {c for c in order if c != torn}

    def append(self, cell_id: str, rows: Sequence[Mapping[str, object]]) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.header)
            for row in rows:
                writer.writerow({**row, "cell_id": cell_id})
        self.done.add(cell_id)


# ---------------------------------------------------------------------------
# Feature diagnostics (predictions P4, P5, P6 of the pre-registration)
# ---------------------------------------------------------------------------


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def connectivity_sweep(
    records: Sequence[QuestionRecord],
    thresholds: Sequence[int] = (1, 2, 3, 5, 8),
) -> dict[str, object]:
    """How degenerate feature 9 is, as a function of its own threshold.

    A feature that is constant across every candidate carries no information and
    is the exact failure that killed 16 of 20 rules in item 3. Measuring it here
    means the degeneracy is reported rather than discovered.

    🔴 This is a DIAGNOSTIC, not a calibration. Picking the threshold that looks
    best on this output would be fitting a parameter on the evaluation data.
    Choosing it belongs to a dated pre-registration over the frozen TRAIN split
    (item 9).
    """
    from fuzzy_context.features.connectivity import pool_connectivity

    out: dict[str, object] = {}
    for threshold in thresholds:
        constant_pools = 0
        values: list[float] = []
        for record in records:
            texts = [chunk.text for chunk in record.pool]
            column = pool_connectivity(texts, min_shared_terms=threshold)
            values.extend(column)
            if len(set(column)) == 1:
                constant_pools += 1
        out[str(threshold)] = {
            "share_of_pools_with_no_variation": constant_pools / len(records),
            "mean": sum(values) / len(values),
        }
    return out


def feature_diagnostics(
    records: Sequence[QuestionRecord], feature_names: Sequence[str]
) -> dict[str, object]:
    """Pairwise Spearman, the position/gold correlation, and nothing else.

    P4 and P5 are ADMISSION criteria: a feature that turns out to be another
    feature relabelled leaves the inventory. That is decided here, on the data,
    not in a docstring.
    """
    columns: dict[str, list[float]] = {name: [] for name in feature_names}
    position_bias: list[float] = []
    for record in records:
        for chunk in record.pool:
            for name in feature_names:
                columns[name].append(chunk.feature(name))
        if "position" in feature_names:
            positions = [chunk.feature("position") for chunk in record.pool]
            flags = [record.is_gold(chunk.chunk_id) for chunk in record.pool]
            if any(flags) and not all(flags):
                position_bias.append(position_gold_correlation(positions, flags))

    names = list(feature_names)
    correlations = {
        f"{a}|{b}": spearman(columns[a], columns[b])
        for index, a in enumerate(names)
        for b in names[index + 1 :]
    }
    payload: dict[str, object] = {
        "n_questions": len(records),
        "n_chunks": len(next(iter(columns.values()))) if columns else 0,
        "spearman": correlations,
        "constant_columns": [
            name for name, values in columns.items() if len(set(values)) == 1
        ],
    }
    # The connectivity threshold is a PARAMETER (section 45.9: thresholds are
    # parameters a reviewer can move, never hidden constants). The smoke run of
    # 2026-09-19 found the default saturates every pool on HotpotQA, so the
    # sweep travels with the data instead of being a note nobody reads.
    if "connectivity" in feature_names:
        payload["connectivity_threshold_sweep"] = connectivity_sweep(records)

    if position_bias:
        payload["position_gold_bias"] = {
            "mean": sum(position_bias) / len(position_bias),
            "n_questions": len(position_bias),
            "reading": (
                "mean position of gold minus mean position of non-gold. Far from 0 "
                "means feature 6 partly reads how the dataset was built."
            ),
        }
    return payload


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_dense_scorer(mode: str):
    """None when the dense channel is not available, and say so out loud."""
    if mode == "skip":
        return None
    try:
        from fuzzy_context.data.dense_provider import TransformerDenseScorer

        scorer = TransformerDenseScorer()
        scorer.score("warmup", ["warmup text"])  # force the load now, not mid-grid
        return scorer
    except Exception as error:  # noqa: BLE001
        if mode == "require":
            raise
        print(f"[dense] unavailable ({type(error).__name__}: {error}); feature 7 is OUT", file=sys.stderr)
        return None


def grid_feature_names(*, dense_available: bool) -> list[str]:
    """Item-6 feature set: inventory 1-10, in inventory order.

    The registry grows with later items; the Item-6 grid must not. Tier
    ``reranker`` (feature 11, Item 12) needs precomputed cross-encoder extras and
    would also reshuffle the seeded series-B orders of a resumed grid.
    """
    return [
        spec.name
        for spec in REGISTRY.specs()
        if spec.tier not in ITEM6_EXCLUDED_TIERS
        and (dense_available or spec.name != "dense_score")
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--series", choices=("a", "b", "both"), default="both")
    parser.add_argument("--n-draws", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260919)
    parser.add_argument("--dense", choices=("auto", "require", "skip"), default="auto")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # Provenance is captured HERE, before anything is measured. Reading it at the
    # end would record whatever commit the working tree reached during the run.
    environment_at_start = snapshot_environment_at_start()

    dense_scorer = build_dense_scorer(args.dense)
    available = grid_feature_names(dense_available=dense_scorer is not None)
    print(f"[grid] features available: {len(available)} -> {available}")

    records, discarded = load_records(args.limit, available, dense_scorer)
    print(f"[grid] {len(records)} records, {discarded} discarded, "
          f"{time.time() - started:.1f}s")

    # Projected pools: CORE5 pinned, one slot for the current series-B subset.
    projections = ProjectionCache(records, pinned=(CORE5_NAMES,))
    pools_for = projections.get
    # A cell is complete iff it has one row per (question, budget).
    rows_per_cell = len(records) * len(ALL_BUDGETS)

    header = [
        "cell_id", "question_id", "budget_tokens", "in_family",
        "gold_recall", "selected_tokens", "n_selected",
    ]
    ledger = EscalationLedger()

    # -- reference arms, in both series' CSVs by being written first ---------
    reference = CheckpointedCsv(
        out / "reference_arms.csv", header, expected_rows_per_cell=rows_per_cell
    )
    core_pools = pools_for(CORE5_NAMES)
    for cell_id, factory in (
        ("REF:topk_relevance", lambda: BaselineTopKSelector()),
        ("REF:fuzzy_20rules", lambda: AdaptiveFuzzySelector()),
    ):
        if cell_id in reference.done:
            continue
        reference.append(cell_id, evaluate_cell(records, core_pools, factory, ALL_BUDGETS))
        print(f"[grid] {cell_id} done")

    # -- series A ------------------------------------------------------------
    if args.series in ("a", "both"):
        series_a = CheckpointedCsv(
            out / "series_a_rule_count.csv", header, expected_rows_per_cell=rows_per_cell
        )
        cells = series_a_cells(n_draws=args.n_draws, seed=args.seed)
        write_json(
            {"n_cells": len(cells), "cells": [cell.describe() for cell in cells]},
            out / "series_a_design.json",
        )
        for index, cell in enumerate(cells, start=1):
            if cell.cell_id in series_a.done:
                continue
            rules = cell.draw.rules
            rows = evaluate_cell(
                records,
                core_pools,
                lambda rules=rules: AdaptiveFuzzySelector(
                    engine=FuzzyInferenceEngine(rules=rules)
                ),
                ALL_BUDGETS,
            )
            series_a.append(cell.cell_id, rows)
            print(f"[grid] A {index}/{len(cells)} {cell.cell_id} "
                  f"({cell.draw.n_rules} rules) {time.time() - started:.0f}s")

    # -- series B ------------------------------------------------------------
    if args.series in ("b", "both"):
        series_b = CheckpointedCsv(
            out / "series_b_feature_set.csv", header, expected_rows_per_cell=rows_per_cell
        )
        cells = series_b_cells(available, n_orders=args.n_draws, seed=args.seed)
        write_json(
            {"n_cells": len(cells), "cells": [cell.describe() for cell in cells]},
            out / "series_b_design.json",
        )
        for index, cell in enumerate(cells, start=1):
            # Every feature set is offered to the hand-written arm first. The
            # ones with no approved rule base land in the ledger, which is the
            # measured boundary of section 6.1, not an error log.
            ledger.try_rule_base(cell.subset.names, subset_name=cell.subset.name)
            if cell.cell_id in series_b.done:
                continue
            names = cell.subset.names
            polarity = dict(cell.polarity)
            rows = evaluate_cell(
                records,
                pools_for(names),
                lambda names=names, polarity=polarity: AggregateSelector(
                    names, polarity=polarity
                ),
                ALL_BUDGETS,
            )
            series_b.append(cell.cell_id, rows)
            if index % 10 == 0 or index == len(cells):
                print(f"[grid] B {index}/{len(cells)} {cell.cell_id} "
                      f"{time.time() - started:.0f}s")

    # -- diagnostics and manifest -------------------------------------------
    write_json(feature_diagnostics(records, available), out / "feature_correlations.json")
    write_json(
        {
            "dataset": DATASET_ID,
            "n_questions": len(records),
            "census": answer_type_census(record.question for record in records),
            "reading": (
                "'unknown' is the share of questions where feature 10 degenerates to "
                "the declared 0.5 for the whole pool (pre-registration P6)."
            ),
        },
        out / "answer_type_census.json",
    )
    ledger.write_json(out / "escalation_ledger.json")

    artefacts = sorted(p for p in out.glob("*") if p.is_file() and p.name != "manifest.json")
    write_json(
        {
            "preregistration": "docs/preregistro/item6_controles_confundimento.md",
            "metric": "gold paragraph recall (NOT task accuracy)",
            "dataset": {
                "repository": DATASET_REPOSITORY,
                "configuration": DATASET_CONFIGURATION,
                "split": DATASET_SPLIT,
                "n_questions": len(records),
                "n_discarded": discarded,
            },
            "tokenizer_id": TOKENIZER_ID,
            "dense_channel": (
                dense_scorer.identity if dense_scorer is not None else "absent: feature 7 excluded, ladder has 9 rungs"
            ),
            "features_available": available,
            "budgets_in_family": list(FAMILY_BUDGETS),
            "budgets_control_only": list(CONTROL_BUDGETS),
            "seed": args.seed,
            "n_draws": args.n_draws,
            "projection_cache_policy": ProjectionCache.POLICY,
            "elapsed_seconds": round(time.time() - started, 1),
            "environment": environment_at_start,
            "environment_at_end": environment(),
            "artifact_sha256": {p.name: sha256_file(p) for p in artefacts},
        },
        out / "manifest.json",
    )
    print(f"[grid] done in {time.time() - started:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
