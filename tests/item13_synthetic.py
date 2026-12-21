"""Synthetic Item-13 curves and census payloads (no MuSiQue data exists yet).

Recall values live on the 1/4 grid so every paired contrast is exact in
binary floating point.  The default design reproduces the HotpotQA pattern:
T2-R1 and T3 confirmed, T4 refuted, T5 confirmed, T2-part-R3 confirmed.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fuzzy_context.experiments.runtime import sha256_file, sha256_file_eol_normalized
from fuzzy_context.experiments.transfer_contract import (
    BUDGETS,
    CURVE_COLUMNS,
    FUZZY_ARM,
    GBM_ARM,
    HOPS_COLUMNS,
    IN_FAMILY_BUDGETS,
    LOGISTIC_ARM,
    LOGISTIC_SEEDS,
    NORMATIVE_DOCUMENTS,
    ORACLE_ARM,
    RERANKER_ARM,
    RULE_IDS,
    SUPERVISED_ARM,
    THEOREM_DEAD_RULES,
    TOPK_ARM,
    T_NORMS,
    curve_cells,
    format_seed,
)

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_N = 40
SMALL_FLOOR = 30  # injected MIN_EVAL_QUESTIONS for n=40 synthetic curves
SMALL_B = 200

Cell = tuple[str, int | None, int]


@dataclass
class SyntheticDesign:
    """Mutable ``(arm, seed, budget) -> recall vector`` design over ``n`` questions."""

    n: int = DEFAULT_N
    cells: dict[Cell, np.ndarray] = field(default_factory=dict)

    @property
    def questions(self) -> tuple[str, ...]:
        return tuple(f"musique:q{index:04d}" for index in range(self.n))

    def get(self, arm: str, budget: int, seed: int | None = None) -> np.ndarray:
        return self.cells[(arm, seed, budget)]

    def set(self, arm: str, budget: int, values: np.ndarray, seed: int | None = None) -> None:
        self.cells[(arm, seed, budget)] = np.asarray(values, dtype=float).copy()

    def set_logistic(self, budget: int, values: np.ndarray) -> None:
        for seed in LOGISTIC_SEEDS:
            self.set(LOGISTIC_ARM, budget, values, seed)

    def rows(self) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for arm, seed, budget in curve_cells():
            vector = self.cells[(arm, seed, budget)]
            for question, value in zip(self.questions, vector):
                rows.append(
                    {
                        "arm": arm,
                        "seed": format_seed(seed),
                        "budget_tokens": str(budget),
                        "in_family": str(int(budget in IN_FAMILY_BUDGETS)),
                        "question_id": question,
                        "gold_recall": repr(float(value)),
                        "selected_tokens": str(budget // 2),
                        "n_selected": "2",
                    }
                )
        return rows


def base_design(n: int = DEFAULT_N) -> SyntheticDesign:
    index = np.arange(n)
    topk = np.where(index % 2 == 0, 0.25, 0.5)
    reranker_bump = {
        256: np.ones(n, dtype=bool),
        512: index % 4 != 0,
        1024: index % 2 == 0,
        2048: index % 4 == 0,
    }
    design = SyntheticDesign(n)
    for budget in BUDGETS:
        reranker = topk + 0.25 * reranker_bump[budget]
        design.set(TOPK_ARM, budget, topk)
        design.set(RERANKER_ARM, budget, reranker)
        design.set(ORACLE_ARM, budget, np.ones(n))
        design.set(FUZZY_ARM, budget, np.maximum(topk - 0.25, 0.0))
        design.set(GBM_ARM, budget, topk)
        design.set(SUPERVISED_ARM, budget, reranker + 0.25 * (index % 2 == 0))
        for seed in LOGISTIC_SEEDS:
            design.set(LOGISTIC_ARM, budget, topk + 0.25 * ((index + seed) % 3 != 0), seed)
    return design


def census_payload(*, fire: dict[tuple[str, int, str], int] | None = None) -> dict[str, object]:
    fire = fire or {}
    payload: dict[str, object] = {}
    for t_norm in T_NORMS:
        payload[t_norm] = {
            str(budget): {
                "events": 100,
                "rule_firings": {
                    rule: fire.get((t_norm, budget, rule), 0 if rule in THEOREM_DEAD_RULES else 50)
                    for rule in RULE_IDS
                },
            }
            for budget in BUDGETS
        }
    return payload


def hops_rows(design: SyntheticDesign) -> list[dict[str, str]]:
    return [
        {"question_id": question, "hops": str(2 + index % 3)}
        for index, question in enumerate(design.questions)
    ]


def item12_summary(path: Path, *, topk: float = 0.90, reranker: float = 0.95) -> Path:
    payload = {
        "R1": {"evidence": {"estimate": reranker - topk}},
        "descriptive": {
            "mean_recall_by_group": {"topk_relevance@512": topk, "reranker_topk@512": reranker}
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_csv(path: Path, fieldnames, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_run(
    run_dir: Path,
    design: SyntheticDesign,
    *,
    census: dict[str, object] | None = None,
    with_hops: bool = False,
    n_declared: int | None = None,
) -> Path:
    """Write a complete synthetic run directory with a consistent manifest."""

    run_dir.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "curve.csv", CURVE_COLUMNS, design.rows())
    (run_dir / "activation_census.json").write_text(
        json.dumps(census or census_payload()), encoding="utf-8"
    )
    names = ["curve.csv", "activation_census.json"]
    if with_hops:
        write_csv(run_dir / "question_hops.csv", HOPS_COLUMNS, hops_rows(design))
        names.append("question_hops.csv")
    manifest = {
        "status": "completed",
        "evaluation_split": "test",
        "n_questions": design.n if n_declared is None else n_declared,
        "outputs": {name: {"sha256": sha256_file(run_dir / name)} for name in names},
        "normative_documents": {
            relative: {"sha256": sha256_file_eol_normalized(REPOSITORY / relative)}
            for relative in NORMATIVE_DOCUMENTS
        },
        "environment_at_start": {"git_commit": "a" * 40},
        "theorem_dead_set": sorted(THEOREM_DEAD_RULES),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir


def resync_output_hash(run_dir: Path, name: str) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][name]["sha256"] = sha256_file(run_dir / name)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
