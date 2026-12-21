"""Guarda de retomada do grid do Item 6 (F2, 2026-09-23).

A série B parou em 135/268 no commit 68002cb; o HEAD atual mudou
run_confound_grid.py, runtime.py e extractors.py. Antes de retomar em HEAD:

  G1  os desenhos (séries A e B) regenerados em HEAD são IGUAIS aos gravados;
  G2  o braço de referência topk e as células B #1 e #135 (a última feita),
      recomputados em HEAD, reproduzem linha a linha o que está no CSV.

Só leitura sobre artifacts/confound. Sai com código 0 sse tudo bate.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

REPO = Path(r"C:\repositorio\fuzzy-context-harness")
OUT = REPO / "artifacts" / "confound"
LIMIT, SEED, N_DRAWS = 1000, 20260919, 10
COLS = ("budget_tokens", "in_family", "gold_recall", "selected_tokens", "n_selected")

spec = importlib.util.spec_from_file_location("rcg", REPO / "scripts" / "run_confound_grid.py")
rcg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rcg)  # type: ignore[union-attr]

from fuzzy_context.experiments import series_a_cells, series_b_cells  # noqa: E402
from fuzzy_context.selectors.aggregate_selector import AggregateSelector  # noqa: E402
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector  # noqa: E402

t0 = time.time()
report: dict[str, object] = {}

dense = rcg.build_dense_scorer("require")
available = rcg.grid_feature_names(dense_available=True)
report["features_available"] = available

# -- G1: desenhos -----------------------------------------------------------
def same_design(cells, path: Path) -> bool:
    stored = json.loads(path.read_text(encoding="utf-8"))
    regen = json.loads(json.dumps({"n_cells": len(cells), "cells": [c.describe() for c in cells]}))
    return stored == regen

a_cells = series_a_cells(n_draws=N_DRAWS, seed=SEED)
b_cells = series_b_cells(available, n_orders=N_DRAWS, seed=SEED)
report["G1_series_a_design_equal"] = same_design(a_cells, OUT / "series_a_design.json")
report["G1_series_b_design_equal"] = same_design(b_cells, OUT / "series_b_design.json")
print("[guard] G1", report["G1_series_a_design_equal"], report["G1_series_b_design_equal"], flush=True)

# -- células já feitas, na ordem do CSV ----------------------------------------
def read_cell_rows(path: Path, wanted: set[str]) -> tuple[list[str], dict[str, list[dict]]]:
    order: list[str] = []
    rows: dict[str, list[dict]] = {w: [] for w in wanted}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cid = row["cell_id"]
            if not order or order[-1] != cid:
                if cid not in order:
                    order.append(cid)
            if cid in rows:
                rows[cid].append(row)
    return order, rows

b_order, _ = read_cell_rows(OUT / "series_b_feature_set.csv", set())
report["series_b_done_cells"] = len(b_order)
design_ids = [c.cell_id for c in b_cells]
report["G1_done_cells_are_design_prefix"] = b_order == design_ids[: len(b_order)]
first_id, last_id = b_order[0], b_order[-1]
_, b_rows = read_cell_rows(OUT / "series_b_feature_set.csv", {first_id, last_id})
_, ref_rows = read_cell_rows(OUT / "reference_arms.csv", {"REF:topk_relevance"})

# -- G2: recomputação --------------------------------------------------------
records, discarded = rcg.load_records(LIMIT, available, dense)
report["n_records"], report["n_discarded"] = len(records), discarded
print(f"[guard] {len(records)} records in {time.time() - t0:.0f}s", flush=True)

def compare(stored: list[dict], fresh: list[dict]) -> dict[str, object]:
    key = lambda r: (r["question_id"], str(r["budget_tokens"]))  # noqa: E731
    s = {key(r): r for r in stored}
    f = {key(r): r for r in fresh}
    mismatches = [k for k in f if k not in s or any(str(f[k][c]) != s[k][c] for c in COLS)]
    return {"n_stored": len(s), "n_fresh": len(f), "keys_equal": set(s) == set(f),
            "n_mismatch": len(mismatches), "examples": [list(k) for k in mismatches[:5]]}

core = {r.question_id: rcg.project_pool(r, rcg.CORE5_NAMES) for r in records}
report["G2_ref_topk"] = compare(
    ref_rows["REF:topk_relevance"],
    rcg.evaluate_cell(records, core, lambda: BaselineTopKSelector(), rcg.ALL_BUDGETS),
)
by_id = {c.cell_id: c for c in b_cells}
for tag, cid in (("G2_b_first", first_id), ("G2_b_last_done", last_id)):
    cell = by_id[cid]
    names, polarity = cell.subset.names, dict(cell.polarity)
    pools = {r.question_id: rcg.project_pool(r, names) for r in records}
    fresh = rcg.evaluate_cell(records, pools, lambda: AggregateSelector(names, polarity=polarity), rcg.ALL_BUDGETS)
    report[tag] = {"cell_id": cid, **compare(b_rows[cid], fresh)}
    print(f"[guard] {tag} {cid} mismatch={report[tag]['n_mismatch']}", flush=True)

ok = (
    report["G1_series_a_design_equal"] and report["G1_series_b_design_equal"]
    and report["G1_done_cells_are_design_prefix"]
    and all(report[t]["keys_equal"] and report[t]["n_mismatch"] == 0
            for t in ("G2_ref_topk", "G2_b_first", "G2_b_last_done"))
)
report["PASS"] = bool(ok)
report["elapsed_s"] = round(time.time() - t0, 1)
out = Path(__file__).with_name("item6_resume_guard_report.json")
out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
sys.exit(0 if ok else 1)
