"""Item-6 grid feature set must not grow with the registry.

Item 12 registered feature 11 (``cross_encoder``, tier ``reranker``). The Item-6
grid derives its feature list from the registry, so without an explicit
exclusion a resumed ``run_confound_grid.py`` would (a) request cross-encoder
extras that the Item-6 records never carry and (b) reshuffle the seeded series-B
orders of the partially executed grid. These tests pin the pre-Item-12 set
without loading data or the dense model.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

from fuzzy_context.experiments import series_b_cells
from fuzzy_context.features import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_confound_grid.py"
GOLDEN_SERIES_B = ROOT / "artifacts" / "confound" / "series_b_design.json"
ITEM6_SEED = 20260919
ITEM6_DRAWS = 10

# Inventory 1-10, in inventory order: the list the partial Item-6 grid ran with.
PRE_ITEM12_FEATURES = [
    "relevance",
    "redundancy",
    "token_cost",
    "reliability",
    "recency",
    "position",
    "dense_score",
    "question_coverage",
    "connectivity",
    "answer_type_match",
]


@pytest.fixture(scope="module")
def grid_script():
    """Import the script as a module, undoing its HF offline env defaults."""
    before = set(os.environ)
    try:
        spec = importlib.util.spec_from_file_location("run_confound_grid_under_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for key in set(os.environ) - before:
            del os.environ[key]
    return module


def test_registry_really_carries_the_reranker_feature() -> None:
    # Guard: without feature 11 in the registry the tests below prove nothing.
    assert REGISTRY.get("cross_encoder").tier == "reranker"
    assert REGISTRY.get("cross_encoder").inventory_id == 11


def test_item6_feature_set_is_the_pre_item12_inventory_in_order(grid_script) -> None:
    assert grid_script.grid_feature_names(dense_available=True) == PRE_ITEM12_FEATURES


def test_item6_feature_set_without_dense_drops_only_feature_7(grid_script) -> None:
    assert grid_script.grid_feature_names(dense_available=False) == [
        name for name in PRE_ITEM12_FEATURES if name != "dense_score"
    ]


def test_item6_series_b_design_matches_the_committed_partial_grid(grid_script) -> None:
    """Byte-level design identity with the grid already on disk (268 cells)."""
    golden = json.loads(GOLDEN_SERIES_B.read_text(encoding="utf-8"))
    cells = series_b_cells(
        grid_script.grid_feature_names(dense_available=True),
        n_orders=ITEM6_DRAWS,
        seed=ITEM6_SEED,
    )
    assert len(cells) == golden["n_cells"] == 268
    assert [cell.describe() for cell in cells] == golden["cells"]
