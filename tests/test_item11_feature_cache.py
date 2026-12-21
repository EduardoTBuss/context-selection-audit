"""D7: the cache stores nine features, and ``token_cost`` has ONE formula.

The feature cache is the artefact every downstream item-11 number rests on, so
two things have to hold and neither of them is visible from a curve:

D7  ``token_cost`` is the single budget-dependent feature. It is NOT in the
    cache. It is recomputed by the registry for the budget being evaluated, so
    the value the model trains on and the value the selector reads at run time
    come from the same line of code. A cached ``token_cost`` column would be
    either four columns a reader can pick wrong, or one column used at the
    wrong budget.

round-trip  what the writer emits, the reader reproduces EXACTLY - features,
    token counts and gold set. A cache that loses the fourth decimal of a
    feature moves a published number and nothing else in the project notices.

All fixtures are synthetic. The real builder needs HotpotQA, a tokenizer and a
dense encoder; this suite must run on a clean machine with no network.
"""

from __future__ import annotations

import ast
import csv
import inspect
from pathlib import Path

import pytest

from conftest import (
    CACHE_BUILD_BUDGET,
    synthetic_cache,
    ten_feature_record,
    write_feature_cache,
)
from fuzzy_context.data.hotpotqa import DATASET_ID
from fuzzy_context.experiments.feature_cache import (
    CachedPool,
    answer_free,
    iter_cached_pools,
    load_pools,
)
from fuzzy_context.features import PoolContext, REGISTRY
from fuzzy_context.models.features import FEATURE_NAMES, STATIC_FEATURE_NAMES
from fuzzy_context.schemas import ContextBudget
from scripts.build_feature_cache import BUILD_BUDGET_TOKENS, CACHE_COLUMNS, build


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    return synthetic_cache(tmp_path / "cache.csv", n_train=3, n_test=2)


# ---------------------------------------------------------------------------
# D7. What the cache does and does not carry
# ---------------------------------------------------------------------------


def test_the_cache_has_no_token_cost_column() -> None:
    """D7: caching the one budget-dependent feature is how it gets used wrong."""
    assert "token_cost" not in CACHE_COLUMNS
    assert "token_cost" not in STATIC_FEATURE_NAMES
    assert set(STATIC_FEATURE_NAMES) | {"token_cost"} == set(FEATURE_NAMES)
    assert len(STATIC_FEATURE_NAMES) == 9


def test_token_cost_is_the_only_budget_dependent_feature_in_the_registry() -> None:
    """D7 rests on this; if a second one appeared, the cache would be wrong."""
    dependent = {name for name in FEATURE_NAMES if REGISTRY.get(name).budget_dependent}
    assert dependent == {"token_cost"}


def test_the_written_header_is_the_declared_column_list(cache_path: Path) -> None:
    """A cache whose header drifts from CACHE_COLUMNS is read by name, silently."""
    header = cache_path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(CACHE_COLUMNS)
    assert "token_cost" not in header


def test_the_builder_writes_exactly_the_declared_columns() -> None:
    """Pins the test mirror in conftest against the production writer itself."""
    tree = ast.parse(inspect.cleandoc(inspect.getsource(build)))
    writerows = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "writerow"
    ]
    assert len(writerows) == 1
    payload = writerows[0].args[0]
    assert isinstance(payload, ast.Dict)

    written: set[str] = set()
    for key, value in zip(payload.keys, payload.values):
        if key is None:  # a ** expansion
            expanded = ast.unparse(value)
            assert "STATIC_FEATURE_NAMES" in expanded, expanded
            written |= set(STATIC_FEATURE_NAMES)
            continue
        assert isinstance(key, ast.Constant)
        written.add(key.value)
    assert written == set(CACHE_COLUMNS)


def test_the_pool_is_built_at_the_recorded_budget() -> None:
    """The build budget only reaches token_cost, which the cache discards."""
    assert BUILD_BUDGET_TOKENS == CACHE_BUILD_BUDGET


# ---------------------------------------------------------------------------
# Round-trip: writer -> reader, with nothing lost
# ---------------------------------------------------------------------------


def test_what_the_writer_emits_the_reader_reproduces_exactly(tmp_path: Path) -> None:
    """Round-trip: same features, same token counts, same gold set, bit for bit."""
    records = [
        ten_feature_record(row_id="a", split="train", gold_titles=("Alpha Particle",)),
        ten_feature_record(
            row_id="b", split="test", gold_titles=("Beta Decay", "Helium")
        ),
    ]
    path = write_feature_cache(tmp_path / "cache.csv", records)
    pools = load_pools(path)

    assert [pool.question_id for pool in pools] == [r.question_id for r in records]
    for pool, record in zip(pools, records):
        assert pool.split == record.split
        assert pool.question == record.question
        assert pool.chunk_ids == tuple(c.chunk_id for c in record.pool)
        assert pool.texts == tuple(c.text for c in record.pool)
        assert pool.token_counts == tuple(c.token_count for c in record.pool)
        assert pool.gold_chunk_ids == record.gold_chunk_ids
        assert pool.static_features == tuple(
            {name: c.feature(name) for name in STATIC_FEATURE_NAMES} for c in record.pool
        )


def test_the_round_trip_restores_all_ten_features_at_the_build_budget(
    tmp_path: Path,
) -> None:
    """D7: the ninth-decimal test - a recomputed token_cost must match the built one."""
    record = ten_feature_record(row_id="a", split="train")
    path = write_feature_cache(tmp_path / "cache.csv", [record])
    restored = load_pools(path)[0].pool_at(ContextBudget(max_tokens=CACHE_BUILD_BUDGET))

    assert [dict(c.features) for c in restored] == [dict(c.features) for c in record.pool]
    assert [c.token_count for c in restored] == [c.token_count for c in record.pool]
    assert [c.dataset_id for c in restored] == [DATASET_ID] * len(record.pool)


def test_text_survives_commas_quotes_newlines_and_non_ascii(tmp_path: Path) -> None:
    """A paragraph is arbitrary text; CSV quoting must not corrupt one."""
    nasty = 'Ångström, "the" unit\nand a second line; 中文 — em dash'
    path = tmp_path / "cache.csv"
    row = {name: 0.5 for name in STATIC_FEATURE_NAMES}
    row.update(
        {
            "question_id": "hotpotqa:q1",
            "split": "test",
            "question": "quoi, ça?",
            "chunk_id": "hotpotqa:q1#00",
            "pool_index": 0,
            "text": nasty,
            "token_count": 9,
            "is_gold": 1,
        }
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CACHE_COLUMNS))
        writer.writeheader()
        writer.writerow(row)

    pool = load_pools(path)[0]
    assert pool.texts == (nasty,)
    assert pool.question == "quoi, ça?"
    assert pool.pool_at(ContextBudget(max_tokens=64))[0].text == nasty


# ---------------------------------------------------------------------------
# D7. token_cost comes from the registry, per budget
# ---------------------------------------------------------------------------


def registry_token_cost(pool: CachedPool, budget_tokens: int) -> tuple[float, ...]:
    """The value straight out of the registry - the single source of the formula."""
    return REGISTRY.get("token_cost").extract(
        PoolContext(
            question=pool.question,
            texts=pool.texts,
            token_counts=pool.token_counts,
            budget_tokens=budget_tokens,
            dataset_id=DATASET_ID,
        )
    )


@pytest.mark.parametrize("budget_tokens", [256, 512, 1024, 2048])
def test_pool_at_takes_token_cost_from_the_registry_and_not_a_second_formula(
    cache_path: Path, budget_tokens: int
) -> None:
    """D7: one formula. A reimplementation here once moved a published number."""
    pool = load_pools(cache_path)[0]
    materialised = pool.pool_at(ContextBudget(max_tokens=budget_tokens))
    assert tuple(c.feature("token_cost") for c in materialised) == registry_token_cost(
        pool, budget_tokens
    )


def test_a_different_budget_changes_token_cost_and_nothing_else(
    cache_path: Path,
) -> None:
    """D7/D9: the ten-column vector is budget-specific in exactly one column."""
    pool = load_pools(cache_path)[0]
    tight = pool.pool_at(ContextBudget(max_tokens=256))
    loose = pool.pool_at(ContextBudget(max_tokens=1024))

    assert [c.feature("token_cost") for c in tight] != [
        c.feature("token_cost") for c in loose
    ]
    assert all(
        a.feature("token_cost") >= b.feature("token_cost") for a, b in zip(tight, loose)
    )
    for name in STATIC_FEATURE_NAMES:
        assert [c.feature(name) for c in tight] == [c.feature(name) for c in loose], name
    assert [c.token_count for c in tight] == [c.token_count for c in loose]


def test_a_stale_cached_token_cost_column_cannot_reach_a_chunk(tmp_path: Path) -> None:
    """D7: even a cache written by a future careless builder is recomputed."""
    record = ten_feature_record(row_id="a", split="train")
    path = tmp_path / "cache.csv"
    columns = (*CACHE_COLUMNS, "token_cost")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for index, chunk in enumerate(record.pool):
            writer.writerow(
                {
                    "question_id": record.question_id,
                    "split": record.split,
                    "question": record.question,
                    "chunk_id": chunk.chunk_id,
                    "pool_index": index,
                    "text": chunk.text,
                    "token_count": chunk.token_count,
                    **{name: chunk.feature(name) for name in STATIC_FEATURE_NAMES},
                    "is_gold": int(record.is_gold(chunk.chunk_id)),
                    "token_cost": 0.123456,  # a value from nowhere
                }
            )

    pool = load_pools(path)[0]
    assert all("token_cost" not in static for static in pool.static_features)
    materialised = pool.pool_at(ContextBudget(max_tokens=256))
    assert tuple(c.feature("token_cost") for c in materialised) == registry_token_cost(
        pool, 256
    )
    assert all(c.feature("token_cost") != 0.123456 for c in materialised)


def test_materialising_a_pool_at_a_non_positive_budget_raises(cache_path: Path) -> None:
    """A zero budget would make token_cost meaningless instead of loud."""
    pool = load_pools(cache_path)[0]
    with pytest.raises(ValueError, match="positive budget"):
        pool.pool_at(ContextBudget(max_tokens=0))


# ---------------------------------------------------------------------------
# Reading: splits, limits and partially written caches
# ---------------------------------------------------------------------------


def test_the_reader_filters_by_split_and_keeps_the_gold_set(cache_path: Path) -> None:
    """The runner reads train and test separately; dev is not even requested."""
    train = load_pools(cache_path, splits=["train"])
    test = load_pools(cache_path, splits=["test"])
    assert [p.split for p in train] == ["train"] * 3
    assert [p.split for p in test] == ["test"] * 2
    assert set(p.question_id for p in train).isdisjoint(p.question_id for p in test)
    assert all(p.gold_chunk_ids for p in train + test)


def test_an_unknown_split_name_raises_instead_of_returning_nothing(
    cache_path: Path,
) -> None:
    """A typo in a split name must not look like an empty dataset."""
    with pytest.raises(ValueError, match="unknown split"):
        load_pools(cache_path, splits=["dev_", "train"])


def test_the_limit_counts_questions_not_rows(cache_path: Path) -> None:
    """A smoke run asks for two questions and must get two whole pools."""
    pools = load_pools(cache_path, splits=["train"], limit=2)
    assert len(pools) == 2
    assert all(len(p.chunk_ids) == 5 for p in pools)


def test_a_cache_with_a_missing_row_fails_loudly(tmp_path: Path) -> None:
    """A run killed mid-write must not let a selector see half a pool."""
    record = ten_feature_record(row_id="a", split="train")
    path = write_feature_cache(tmp_path / "cache.csv", [record])
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:1] + lines[2:]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="gap in its pool_index"):
        load_pools(path)


def test_an_interrupted_question_block_is_not_silently_stitched(
    tmp_path: Path,
) -> None:
    """Rows of one question arriving in two blocks means the file is corrupt."""
    records = [
        ten_feature_record(row_id="a", split="train"),
        ten_feature_record(row_id="b", split="train"),
    ]
    path = write_feature_cache(tmp_path / "cache.csv", records)
    lines = path.read_text(encoding="utf-8").splitlines()
    # Move one row of question "a" to the end: both blocks now have gaps.
    scrambled = [lines[0], *lines[2:], lines[1]]
    path.write_text("\n".join(scrambled) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="gap in its pool_index"):
        load_pools(path)


def test_an_empty_cache_yields_no_pools_instead_of_crashing(tmp_path: Path) -> None:
    """Edge: a header-only file is empty, not broken - the runner then refuses."""
    path = tmp_path / "cache.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=list(CACHE_COLUMNS)).writeheader()
    assert load_pools(path) == ()
    assert list(iter_cached_pools(path)) == []


def test_the_cache_carries_no_answer_text(cache_path: Path) -> None:
    """The label barrier: an unused answer column is one more place to leak from."""
    assert "answer" not in CACHE_COLUMNS
    assert all(answer_free(pool) for pool in load_pools(cache_path))
