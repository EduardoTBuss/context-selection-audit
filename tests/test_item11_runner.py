"""The runner: it refuses dev, it repeats itself, and it resumes without duplicating.

Three risks live in ``scripts/run_data_efficiency.py`` and none of them shows up
in a curve that looks plausible:

1. **The dev split.** It was spent on items 2, 3 and 6. Evaluating item 11 on it
   would be a second look at data already seen, and the only defence is a
   refusal on the command line - tested here, including the proof that the
   refusal fires for its own reason and not because the script broke earlier.
2. **Determinism.** A cell that cannot be reproduced is not a measurement. The
   same seeds over the same cache must produce a byte-identical ``curve.csv``.
3. **Resumption.** The run takes hours and will be interrupted. The checkpoint
   is keyed by ``cell_id`` PLUS the budget, so a resumed run must neither
   recompute a finished cell nor append it twice - a duplicated cell would
   silently double-weight one seed in every mean the paper reports.

The cache here is synthetic, built by ``conftest.synthetic_cache``: no network,
no dataset download, no LLM, a handful of questions.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import synthetic_cache, ten_feature_record, write_feature_cache
from fuzzy_context.experiments.data_efficiency import Cell
from fuzzy_context.experiments.feature_cache import load_pools
from fuzzy_context.schemas import ContextBudget
from scripts.run_data_efficiency import (
    CURVE_COLUMNS,
    BudgetView,
    cell_key,
    gold_recall,
    main,
)

# One budget, two arms, two seeds: four cells over four test questions. Small
# enough to run three times in a test module, real enough to go through every
# production path the full grid uses.
SMOKE_ARMS = ("topk_relevance", "oracle_ceiling", "logistic_n")
SMOKE = ("--arms", *SMOKE_ARMS, "--n-grid", "0", "10", "--seeds", "11", "12")


@pytest.fixture(scope="module")
def cache_path(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("item11_cache")
    return synthetic_cache(directory / "cache.csv", n_train=12, n_test=4)


def run(cache: Path, out: Path, *extra: str) -> int:
    return main(["--cache", str(cache), "--out", str(out), "--budgets", "256", *extra])


def curve_rows(out: Path) -> list[dict[str, str]]:
    with (out / "curve.csv").open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# The dev split is refused, and refused for its own reason
# ---------------------------------------------------------------------------


def test_evaluating_on_dev_is_refused_with_the_reason_written_out(
    cache_path: Path, tmp_path: Path
) -> None:
    """The pre-registration forbids dev: items 2, 3 and 6 already spent it."""
    with pytest.raises(SystemExit) as raised:
        run(cache_path, tmp_path / "out", "--evaluation-split", "dev", *SMOKE)

    message = str(raised.value)
    assert "refusing to evaluate on dev" in message
    assert "items 2, 3 and 6" in message
    assert "pre-registration" in message.lower()
    assert not (tmp_path / "out").exists(), "the refusal must precede any output"


def test_the_dev_refusal_fires_before_anything_else_can_fail(tmp_path: Path) -> None:
    """Sensitivity: the refusal must not be the script dying of a missing cache."""
    missing = tmp_path / "nowhere.csv"
    with pytest.raises(SystemExit) as refused:
        main(["--cache", str(missing), "--out", str(tmp_path / "a"),
              "--evaluation-split", "dev"])
    assert "refusing to evaluate on dev" in str(refused.value)

    # Same missing cache, allowed split: a DIFFERENT error, so the message above
    # really came from the split check and not from the filesystem.
    with pytest.raises(SystemExit) as missing_cache:
        main(["--cache", str(missing), "--out", str(tmp_path / "b")])
    assert "no feature cache" in str(missing_cache.value)
    assert "refusing to evaluate on dev" not in str(missing_cache.value)


def test_an_unknown_evaluation_split_is_refused_too(tmp_path: Path) -> None:
    """A typo must not silently evaluate on something else."""
    with pytest.raises(SystemExit, match="unknown evaluation split"):
        main(["--cache", str(tmp_path / "nowhere.csv"), "--out", str(tmp_path),
              "--evaluation-split", "validation"])


def test_dev_questions_in_the_cache_never_reach_the_curve(tmp_path: Path) -> None:
    """The refusal is a flag; this is the same rule enforced by the reader."""
    records = [
        *[ten_feature_record(row_id=f"tr{i}", split="train") for i in range(10)],
        *[ten_feature_record(row_id=f"dv{i}", split="dev") for i in range(3)],
        *[ten_feature_record(row_id=f"te{i}", split="test") for i in range(2)],
    ]
    cache = write_feature_cache(tmp_path / "cache.csv", records)
    out = tmp_path / "out"
    assert run(cache, out, "--arms", "topk_relevance") == 0

    question_ids = {row["question_id"] for row in curve_rows(out)}
    assert question_ids == {"hotpotqa:te0", "hotpotqa:te1"}
    assert not any("dv" in qid for qid in question_ids)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_two_runs_with_the_same_seeds_write_an_identical_curve(
    cache_path: Path, tmp_path: Path
) -> None:
    """A cell that cannot be reproduced byte for byte is not a measurement."""
    first, second = tmp_path / "first", tmp_path / "second"
    assert run(cache_path, first, *SMOKE) == 0
    assert run(cache_path, second, *SMOKE) == 0

    assert digest(first / "curve.csv") == digest(second / "curve.csv")
    rows = curve_rows(first)
    assert list(rows[0]) == list(CURVE_COLUMNS)
    # Five cells, and the fifth is the one an arithmetic shortcut drops: with
    # n_grid=(0, 10) and two seeds, D10 collapses n=0 to ONE pool-order floor
    # cell, so it is topk + oracle + floor + two seeded draws, not four.
    assert len(rows) == 5 * 4
    assert {row["arm"] for row in rows} == set(SMOKE_ARMS)
    assert all(row["budget_tokens"] == "256" for row in rows)
    assert all(row["in_family"] == "1" for row in rows)


def test_the_manifest_and_the_ceiling_are_derived_from_the_curve_that_was_written(
    cache_path: Path, tmp_path: Path
) -> None:
    """A ceiling accumulated in memory would ignore the cells a resume skipped."""
    out = tmp_path / "out"
    assert run(cache_path, out, *SMOKE) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    ceiling = json.loads((out / "oracle_ceiling.json").read_text(encoding="utf-8"))

    assert manifest["evaluation_split"] == "test"
    assert manifest["training_split"] == "train"
    assert manifest["refused_split"] == "dev"
    assert manifest["sha256"]["curve.csv"] == digest(out / "curve.csv")
    assert len(manifest["cells"]) == 5
    assert manifest["state"] == "completed"
    assert manifest["exit_code"] == 0
    assert manifest["counts"] == {
        "actual_groups": 5,
        "actual_rows": 20,
        "expected_groups": 5,
        "expected_questions_per_group": 4,
        "expected_rows": 20,
    }
    assert manifest["matrix"]["budgets"] == [256]
    assert manifest["matrix"]["arms"] == list(SMOKE_ARMS)
    assert manifest["matrix"]["seeds"] == [11, 12]
    assert manifest["matrix"]["n_grid"] == [0, 10]
    assert manifest["gold_chunks_census"]["test"]["questions"] == 4
    assert manifest["gold_chunks_census"]["train"]["questions"] == 12
    assert manifest["gold_chunks_census"]["test"]["by_gold_chunks"] == {"2": 4}
    assert manifest["command"]["args"]["limit_test"] is None
    assert manifest["cwd"]
    assert manifest["normative_documents"]
    addendum = "docs/reviews/stats_item11_adendo_pre_run_2026-09-20.md"
    assert addendum in manifest["analysis_plan"]
    assert addendum in manifest["normative_documents"]

    oracle_rows = [r for r in curve_rows(out) if r["arm"] == "oracle_ceiling"]
    expected = sum(float(r["gold_recall"]) for r in oracle_rows) / len(oracle_rows)
    entry = ceiling["by_budget"]["256"]
    assert entry["mean_gold_recall"] == pytest.approx(expected)
    assert entry["n_questions"] == len(oracle_rows)
    assert "CEILING" in entry["reading"]


def test_gbm_identity_records_the_frozen_early_stopping_procedure(
    cache_path: Path, tmp_path: Path
) -> None:
    """The pre-run addendum requires the GBM discontinuity to be auditable."""
    out = tmp_path / "out"
    assert run(
        cache_path,
        out,
        "--arms",
        "gbm_n",
        "--n-grid",
        "10",
        "--seeds",
        "11",
    ) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    identity = manifest["arm_identities"]["gbm_n:n=10:seed=11:budget=256"]
    assert identity["n_training_paragraphs"] == identity["labels_consumed_paragraphs"]
    assert identity["early_stopping_auto_threshold_crossed"] is False
    assert identity["do_early_stopping_"] is False
    assert identity["n_iter_"] > 0
    assert identity["validation_fraction"] == pytest.approx(0.1)


def test_the_ceiling_is_at_least_every_other_arm_on_this_cache(
    cache_path: Path, tmp_path: Path
) -> None:
    """P4 reads the gap to the ceiling; a ceiling below an arm makes it nonsense."""
    out = tmp_path / "out"
    assert run(cache_path, out, *SMOKE) == 0

    by_arm: dict[str, dict[str, float]] = {}
    for row in curve_rows(out):
        by_arm.setdefault(row["arm"], {})[row["question_id"]] = float(row["gold_recall"])
    ceiling = by_arm["oracle_ceiling"]
    for arm, recalls in by_arm.items():
        for question_id, value in recalls.items():
            assert ceiling[question_id] >= value, (arm, question_id)


# ---------------------------------------------------------------------------
# Resumption
# ---------------------------------------------------------------------------


def test_the_checkpoint_key_carries_the_budget(cache_path: Path) -> None:
    """D9: the same cell at two budgets is two rows of work, not one."""
    cell = Cell("logistic_n", 10, 11)
    assert cell_key(cell, 256) == "logistic_n:n=10:seed=11:budget=256"
    assert cell_key(cell, 256) != cell_key(cell, 512)


def test_an_incomplete_cell_is_removed_and_recomputed_without_duplicates(
    cache_path: Path, tmp_path: Path
) -> None:
    """Seeing one row of a cell must never make all its other questions done."""
    out = tmp_path / "out"
    args = ("--arms", "topk_relevance", "oracle_ceiling")
    assert run(cache_path, out, *args) == 0
    rows = curve_rows(out)
    topk = [row for row in rows if row["arm"] == "topk_relevance"]
    oracle = [row for row in rows if row["arm"] == "oracle_ceiling"]

    # Emulate a killed append: the first group is intact, the second has one row.
    with (out / "curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows([*topk, oracle[0]])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["state"] = "interrupted"
    manifest["exit_code"] = 130
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert run(cache_path, out, *args) == 0
    resumed = curve_rows(out)

    keys = [row["cell_id"] for row in resumed]
    assert len(set(keys)) == 2
    assert len(keys) == 2 * 4
    for key in set(keys):
        assert keys.count(key) == 4, key
    assert [row for row in resumed if row["arm"] == "topk_relevance"] == topk
    final_manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert set(final_manifest["arm_identities"]) == set(keys)


def test_a_torn_final_row_with_question_id_is_not_a_complete_cell(
    cache_path: Path, tmp_path: Path
) -> None:
    """A kill after question_id must not let blank metrics pass the census."""
    out = tmp_path / "out"
    args = ("--arms", "topk_relevance")
    assert run(cache_path, out, *args) == 0
    rows = curve_rows(out)
    rows[-1]["gold_recall"] = ""
    rows[-1]["selected_tokens"] = ""
    rows[-1]["n_selected"] = ""
    with (out / "curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    manifest["state"] = "interrupted"
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert run(cache_path, out, *args) == 0
    repaired = curve_rows(out)
    assert len(repaired) == 4
    assert all(row["gold_recall"] for row in repaired)
    assert all(row["selected_tokens"] for row in repaired)
    assert all(row["n_selected"] for row in repaired)


def test_a_resume_refuses_to_change_the_effective_matrix(
    cache_path: Path, tmp_path: Path
) -> None:
    """A wider matrix is a new execution, not an append into old provenance."""
    out = tmp_path / "out"
    assert main(["--cache", str(cache_path), "--out", str(out), "--budgets", "256",
                 "--arms", "topk_relevance"]) == 0
    before = (out / "curve.csv").read_bytes()

    with pytest.raises(SystemExit, match="matrix"):
        main(["--cache", str(cache_path), "--out", str(out), "--budgets", "256",
              "2048", "--arms", "topk_relevance"])
    assert (out / "curve.csv").read_bytes() == before


def test_a_resume_refuses_a_different_cache_hash(cache_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run(cache_path, out, "--arms", "topk_relevance") == 0
    changed_cache = tmp_path / "changed-cache.csv"
    changed_cache.write_bytes(cache_path.read_bytes() + b"\n")

    with pytest.raises(SystemExit, match="cache"):
        run(changed_cache, out, "--arms", "topk_relevance")


def test_a_resume_refuses_a_different_commit(
    cache_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.run_data_efficiency as runner

    out = tmp_path / "out"
    assert run(cache_path, out, "--arms", "topk_relevance") == 0
    original = runner.snapshot_environment_at_start

    def other_commit() -> dict[str, object]:
        value = original()
        value["git_commit"] = "definitely-another-commit"
        return value

    monkeypatch.setattr(runner, "snapshot_environment_at_start", other_commit)
    with pytest.raises(SystemExit, match="commit"):
        run(cache_path, out, "--arms", "topk_relevance")


def test_a_resume_refuses_a_different_runtime_environment(
    cache_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.run_data_efficiency as runner

    out = tmp_path / "out"
    assert run(cache_path, out, "--arms", "topk_relevance") == 0
    original = runner.snapshot_environment_at_start

    def other_runtime() -> dict[str, object]:
        value = original()
        value["python"] = "incompatible-python"
        return value

    monkeypatch.setattr(runner, "snapshot_environment_at_start", other_runtime)
    with pytest.raises(SystemExit, match="environment"):
        run(cache_path, out, "--arms", "topk_relevance")


def test_a_resume_refuses_a_different_source_fingerprint(
    cache_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.run_data_efficiency as runner

    out = tmp_path / "out"
    assert run(cache_path, out, "--arms", "topk_relevance") == 0
    original = runner._code_hashes

    def other_source(repository: Path) -> dict[str, str]:
        value = original(repository)
        value["source_tree_sha256"] = "changed-source-tree"
        return value

    monkeypatch.setattr(runner, "_code_hashes", other_source)
    with pytest.raises(SystemExit, match="source-code"):
        run(cache_path, out, "--arms", "topk_relevance")


def test_manifest_exists_before_first_cell_and_failure_is_explicit(
    cache_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.run_data_efficiency as runner

    out = tmp_path / "out"

    def fail_after_inspecting_manifest(*_args: object, **_kwargs: object):
        running = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert running["state"] == "running"
        assert running["exit_code"] is None
        assert running["cache"]["sha256"] == digest(cache_path)
        assert running["matrix"]["expected_groups"] == 1
        raise RuntimeError("synthetic cell failure")

    monkeypatch.setattr(runner, "evaluate_cell", fail_after_inspecting_manifest)
    with pytest.raises(RuntimeError, match="synthetic cell failure"):
        run(cache_path, out, "--arms", "topk_relevance")

    failed = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert failed["state"] == "failed"
    assert failed["exit_code"] == 1
    assert failed["failure"]["type"] == "RuntimeError"
    assert "sha256" not in failed, "a failed run must not look final"


def test_a_rerun_of_a_complete_directory_changes_nothing(
    cache_path: Path, tmp_path: Path
) -> None:
    """Idempotence: re-running a finished grid must not append a second copy."""
    out = tmp_path / "out"
    assert run(cache_path, out, *SMOKE) == 0
    before = digest(out / "curve.csv")
    first_manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert run(cache_path, out, *SMOKE) == 0
    assert digest(out / "curve.csv") == before
    resumed = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert resumed["command"] == first_manifest["command"]
    assert len(resumed["resume_history"]) == 1
    assert resumed["resume_history"][0]["command"]["effective_args"] == first_manifest[
        "command"
    ]["effective_args"]
    assert resumed["elapsed_seconds"] >= first_manifest["elapsed_seconds"]


# ---------------------------------------------------------------------------
# The evaluator side: labels, recall and the training subset
# ---------------------------------------------------------------------------


def test_gold_recall_is_the_fraction_of_gold_kept_and_refuses_an_empty_gold_set() -> None:
    """Metric: gold-paragraph recall, not task accuracy - and never 0/0."""
    gold = frozenset({"a", "b"})
    assert gold_recall(gold, ["a", "z"]) == pytest.approx(0.5)
    assert gold_recall(gold, ["a", "b", "z"]) == 1.0
    assert gold_recall(gold, []) == 0.0
    with pytest.raises(ValueError, match="no gold"):
        gold_recall(frozenset(), ["a"])


def test_the_budget_view_labels_line_up_with_the_stacked_matrix(
    cache_path: Path,
) -> None:
    """A row/label misalignment would train every supervised cell on noise."""
    pools = load_pools(cache_path, splits=["train"], limit=4)
    view = BudgetView(pools, ContextBudget(max_tokens=256))
    labels = view.labels()

    assert view.matrix.shape == (sum(len(p.chunk_ids) for p in pools), 10)
    assert labels.shape == (len(view.matrix),)
    expected = [
        int(chunk.chunk_id in cached.gold_chunk_ids)
        for cached, pool in zip(pools, view.pools)
        for chunk in pool
    ]
    assert labels.tolist() == expected
    assert 0 < labels.sum() < len(labels)


def test_the_training_subset_takes_whole_questions_and_nothing_else(
    cache_path: Path,
) -> None:
    """D2: the annotation budget buys questions; a subset must not split a pool."""
    pools = load_pools(cache_path, splits=["train"], limit=6)
    view = BudgetView(pools, ContextBudget(max_tokens=256))
    wanted = [view.question_ids[0], view.question_ids[3]]

    X, y = view.subset(wanted)
    rows_per_question = len(view.pools[0])
    assert X.shape == (2 * rows_per_question, 10)
    assert y.shape == (2 * rows_per_question,)

    start, stop = view.slices[0]
    assert np.array_equal(X[: stop - start], view.matrix[start:stop])
    assert view.subset([])[0].shape == (0, 10)


def test_a_view_at_another_budget_moves_only_the_cost_column(cache_path: Path) -> None:
    """D9: proof that one model per budget is not a formality."""
    pools = load_pools(cache_path, splits=["test"])
    tight = BudgetView(pools, ContextBudget(max_tokens=256)).matrix
    loose = BudgetView(pools, ContextBudget(max_tokens=2048)).matrix
    differing = {
        column for column in range(tight.shape[1])
        if not np.array_equal(tight[:, column], loose[:, column])
    }
    assert differing == {2}  # FEATURE_NAMES[2] is token_cost
