"""Executable contracts for the pre-registered item-11 post-processor."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import scripts.analyze_data_efficiency as analysis_module

from fuzzy_context.experiments import CONTROL_BUDGETS, FAMILY_BUDGETS
from fuzzy_context.experiments.data_efficiency import ARMS, N_GRID, SEEDS, cells
from scripts.analyze_data_efficiency import (
    BOOTSTRAP_SEED,
    BootstrapPlan,
    count_greater_equal_sorted,
    holm_adjust,
    main,
    suffix_n_star,
)


CURVE_COLUMNS = (
    "cell_id", "arm", "n", "seed", "budget_tokens", "in_family",
    "question_id", "gold_recall", "selected_tokens", "n_selected",
)
NORMATIVE = (
    "docs/reviews/stats_item11_plano_2026-09-19.md",
    "docs/reviews/stats_item11_adendo_pre_run_2026-09-20.md",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recall(arm: str, n: int | None, question: int) -> float:
    wiggle = 0.01 if question % 2 else 0.0
    if arm == "topk_relevance":
        return 0.50 + wiggle
    if arm == "fuzzy_20rules":
        return 0.55 + wiggle
    if arm == "oracle_ceiling":
        return 1.0
    assert n is not None
    if n == 0:
        return 0.40 + wiggle
    logistic = min(0.52 + 0.00015 * n + wiggle, 0.75 + wiggle)
    return logistic if arm == "logistic_n" else min(logistic + 0.05, 1.0)


def synthetic_run(tmp_path: Path, *, n_questions: int = 4) -> tuple[Path, Path]:
    source = tmp_path / "raw"
    source.mkdir()
    curve = source / "curve.csv"
    plan = cells()
    budgets = (*FAMILY_BUDGETS, *CONTROL_BUDGETS)
    with curve.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        for budget in budgets:
            for cell in plan:
                key = f"{cell.cell_id}:budget={budget}"
                for question in range(n_questions):
                    writer.writerow(
                        {
                            "cell_id": key,
                            "arm": cell.arm,
                            "n": "" if cell.n is None else cell.n,
                            "seed": "" if cell.seed is None else cell.seed,
                            "budget_tokens": budget,
                            "in_family": int(budget in FAMILY_BUDGETS),
                            "question_id": f"q{question}",
                            "gold_recall": _recall(cell.arm, cell.n, question) + (
                                0.001 * (cell.seed - 13) if cell.n is not None and 0 < cell.n < 1488 else 0
                            ),
                            "selected_tokens": min(100, budget),
                            "n_selected": 1,
                        }
                    )

    repository = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True
    ).strip()
    groups = len(plan) * len(budgets)
    oracle = source / "oracle_ceiling.json"
    oracle.write_text('{"synthetic": true}', encoding="utf-8")
    identities = {}
    for budget in budgets:
        for cell in plan:
            entry = {}
            if cell.arm == "gbm_n" and cell.n:
                paragraphs = cell.n * 10
                entry = {
                    "n_training_paragraphs": paragraphs,
                    "labels_consumed_paragraphs": paragraphs,
                    "labels_consumed_questions": cell.n, "sample_seed": cell.seed,
                    "early_stopping_auto_threshold_crossed": paragraphs > 10000,
                    "do_early_stopping_": paragraphs > 10000, "n_iter_": 100,
                    "validation_fraction": 0.1, "sklearn_version": "1.7.0",
                    "hyperparameters": {"early_stopping": "auto", "validation_fraction": 0.1,
                                        "max_iter": 100, "max_depth": 3, "random_state": cell.seed},
                }
            identities[f"{cell.cell_id}:budget={budget}"] = entry
    manifest = {
        "schema_version": 2,
        "state": "completed",
        "exit_code": 0,
        "training_split": "train", "evaluation_split": "test", "refused_split": "dev",
        "n_train_questions": 1488, "n_test_questions": n_questions,
        "arm_identities": identities,
        "environment_at_start": {"git_commit": commit, "git_dirty": False},
        "cache": {"sha256": "a" * 64},
        "code": {"runner_sha256": "b" * 64, "source_tree_sha256": "c" * 64},
        "normative_documents": {
            relative: {"sha256": sha256(repository / relative)}
            for relative in NORMATIVE
        },
        "gold_chunks_census": {
            "train": {"questions": 1488, "by_gold_chunks": {"2": 1488}},
            "test": {"questions": n_questions, "by_gold_chunks": {"2": n_questions}},
        },
        "matrix": {
            "budgets": list(budgets),
            "arms": list(ARMS),
            "seeds": list(SEEDS),
            "n_grid": list(N_GRID),
            "cell_ids": [cell.cell_id for cell in plan],
            "expected_groups": groups,
            "expected_questions_per_group": n_questions,
            "expected_rows": groups * n_questions,
            "limit_test": n_questions,
            "limit_train": None,
            "train_question_set_sha256": analysis_module._question_set_sha256([f"train{i}" for i in range(1488)]),
            "test_question_set_sha256": analysis_module._question_set_sha256([f"q{i}" for i in range(n_questions)]),
        },
        "counts": {
            "expected_groups": groups,
            "actual_groups": groups,
            "expected_questions_per_group": n_questions,
            "expected_rows": groups * n_questions,
            "actual_rows": groups * n_questions,
        },
        "sha256": {"curve.csv": sha256(curve), "oracle_ceiling.json": sha256(oracle)},
    }
    manifest_path = source / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return curve, manifest_path


def analyze(curve: Path, manifest: Path, out: Path, *, b: int = 199) -> int:
    return main(
        [
            "--curve", str(curve),
            "--manifest", str(manifest),
            "--oracle", str(manifest.with_name("oracle_ceiling.json")),
            "--out", str(out),
            "--bootstrap-replicates", str(b),
            "--allow-nonstandard",
        ]
    )


def assert_invalid_generation(
    curve: Path, manifest: Path, out: Path, match: str,
) -> None:
    with pytest.raises(SystemExit, match=match):
        analyze(curve, manifest, out)
    assert {path.name for path in out.iterdir()} == {
        "analysis_manifest.json", "validation_report.json",
    }
    analysis_manifest = json.loads((out / "analysis_manifest.json").read_text())
    report = json.loads((out / "validation_report.json").read_text())
    assert analysis_manifest["state"] == "invalid"
    assert analysis_manifest["exit_code"] == 2
    assert report["valid"] is False


def test_holm_is_canonical_and_n_star_requires_a_complete_suffix() -> None:
    adjusted = holm_adjust([0.03, 0.01, 0.04])
    assert adjusted == pytest.approx([0.06, 0.03, 0.06])

    grid = [10, 25, 50, 100, 250, 500, 1000, 1488]
    assert suffix_n_star(grid, [False, True, False, True, True, True, True, True]) == 100
    assert suffix_n_star(grid, [True] * 8) == 10
    assert suffix_n_star(grid, [False] * 7 + [True]) == 1488
    assert suffix_n_star(grid, [True] * 7 + [False]) is None


def test_one_global_bootstrap_matrix_is_exact_and_vector_order_invariant() -> None:
    plan = BootstrapPlan.build(n_questions=4, replicates=257)
    expected = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, 4, size=(257, 4), endpoint=False
    )
    assert np.array_equal(plan.indices, expected)

    first = np.asarray([0.0, 0.5, 1.0, 0.5])
    second = np.asarray([1.0, 0.0, 0.5, 1.0])
    forward = plan.means([first, second])
    reverse = plan.means([second, first])
    assert np.array_equal(forward[0], reverse[1])
    assert np.array_equal(forward[1], reverse[0])
    assert np.array_equal(forward[0], first[expected].mean(axis=1))
    identical = plan.means([first, first])
    assert np.array_equal(identical[0], identical[1])

    values = np.asarray([-0.2, 0.0, 0.0, 0.1, 0.5])
    for threshold in (-0.3, 0.0, 0.05, 0.5, 0.6):
        assert count_greater_equal_sorted(values, threshold) == int(
            np.count_nonzero(values >= threshold)
        )


def test_small_declared_run_produces_every_required_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    curve, manifest = synthetic_run(tmp_path)
    out = tmp_path / "analysis"
    raw_before = curve.read_bytes()
    manifest_before = manifest.read_bytes()
    build = BootstrapPlan.build.__func__
    build_calls = []

    def tracked_build(cls: type[BootstrapPlan], n_questions: int, replicates: int) -> BootstrapPlan:
        build_calls.append((n_questions, replicates))
        return build(cls, n_questions, replicates)

    monkeypatch.setattr(BootstrapPlan, "build", classmethod(tracked_build))
    assert analyze(curve, manifest, out) == 0
    assert build_calls == [(4, 199)]
    assert curve.read_bytes() == raw_before
    assert manifest.read_bytes() == manifest_before

    expected = {
        "analysis_manifest.json", "hypothesis_tests.csv",
        "table_resultado_completo.csv", "summary.json",
        "n_star_distribution.csv", "validation_report.json",
    }
    assert {path.name for path in out.iterdir()} == expected
    analysis_manifest = json.loads((out / "analysis_manifest.json").read_text())
    assert analysis_manifest["state"] == "completed"
    assert analysis_manifest["schema_version"] == 2
    assert analysis_manifest["execution_mode"] == "nonstandard"
    assert analysis_manifest["postprocessor"]["code_sha256"] == sha256(Path(analysis_module.__file__))
    for name, digest in analysis_manifest["output_sha256"].items():
        assert digest == sha256(out / name)
    for name, digest in analysis_manifest["input_sha256"].items():
        assert digest == sha256(curve.parent / name)
    assert analysis_manifest["inputs"]["oracle"] == str((curve.parent / "oracle_ceiling.json").resolve())
    assert analysis_manifest["bootstrap"] == {"replicates": 199, "seed": 20260919}
    assert set(analysis_manifest["statistical_document_sha256"]) == {
        *NORMATIVE,
        "docs/reviews/stats_item11_adendo_execucao_pre_analise_2026-09-20.md",
    }
    assert set(analysis_manifest["output_sha256"]) == expected - {"analysis_manifest.json"}
    report = json.loads((out / "validation_report.json").read_text())
    assert report["valid"] is True
    assert report["observed"] == {"groups": 308, "questions_per_group": 4, "rows": 1232}


def test_primary_predictions_follow_the_adendum_and_seeds_are_averaged(
    tmp_path: Path,
) -> None:
    curve, manifest = synthetic_run(tmp_path)
    out = tmp_path / "analysis"
    assert analyze(curve, manifest, out) == 0

    summary = json.loads((out / "summary.json").read_text())
    assert summary["P1"]["verdict"] == "confirmed"
    assert summary["P2"]["verdict"] == "confirmed"
    assert summary["P2"]["n_star"] == 10
    assert summary["P3"]["verdict"] == "confirmed"
    assert summary["P4"]["verdict"] == "confirmed"
    assert summary["P5"]["verdict"] == "confirmed"

    with (out / "hypothesis_tests.csv").open(newline="", encoding="utf-8") as handle:
        tests = list(csv.DictReader(handle))
    assert sum(row["prediction"] == "P2" for row in tests) == 8
    assert sum(row["prediction"] == "P3" for row in tests) == 6
    assert sum(row["prediction"] == "P4" for row in tests) == 4
    assert sum(row["prediction"] == "P5" for row in tests) == 3
    assert all(row["estimand"] == "paired_mean_difference" for row in tests)
    p3 = [row for row in tests if row["prediction"] == "P3"]
    assert all(float(row["margin"]) == 0.02 for row in p3)
    assert all(row["simultaneous_bound_method"] == "bonferroni_basic" for row in p3)
    assert all(
        row["simultaneous_bound_method"] == "bonferroni_basic"
        for row in tests if row["prediction"] in {"P2", "P5"}
    )
    p4 = [row for row in tests if row["prediction"] == "P4"]
    assert all(row["p_value_confirm_iut"] for row in p4)
    assert all(row["p_value_refute_raw"] for row in p4)
    assert all(row["p_value_refute_holm"] for row in p4)

    with (out / "table_resultado_completo.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        table = list(csv.DictReader(handle))
    logistic_10 = next(
        row for row in table
        if row["arm"] == "logistic_n" and row["n"] == "10"
        and row["budget_tokens"] == "512"
    )
    assert int(logistic_10["n_seeds_aggregated"]) == 5
    assert float(logistic_10["mean_gold_recall"]) == pytest.approx(0.5265)
    assert float(logistic_10["seed_mean_amplitude"]) == pytest.approx(0.004)
    for prediction in ("P2", "P3", "P4", "P5"):
        evidence = summary[prediction]["evidence"]
        expected_rows = [row for row in tests if row["prediction"] == prediction]
        assert len(evidence) == len(expected_rows)
        for entry, row in zip(evidence, expected_rows):
            assert entry["source_artifact"] == "hypothesis_tests.csv"
            assert entry["estimate"] == float(row["estimate"])
            assert entry["p_value_holm"] == float(row["p_value_holm"])
            assert entry["lower_bound"] == float(row["lower_bound"])
    for row in table:
        assert row["confirmatory_source"] == "hypothesis_tests.csv"
        for bound in json.loads(row["confirmatory_family_bounds"]):
            match = next(item for item in tests if all(str(bound[key]) == item[key]
                         for key in ("prediction", "arm", "n", "budget_tokens")))
            assert bound["lower_bound"] == float(match["lower_bound"])
    for row in tests:
        if row["prediction"] in {"P2", "P5"}:
            assert row["sign_estimand"] == "win_probability_among_discordant_pairs"
            assert row["sign_win_probability"]
        else:
            assert not row["sign_estimand"] and not row["sign_p_value_descriptive"]
        if row["prediction"] == "P4":
            assert float(row["lower_bound_confidence"]) == .95
            assert float(row["upper_bound_confidence"]) == 1 - .05 / 4
            assert row["upper_bound_method"] == "bonferroni_basic"
    assert summary["P2"]["bootstrap_distribution_source"] == "n_star_distribution.csv"

    with (out / "n_star_distribution.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        distribution = list(csv.DictReader(handle))
    assert sum(int(row["count"]) for row in distribution) == 199
    assert sum(float(row["proportion"]) for row in distribution) == pytest.approx(1.0)
    assert [row["n_star"] for row in distribution] == [
        "10", "25", "50", "100", "250", "500", "1000", "1488", "none"
    ]
    assert summary["P2"]["bootstrap_distribution_method"]["is_confidence_interval"] is False


def test_outputs_are_reproducible_for_the_same_seed(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    assert analyze(curve, manifest, first) == 0
    assert analyze(curve, manifest, second) == 0
    for name in (
        "hypothesis_tests.csv", "table_resultado_completo.csv",
        "summary.json", "n_star_distribution.csv", "validation_report.json",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_scientific_outputs_are_invariant_to_curve_row_order(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    original = tmp_path / "original"
    assert analyze(curve, manifest, original) == 0

    rows = list(csv.DictReader(curve.open(newline="", encoding="utf-8")))
    with curve.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows(reversed(rows))
    payload = json.loads(manifest.read_text())
    payload["sha256"]["curve.csv"] = sha256(curve)
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    reordered = tmp_path / "reordered"
    assert analyze(curve, manifest, reordered) == 0
    for name in (
        "hypothesis_tests.csv", "table_resultado_completo.csv",
        "summary.json", "n_star_distribution.csv", "validation_report.json",
    ):
        assert (original / name).read_bytes() == (reordered / name).read_bytes(), name


def test_hash_mismatch_stops_before_any_hypothesis(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    curve.write_text(curve.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    out = tmp_path / "analysis"
    with pytest.raises(SystemExit, match="hash"):
        analyze(curve, manifest, out)

    report = json.loads((out / "validation_report.json").read_text())
    assert report["valid"] is False
    assert not (out / "hypothesis_tests.csv").exists()
    assert not (out / "summary.json").exists()


def test_floor_divergence_invalidates_the_run(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    rows = list(csv.DictReader(curve.open(newline="", encoding="utf-8")))
    target = next(
        row for row in rows
        if row["arm"] == "gbm_n" and row["n"] == "0"
    )
    target["gold_recall"] = "0.9"
    with curve.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    payload = json.loads(manifest.read_text())
    payload["sha256"]["curve.csv"] = sha256(curve)
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    out = tmp_path / "analysis"
    with pytest.raises(SystemExit, match="n=0"):
        analyze(curve, manifest, out)
    report = json.loads((out / "validation_report.json").read_text())
    assert report["valid"] is False


def test_seed_vectors_are_averaged_pointwise_before_question_bootstrap() -> None:
    seed_vectors = [
        np.asarray([index / 4, (4 - index) / 4], dtype=float)
        for index in range(5)
    ]
    groups = {
        analysis_module.GroupIdentity("logistic_n", 10, seed, 512): vector
        for seed, vector in zip(SEEDS, seed_vectors)
    }
    singleton = np.asarray([0.25, 0.75])
    groups[analysis_module.GroupIdentity("logistic_n", 1488, SEEDS[0], 512)] = singleton
    curve = analysis_module.ValidatedCurve(("q0", "q1"), groups, {}, 12)

    aggregate = analysis_module._aggregate(curve)

    assert np.array_equal(
        aggregate[("logistic_n", 10, 512)],
        np.mean(np.stack(seed_vectors), axis=0),
    )
    assert np.array_equal(aggregate[("logistic_n", 1488, 512)], singleton)


def test_primary_tail_uses_ties_plus_one_and_never_returns_zero() -> None:
    errors = np.asarray([-0.5, 0.0, 0.0, 0.5])
    assert analysis_module._upper_p(0.0, 0.0, errors) == pytest.approx(4 / 5)
    assert analysis_module._lower_p(0.0, 0.0, errors) == pytest.approx(4 / 5)
    assert analysis_module._upper_p(1.0, 0.0, errors) == pytest.approx(1 / 5)
    assert analysis_module._lower_p(-1.0, 0.0, errors) == pytest.approx(1 / 5)

    plan = BootstrapPlan.build(n_questions=4, replicates=199)
    rows, _, _ = analysis_module._family_rows(
        "P2",
        [{"arm": "logistic_n", "n": 10, "budget_tokens": 512,
          "contrast": "synthetic"}],
        [np.zeros(4)],
        margin=0.0,
        bootstrap=plan,
        simultaneous_bonferroni=True,
    )
    assert rows[0]["p_value_raw"] == 1.0


def test_family_order_and_identical_contrasts_do_not_change_bootstrap() -> None:
    plan = BootstrapPlan.build(n_questions=7, replicates=257)
    first = np.asarray([0.0, 0.5, -0.5, 0.25, 0.0, 0.5, -0.25])
    second = np.asarray([0.5, 0.0, 0.25, -0.5, 0.5, 0.0, 0.25])
    p2_labels = [
        {"arm": "logistic_n", "n": n, "budget_tokens": 512, "contrast": str(n)}
        for n in (10, 25)
    ]
    p3_labels = [
        {"arm": "logistic_n", "n": 1488, "budget_tokens": budget,
         "contrast": str(budget)}
        for budget in (256, 512)
    ]

    p2_before = analysis_module._family_rows(
        "P2", p2_labels, [first, second], margin=0.0, bootstrap=plan,
        simultaneous_bonferroni=True,
    )
    p3_after = analysis_module._family_rows(
        "P3", p3_labels, [second, first], margin=0.02, bootstrap=plan,
        simultaneous_bonferroni=True,
    )
    p3_before = analysis_module._family_rows(
        "P3", p3_labels, [second, first], margin=0.02, bootstrap=plan,
        simultaneous_bonferroni=True,
    )
    p2_after = analysis_module._family_rows(
        "P2", p2_labels, [first, second], margin=0.0, bootstrap=plan,
        simultaneous_bonferroni=True,
    )
    for before, after in ((p2_before, p2_after), (p3_before, p3_after)):
        assert before[0] == after[0]
        assert np.array_equal(before[1], after[1])
        assert before[2] == after[2]

    identical, boot, _ = analysis_module._family_rows(
        "P2", p2_labels, [first, first.copy()], margin=0.0, bootstrap=plan,
        simultaneous_bonferroni=True,
    )
    assert np.array_equal(boot[0], boot[1])
    for field in ("estimate", "p_value_raw", "p_value_holm", "lower_bound"):
        assert identical[0][field] == identical[1][field]


def test_sparse_sign_discordance_does_not_remove_mean_bootstrap() -> None:
    diff = np.zeros(40)
    diff[0] = 0.5
    rows, boot, _ = analysis_module._family_rows(
        "P2",
        [{"arm": "logistic_n", "n": 10, "budget_tokens": 512,
          "contrast": "synthetic sparse"}],
        [diff],
        margin=0.0,
        bootstrap=BootstrapPlan.build(40, 257),
        simultaneous_bonferroni=True,
    )
    assert boot.shape == (1, 257)
    assert rows[0]["sign_discordant"] == 1
    assert rows[0]["sign_estimand"] == "win_probability_among_discordant_pairs"
    assert isinstance(rows[0]["p_value_raw"], float)
    assert isinstance(rows[0]["lower_bound"], float)


def test_p4_strict_boundary_and_ternary_verdicts() -> None:
    plan = BootstrapPlan.build(8, 199)
    specs = (
        ("topk_relevance", None), ("fuzzy_20rules", None),
        ("logistic_n", 1488), ("gbm_n", 1488),
    )

    def verdict(oracle_value: float, arm_values: list[float]) -> str:
        aggregate = {("oracle_ceiling", None, 512): np.full(8, oracle_value)}
        aggregate.update({
            (arm, n, 512): np.full(8, value)
            for (arm, n), value in zip(specs, arm_values)
        })
        return analysis_module._p4_rows(aggregate, plan)[1]

    assert verdict(analysis_module.P4_MARGIN, [0.0] * 4) == "indeterminate"
    assert verdict(0.25, [0.0] * 4) == "confirmed"
    assert verdict(0.25, [0.20, 0.0, 0.0, 0.0]) == "refuted"


def test_e4_matches_independent_fixed_null_reference_without_nested_bootstrap() -> None:
    base = BootstrapPlan.build(3, 199)

    class CountingPlan:
        def __init__(self, wrapped: BootstrapPlan) -> None:
            self.wrapped = wrapped
            self.indices = wrapped.indices
            self.replicates = wrapped.replicates
            self.calls = 0

        def means(self, vectors: list[np.ndarray]) -> np.ndarray:
            self.calls += 1
            return self.wrapped.means(vectors)

    grid = tuple(analysis_module.POSITIVE_N_GRID)
    only_1488_plan = CountingPlan(base)
    only_1488 = [np.zeros(3) for _ in grid[:-1]] + [np.full(3, 0.25)]
    outcomes, _ = analysis_module.bootstrap_n_star_distribution(
        dict(zip(grid, only_1488)), only_1488_plan
    )
    assert outcomes == [1488] * base.replicates
    assert only_1488_plan.calls == 2

    plan = CountingPlan(base)
    vectors = [
        np.asarray(values, dtype=float)
        for values in (
            (-0.5, 0.0, 0.5), (0.0, -0.5, 0.5),
            (-0.5, 0.5, 0.5), (0.0, 0.0, 0.5),
            (0.5, 0.0, 0.5), (0.5, 0.5, 0.0),
            (0.5, 0.5, 0.5), (0.0, 0.5, 0.5),
        )
    ]
    diffs = dict(zip(grid, vectors))
    observed, metadata = analysis_module.bootstrap_n_star_distribution(diffs, plan)

    boot = np.stack([vector[base.indices].mean(axis=1) for vector in vectors])
    null = np.stack([
        (vector - vector.mean())[base.indices].mean(axis=1) for vector in vectors
    ])
    expected = []
    orders = set()
    for replicate in range(base.replicates):
        p_values = [
            (1 + int(np.count_nonzero(null[row] >= boot[row, replicate])))
            / (base.replicates + 1)
            for row in range(len(grid))
        ]
        order = sorted(range(len(grid)), key=lambda index: (p_values[index], index))
        orders.add(tuple(order))
        adjusted = [0.0] * len(grid)
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, (len(grid) - rank) * p_values[index])
            adjusted[index] = min(running, 1.0)
        rejections = [value <= 0.05 for value in adjusted]
        outcome = next(
            (n for index, n in enumerate(grid) if all(rejections[index:])), None
        )
        expected.append(outcome)

    assert observed == expected
    assert Counter(observed) == Counter({None: 48, 1000: 63, 500: 42, 250: 46})
    assert len(orders) == 10
    assert plan.calls == 2
    assert metadata["nested_bootstrap"] is False


def test_standard_mode_rejects_reduced_bootstrap_before_reading_inputs(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="B=10000"):
        main([
            "--curve", str(tmp_path / "missing.csv"),
            "--manifest", str(tmp_path / "missing.json"),
            "--oracle", str(tmp_path / "missing-oracle.json"),
            "--out", str(tmp_path / "analysis"),
            "--bootstrap-replicates", "199",
        ])


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 999, "schema_version"),
        ("evaluation_split", "dev", "split identities"),
    ],
)
def test_manifest_schema_and_split_gates_fail_before_inference(
    tmp_path: Path, field: str, value: object, message: str,
) -> None:
    curve, manifest = synthetic_run(tmp_path)
    payload = json.loads(manifest.read_text())
    payload[field] = value
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert_invalid_generation(curve, manifest, tmp_path / "analysis", message)


def test_missing_gbm_metadata_fails_before_inference(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    payload = json.loads(manifest.read_text())
    key = next(key for key in payload["arm_identities"] if key.startswith("gbm_n:n=10:"))
    del payload["arm_identities"][key]["n_iter_"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert_invalid_generation(curve, manifest, tmp_path / "analysis", "GBM A1")


def test_oracle_hash_mismatch_fails_before_inference(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    manifest.with_name("oracle_ceiling.json").write_text(
        '{"synthetic": false}', encoding="utf-8"
    )
    assert_invalid_generation(curve, manifest, tmp_path / "analysis", "oracle_ceiling")


def test_missing_curve_is_a_structurally_invalid_generation(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    curve.unlink()
    assert_invalid_generation(
        curve, manifest, tmp_path / "analysis", "structural validation failed"
    )


def test_malformed_matrix_type_is_a_structurally_invalid_generation(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["matrix"]["expected_groups"] = "not-an-integer"
    payload["counts"]["expected_groups"] = "not-an-integer"
    payload["counts"]["actual_groups"] = "not-an-integer"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert_invalid_generation(
        curve, manifest, tmp_path / "analysis", "structural validation failed"
    )


def test_incomplete_group_invalidates_the_analysis(tmp_path: Path) -> None:
    curve, manifest = synthetic_run(tmp_path)
    rows = list(csv.DictReader(curve.open(newline="", encoding="utf-8")))
    with curve.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows[:-1])
    payload = json.loads(manifest.read_text())
    payload["sha256"]["curve.csv"] = sha256(curve)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert_invalid_generation(
        curve, manifest, tmp_path / "analysis", "every declared group/question pair"
    )


def test_output_publication_is_one_shot_fail_closed_and_alias_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    curve, manifest = synthetic_run(tmp_path)
    out = tmp_path / "analysis"
    assert analyze(curve, manifest, out) == 0
    generation = {path.name: path.read_bytes() for path in out.iterdir()}
    with pytest.raises(SystemExit, match="existing nonempty output"):
        analyze(curve, manifest, out)
    assert {path.name: path.read_bytes() for path in out.iterdir()} == generation

    raw_before = curve.read_bytes()
    with pytest.raises(SystemExit, match="alias"):
        analyze(curve, manifest, curve)
    assert curve.read_bytes() == raw_before

    original = analysis_module._atomic_csv
    calls = 0

    def fail_after_first_csv(rows, fieldnames, path):
        nonlocal calls
        calls += 1
        original(rows, fieldnames, path)
        if calls == 1:
            raise RuntimeError("injected serialization failure")

    monkeypatch.setattr(analysis_module, "_atomic_csv", fail_after_first_csv)
    failed = tmp_path / "failed-analysis"
    with pytest.raises(RuntimeError, match="injected serialization failure"):
        analyze(curve, manifest, failed)
    assert {path.name for path in failed.iterdir()} == {
        "analysis_manifest.json", "validation_report.json",
    }
    failure_manifest = json.loads((failed / "analysis_manifest.json").read_text())
    assert failure_manifest["state"] == "failed"
    assert failure_manifest["exit_code"] == 1
