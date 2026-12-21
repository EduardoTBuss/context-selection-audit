"""C3: the Item-13 analysis CLI on synthetic run directories (tmp_path only)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fuzzy_context.experiments.runtime import sha256_file, sha256_file_eol_normalized
from fuzzy_context.experiments.transfer_analysis import HYPOTHESIS_FIELDS
from item13_synthetic import (
    REPOSITORY,
    SMALL_B,
    SMALL_FLOOR,
    base_design,
    census_payload,
    item12_summary,
    resync_output_hash,
    write_run,
)
from scripts.analyze_item13_transfer import CODE_FILES, main as analyze_main

OUTPUTS = ["analysis_manifest.json", "hypothesis_tests.csv", "summary.json", "validation_report.json"]


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return write_run(tmp_path / "run", base_design(), with_hops=True)


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    return item12_summary(tmp_path / "item12" / "summary.json")


def analyze(run: Path, out: Path, reference: Path, *, dirty: bool = False, floor: int = SMALL_FLOOR) -> int:
    return analyze_main(
        ["--run", str(run), "--out", str(out), "--item12-summary", str(reference)],
        repository=REPOSITORY,
        tracked_dirty_checker=lambda _repository: dirty,
        bootstrap_replicates=SMALL_B,
        min_eval_questions=floor,
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def edit_manifest(run: Path, edit) -> None:
    manifest = read_json(run / "manifest.json")
    edit(manifest)
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_completed_run_publishes_exactly_four_artifacts(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert analyze(run_dir, out, reference) == 0
    assert sorted(path.name for path in out.iterdir()) == OUTPUTS
    summary = read_json(out / "summary.json")
    assert summary["status"] == "completed"
    assert summary["exploratory"]["hops_stratification"]["available"] is True
    assert summary["exploratory"]["TX1"]["hotpotqa"]["gain_at_512"] == pytest.approx(0.05)
    with (out / "hypothesis_tests.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == HYPOTHESIS_FIELDS
        assert [row["prediction"] for row in reader] == [
            "T2-R1", "T3", "T4", "T4", "T4", "T5", "T2-part-R3",
        ]
    report = read_json(out / "validation_report.json")
    assert report["valid"] is True and report["provenance_checks"]


def test_analysis_manifest_hashes_normative_documents_and_code(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert analyze(run_dir, out, reference) == 0
    manifest = read_json(out / "analysis_manifest.json")
    assert manifest["analysis_status"] == "completed"
    assert manifest["text_hash_method"] == "sha256_crlf_to_lf"
    assert manifest["normative_document_sha256"] == {
        relative: sha256_file_eol_normalized(REPOSITORY / relative)
        for relative in (
            "docs/preregistro/item13_transferencia_musique.md",
            "docs/reviews/stats_item13_plano_pre_run_2026-09-23.md",
        )
    }
    assert set(manifest["code_sha256"]) == set(CODE_FILES)
    assert manifest["code_sha256"]["scripts/analyze_item13_transfer.py"] == sha256_file_eol_normalized(
        REPOSITORY / "scripts" / "analyze_item13_transfer.py"
    )
    assert manifest["run_input_sha256"]["curve.csv"] == sha256_file(run_dir / "curve.csv")
    assert set(manifest["run_input_sha256"]) == {
        "manifest.json", "curve.csv", "activation_census.json", "question_hops.csv",
    }
    assert manifest["item12_summary_sha256"] == sha256_file(reference)
    assert manifest["bootstrap"] == {"replicates": SMALL_B, "confirmatory_seed": 20260923, "exploratory_seed": 20260924}


def test_summary_is_byte_identical_across_generations(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    assert analyze(run_dir, tmp_path / "gen1", reference) == 0
    assert analyze(run_dir, tmp_path / "gen2", reference) == 0
    for name in ("summary.json", "hypothesis_tests.csv"):
        assert (tmp_path / "gen1" / name).read_bytes() == (tmp_path / "gen2" / name).read_bytes()


def test_inputs_are_never_mutated(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    before = {path.name: sha256_file(path) for path in run_dir.iterdir()}
    assert analyze(run_dir, tmp_path / "out", reference) == 0
    assert {path.name: sha256_file(path) for path in run_dir.iterdir()} == before


def test_nonempty_out_is_refused(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "stray.txt").write_text("previous generation", encoding="utf-8")
    with pytest.raises(SystemExit, match="nonempty"):
        analyze(run_dir, out, reference)
    assert sorted(path.name for path in out.iterdir()) == ["stray.txt"]


def test_empty_existing_out_is_accepted(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    assert analyze(run_dir, out, reference) == 0


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda m: m["outputs"]["curve.csv"].__setitem__("sha256", "0" * 64), "curve.csv hash differs"),
        (lambda m: m["outputs"]["activation_census.json"].__setitem__("sha256", "0" * 64), "activation_census.json hash differs"),
        (lambda m: m["outputs"]["question_hops.csv"].__setitem__("sha256", "0" * 64), "question_hops.csv hash differs"),
        (lambda m: m.__setitem__("status", "running"), "not 'completed'"),
        (lambda m: m.__setitem__("evaluation_split", "dev"), "evaluation_split"),
        (lambda m: m.__setitem__("n_questions", True), "positive integer"),
        (lambda m: m.pop("theorem_dead_set"), "lacks required keys"),
        (lambda m: m.__setitem__("theorem_dead_set", ["R01", "R01"]), "unique rule ids"),
        (lambda m: m["environment_at_start"].__setitem__("git_commit", "abc123"), "40-character hex SHA"),
        (
            lambda m: m["normative_documents"]["docs/reviews/stats_item13_plano_pre_run_2026-09-23.md"].__setitem__("sha256", "1" * 64),
            "normative document hash mismatch",
        ),
    ],
)
def test_provenance_failures_refuse_and_publish_nothing(
    run_dir: Path, reference: Path, tmp_path: Path, edit, message: str
) -> None:
    edit_manifest(run_dir, edit)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=message):
        analyze(run_dir, out, reference)
    assert not out.exists()
    assert not any(path.name.startswith(".out.staging-") for path in tmp_path.iterdir())


def test_dirty_tree_is_refused(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="tracked working tree is dirty"):
        analyze(run_dir, tmp_path / "out", reference, dirty=True)


def test_missing_or_inconsistent_item12_summary_is_refused(run_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="missing Item-12 summary.json"):
        analyze(run_dir, tmp_path / "out", tmp_path / "absent.json")
    broken = tmp_path / "broken.json"
    broken.write_text(
        json.dumps({"R1": {"evidence": {"estimate": 0.5}},
                    "descriptive": {"mean_recall_by_group": {"topk_relevance@512": 0.1, "reranker_topk@512": 0.2}}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="inconsistent"):
        analyze(run_dir, tmp_path / "out", broken)


def test_invalid_run_is_published_with_status_and_nonzero_exit(reference: Path, tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", base_design(), census=census_payload(fire={("product", 512, "R04"): 3}))
    out = tmp_path / "out"
    assert analyze(run, out, reference) == 1
    summary = read_json(out / "summary.json")
    assert summary["status"] == "invalid" and summary["hypotheses_computed"] is False
    assert summary["gates"]["T6"]["theorem_dead_set_zero_everywhere"] is False
    assert read_json(out / "analysis_manifest.json")["analysis_status"] == "invalid"
    assert (out / "hypothesis_tests.csv").read_text(encoding="utf-8").splitlines() == [",".join(HYPOTHESIS_FIELDS)]


def test_budget_overflow_in_curve_is_published_as_invalid(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    curve = run_dir / "curve.csv"
    with curve.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames, rows = reader.fieldnames, list(reader)
    rows[0]["selected_tokens"] = str(int(rows[0]["budget_tokens"]) + 1)
    with curve.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    resync_output_hash(run_dir, "curve.csv")
    out = tmp_path / "out"
    assert analyze(run_dir, out, reference) == 1
    summary = read_json(out / "summary.json")
    assert summary["status"] == "invalid"
    assert "exceeds budget" in summary["failure_reasons"][0]


def test_below_floor_is_published_as_stopped(run_dir: Path, reference: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert analyze(run_dir, out, reference, floor=1800) == 1
    summary = read_json(out / "summary.json")
    assert summary["status"] == "stopped_below_floor"
    assert summary["hypotheses_computed"] is False
    assert read_json(out / "analysis_manifest.json")["min_eval_questions"] == 1800


def test_run_without_hops_declares_the_omission(reference: Path, tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", base_design(), with_hops=False)
    out = tmp_path / "out"
    assert analyze(run, out, reference) == 0
    assert read_json(out / "summary.json")["exploratory"]["hops_stratification"]["available"] is False


def test_cli_help_runs_as_a_script_from_the_repository_root() -> None:
    environment = {**os.environ, "PYTHONPATH": str(REPOSITORY / "src")}
    result = subprocess.run(
        [sys.executable, "scripts/analyze_item13_transfer.py", "--help"],
        cwd=REPOSITORY, capture_output=True, text=True, env=environment,
    )
    assert result.returncode == 0, result.stderr
    assert "--item12-summary" in result.stdout
