"""Synthetic, offline contract tests for the Item-12 analysis CLI.

The synthetic run is produced end to end through
``scripts/run_item12_reranker.main``'s own injections (fake scorer, fake
snapshot, injected census) so that the runner -> analysis contract is
exercised, not assumed. Every gate-failure test tampers the *manifest* or a
*CSV artefact* after a clean run, never the pure statistics module.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from conftest import ten_feature_record, write_feature_cache
from fuzzy_context.data.cross_encoder_provider import stable_sigmoid
from fuzzy_context.evaluation.splits import SplitManifest, freeze_manifest
from fuzzy_context.experiments.feature_cache import load_pools
from fuzzy_context.experiments.runtime import sha256_file
from scripts.analyze_item12_reranker import main as analyze_main
from scripts.run_item12_reranker import RunCensus
from scripts.run_item12_reranker import main as run_main

REPOSITORY = Path(__file__).resolve().parents[1]


def _gold_titles(index: int) -> tuple[str, str]:
    choices = (
        ("Alpha Particle", "Ernest Rutherford"),
        ("Beta Decay", "Gamma Ray"),
        ("Helium", "Alpha Particle"),
        ("Ernest Rutherford", "Gamma Ray"),
    )
    return choices[index % len(choices)]


@dataclass
class SyntheticRun:
    cache: Path
    cache_manifest: Path
    splits: Path
    snapshot: Path
    hashes: dict[str, str]
    census: RunCensus
    pools: tuple


@pytest.fixture
def synthetic_run(tmp_path: Path) -> SyntheticRun:
    records = []
    for split, count in (("train", 4), ("dev", 2), ("test", 3)):
        records.extend(
            ten_feature_record(
                row_id=f"{split}{index:03d}",
                split=split,
                question=f"who named the alpha particle in {split} example {index}",
                gold_titles=_gold_titles(index),
            )
            for index in range(count)
        )
    cache = write_feature_cache(tmp_path / "cache" / "cache.csv", records)
    cache_manifest = cache.parent / "manifest.json"
    cache_manifest.write_text(
        json.dumps({"sha256": {cache.name: sha256_file(cache)}}), encoding="utf-8"
    )

    assignments = {record.question_id: record.split for record in records}
    split_manifest = SplitManifest(
        dataset_id="hotpotqa",
        dataset_revision="synthetic-item12-analysis",
        salt="item12-analysis-test",
        ratios={"train": 0.2, "dev": 0.3, "test": 0.5},
        assignments=assignments,
    )
    splits = freeze_manifest(split_manifest, tmp_path / "splits.json")

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_bytes(b'{"synthetic": true}\n')
    (snapshot / "model.safetensors").write_bytes(b"synthetic weights")
    hashes = {
        name: sha256_file(snapshot / name)
        for name in ("config.json", "model.safetensors")
    }
    pools = load_pools(cache, splits=["train", "test"])
    census = RunCensus(
        train_questions=4,
        test_questions=3,
        train_pairs=sum(len(pool.chunk_ids) for pool in pools if pool.split == "train"),
        test_pairs=sum(len(pool.chunk_ids) for pool in pools if pool.split == "test"),
    )
    return SyntheticRun(cache, cache_manifest, splits, snapshot, hashes, census, pools)


class FakeScorer:
    def __init__(self, hashes: dict[str, str]) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self._hashes = hashes

    @property
    def identity(self) -> dict[str, object]:
        return {
            "cross_encoder_model_id": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "cross_encoder_model_revision": (
                "233902d25c440f23af6f7d6e94d2946bac0bee0a"
            ),
            "cross_encoder_config_sha256": self._hashes["config.json"],
            "cross_encoder_weights_sha256": self._hashes["model.safetensors"],
            "cross_encoder_batch_size": 32,
            "cross_encoder_max_length": 512,
            "cross_encoder_device": "synthetic-cpu",
            "cross_encoder_dtype": "float32",
        }

    def score_with_logits(
        self, question: str, texts: tuple[str, ...]
    ) -> tuple[list[float], list[float]]:
        self.calls.append((question, tuple(texts)))
        logits = [((sum(text.encode("utf-8")) % 17) - 8) / 4 for text in texts]
        # Bit-exact with the frozen contract: reranker_cache.py checks
        # ``score == stable_sigmoid(logit)`` exactly, not up to tolerance.
        scores = [stable_sigmoid(value) for value in logits]
        return logits, scores


SYNTHETIC_COMMIT = "a" * 40


def _run_environment(commit: str = SYNTHETIC_COMMIT) -> dict[str, object]:
    return {
        "python": "synthetic-python",
        "platform": "synthetic-platform",
        "packages": {"numpy": "synthetic"},
        "git_commit": commit,
        "git_dirty": True,
    }


def _produce_run(bundle: SyntheticRun, out: Path) -> None:
    scorer = FakeScorer(bundle.hashes)
    exit_code = run_main(
        [
            "--cache",
            str(bundle.cache),
            "--cache-manifest",
            str(bundle.cache_manifest),
            "--splits",
            str(bundle.splits),
            "--out",
            str(out),
        ],
        scorer_factory=lambda: scorer,
        repository=REPOSITORY,
        environment_factory=_run_environment,
        snapshot_resolver=lambda _model, _revision: bundle.snapshot,
        runtime_versions_factory=lambda: {
            "torch_version": "synthetic-torch",
            "transformers_version": "synthetic-transformers",
            "torch_num_threads": 1,
        },
        tracked_dirty_checker=lambda _repository: False,
        expected_census=bundle.census,
        expected_model_hashes=bundle.hashes,
    )
    assert exit_code == 0


def _analyze(
    bundle: SyntheticRun,
    run_dir: Path,
    out: Path,
    *,
    tracked_dirty: bool = False,
    bootstrap_replicates: int = 200,
) -> int:
    return analyze_main(
        ["--run", str(run_dir), "--out", str(out)],
        repository=REPOSITORY,
        tracked_dirty_checker=lambda _repository: tracked_dirty,
        expected_census=bundle.census,
        expected_model_hashes=bundle.hashes,
        bootstrap_replicates=bootstrap_replicates,
    )


def _read_manifest(run_dir: Path) -> dict[str, object]:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(run_dir: Path, manifest: dict[str, object]) -> None:
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or ()), list(reader)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _resync_output_hash(run_dir: Path, name: str, artifact_path: Path) -> None:
    manifest = _read_manifest(run_dir)
    manifest["outputs"][name]["sha256"] = sha256_file(artifact_path)
    _write_manifest(run_dir, manifest)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_synthetic_run_publishes_exactly_four_artifacts(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    out = tmp_path / "out"
    _produce_run(synthetic_run, run_dir)

    assert _analyze(synthetic_run, run_dir, out) == 0

    assert sorted(path.name for path in out.iterdir()) == [
        "analysis_manifest.json",
        "hypothesis_tests.csv",
        "summary.json",
        "validation_report.json",
    ]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    for prediction in ("R1", "R2", "R3", "R4", "R5"):
        assert prediction in summary
    _, hypothesis_rows = _read_csv(out / "hypothesis_tests.csv")
    assert len(hypothesis_rows) == 7  # R1, R2, R3, R4x3, R5
    assert {row["prediction"] for row in hypothesis_rows} == {"R1", "R2", "R3", "R4", "R5"}

    validation_report = json.loads((out / "validation_report.json").read_text(encoding="utf-8"))
    assert validation_report["valid"] is True
    assert validation_report["observed"]["test_questions"] == synthetic_run.census.test_questions

    analysis_manifest = json.loads((out / "analysis_manifest.json").read_text(encoding="utf-8"))
    assert analysis_manifest["state"] == "completed"
    for relative in (
        "docs/reviews/stats_item12_plano_pre_run_2026-09-22.md",
        "docs/preregistro/item12_reranker_cross_encoder.md",
        "docs/preregistro/item12_decisoes_implementacao_pre_run_2026-09-22.md",
    ):
        assert relative in analysis_manifest["normative_document_sha256"]
    assert set(analysis_manifest["run_input_sha256"]) == {
        "manifest.json",
        "reranker_scores.csv",
        "curve.csv",
    }


def test_analysis_does_not_mutate_run_inputs(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    out = tmp_path / "out"
    _produce_run(synthetic_run, run_dir)
    before = {
        name: sha256_file(run_dir / name)
        for name in ("manifest.json", "reranker_scores.csv", "curve.csv")
    }
    assert _analyze(synthetic_run, run_dir, out) == 0
    after = {name: sha256_file(run_dir / name) for name in before}
    assert after == before


# ---------------------------------------------------------------------------
# Gate failures
# ---------------------------------------------------------------------------


def test_output_hash_divergence_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["outputs"]["curve.csv"]["sha256"] = "0" * 64
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="curve.csv hash differs"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_status_not_completed_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["status"] = "running"
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="not 'completed'"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_normative_document_hash_divergence_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["normative_documents"][
        "docs/preregistro/item12_reranker_cross_encoder.md"
    ]["sha256"] = "1" * 64
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="normative document hash mismatch"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_code_hash_divergence_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["code"]["pipeline_sha256"] = "2" * 64
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="pipeline code hash differs"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_dev_row_in_scores_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    scores_path = run_dir / "reranker_scores.csv"
    fieldnames, rows = _read_csv(scores_path)
    rows[0]["split"] = "dev"
    _write_csv(scores_path, fieldnames, rows)
    _resync_output_hash(run_dir, "reranker_scores.csv", scores_path)

    with pytest.raises(SystemExit, match="dev row"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_score_not_sigmoid_of_logit_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    scores_path = run_dir / "reranker_scores.csv"
    fieldnames, rows = _read_csv(scores_path)
    rows[0]["cross_encoder_score"] = "0.999999"
    _write_csv(scores_path, fieldnames, rows)
    _resync_output_hash(run_dir, "reranker_scores.csv", scores_path)

    with pytest.raises(SystemExit, match="stable_sigmoid"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_missing_score_row_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    scores_path = run_dir / "reranker_scores.csv"
    fieldnames, rows = _read_csv(scores_path)
    _write_csv(scores_path, fieldnames, rows[1:])
    _resync_output_hash(run_dir, "reranker_scores.csv", scores_path)

    with pytest.raises(SystemExit, match="row count"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_duplicate_score_row_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    scores_path = run_dir / "reranker_scores.csv"
    fieldnames, rows = _read_csv(scores_path)
    _write_csv(scores_path, fieldnames, [*rows, rows[0]])
    _resync_output_hash(run_dir, "reranker_scores.csv", scores_path)

    with pytest.raises(SystemExit, match="duplicate"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_selected_tokens_over_budget_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    curve_path = run_dir / "curve.csv"
    fieldnames, rows = _read_csv(curve_path)
    rows[0]["selected_tokens"] = str(int(rows[0]["budget_tokens"]) + 1)
    _write_csv(curve_path, fieldnames, rows)
    _resync_output_hash(run_dir, "curve.csv", curve_path)

    with pytest.raises(SystemExit, match="exceeds budget"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_oracle_below_an_arm_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    curve_path = run_dir / "curve.csv"
    fieldnames, rows = _read_csv(curve_path)
    oracle_rows = [
        row
        for row in rows
        if row["arm"] == "oracle_ceiling" and row["budget_tokens"] == "512"
    ]
    oracle_rows[0]["gold_recall"] = "0.0"
    _write_csv(curve_path, fieldnames, rows)
    _resync_output_hash(run_dir, "curve.csv", curve_path)

    with pytest.raises(SystemExit, match="oracle_ceiling violated"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_tampered_topk_relevance_fails_single_source_recompute(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    curve_path = run_dir / "curve.csv"
    fieldnames, rows = _read_csv(curve_path)
    target = next(
        row
        for row in rows
        if row["arm"] == "topk_relevance" and row["budget_tokens"] == "512"
    )
    # Keep it a valid probability that still respects the oracle ceiling, so
    # gates 2 and 3 pass and only the single-source recompute gate can catch it.
    target["gold_recall"] = "0.0"
    _write_csv(curve_path, fieldnames, rows)
    _resync_output_hash(run_dir, "curve.csv", curve_path)

    with pytest.raises(SystemExit, match="single-source recomputation mismatch"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_nonempty_out_is_refused(synthetic_run: SyntheticRun, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    out = tmp_path / "out"
    _produce_run(synthetic_run, run_dir)
    out.mkdir()
    (out / "stray.txt").write_text("previous generation", encoding="utf-8")

    with pytest.raises(SystemExit, match="nonempty"):
        _analyze(synthetic_run, run_dir, out)
    assert (out / "stray.txt").exists()


def test_tracked_dirty_worktree_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)

    with pytest.raises(SystemExit, match="tracked working tree is dirty"):
        _analyze(synthetic_run, run_dir, tmp_path / "out", tracked_dirty=True)


# ---------------------------------------------------------------------------
# Point 1: importable as a script even when ``scripts`` resolves to an
# unrelated namespace package (e.g. pywin32's) ahead of the repository's.
# ---------------------------------------------------------------------------


def test_cli_help_runs_as_a_script_from_the_repository_root() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/analyze_item12_reranker.py", "--help"],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--run" in result.stdout


# ---------------------------------------------------------------------------
# Point 3: run commit must be a 40-character hex SHA.
# ---------------------------------------------------------------------------


def test_non_hex_run_commit_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["environment_at_start"]["git_commit"] = "unknown"
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="40-character hex SHA"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_short_hex_run_commit_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["environment_at_start"]["git_commit"] = "abc123"
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="40-character hex SHA"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


# ---------------------------------------------------------------------------
# Point 2: analysis manifest records normalized text hashes and the method.
# ---------------------------------------------------------------------------


def test_analysis_manifest_records_normalized_text_hash_method(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    out = tmp_path / "out"
    _produce_run(synthetic_run, run_dir)

    assert _analyze(synthetic_run, run_dir, out) == 0

    analysis_manifest = json.loads((out / "analysis_manifest.json").read_text(encoding="utf-8"))
    assert analysis_manifest["text_hash_method"] == "sha256_crlf_to_lf"
    from fuzzy_context.experiments.runtime import sha256_file_eol_normalized

    for relative, recorded in analysis_manifest["normative_document_sha256"].items():
        assert recorded == sha256_file_eol_normalized(REPOSITORY / relative)
    assert analysis_manifest["code_sha256"]["analyze_item12_reranker.py"] == (
        sha256_file_eol_normalized(REPOSITORY / "scripts" / "analyze_item12_reranker.py")
    )
    assert analysis_manifest["code_sha256"][
        "src/fuzzy_context/experiments/reranker_analysis.py"
    ] == sha256_file_eol_normalized(
        REPOSITORY / "src" / "fuzzy_context" / "experiments" / "reranker_analysis.py"
    )
    # Untracked run inputs keep the raw byte digest.
    assert analysis_manifest["run_input_sha256"]["curve.csv"] == sha256_file(
        run_dir / "curve.csv"
    )


# ---------------------------------------------------------------------------
# Point 4: descriptive statistics required by the plan/preregistration.
# ---------------------------------------------------------------------------


def test_summary_contains_descriptive_group_means_and_r1_range_diagnostic(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    out = tmp_path / "out"
    _produce_run(synthetic_run, run_dir)

    assert _analyze(synthetic_run, run_dir, out) == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    descriptive = summary["descriptive"]
    assert len(descriptive["mean_recall_by_group"]) == 16
    diagnostic = descriptive["R1_range_diagnostic"]
    assert diagnostic["descriptive_only"] is True
    assert diagnostic["is_a_decision_rule"] is False
    assert diagnostic["expected_range"] == [0.92, 0.97]
    # This descriptive diagnostic never overrides R1's own Holm-based verdict.
    assert summary["R1"]["verdict"] == summary["R1"]["evidence"]["verdict"]


# ---------------------------------------------------------------------------
# Point 5: stricter per-row cache-base agreement in reranker_scores.csv.
# ---------------------------------------------------------------------------


def test_score_row_split_disagreeing_with_cache_base_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    scores_path = run_dir / "reranker_scores.csv"
    fieldnames, rows = _read_csv(scores_path)
    # Flip a train row to say "test" while keeping its (question_id, chunk_id)
    # pair intact, so the cache-base bijection check alone cannot catch it.
    target = next(row for row in rows if row["split"] == "train")
    target["split"] = "test"
    _write_csv(scores_path, fieldnames, rows)
    _resync_output_hash(run_dir, "reranker_scores.csv", scores_path)

    with pytest.raises(SystemExit, match="disagrees with the cache-base split"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_score_row_pool_index_mismatch_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    scores_path = run_dir / "reranker_scores.csv"
    fieldnames, rows = _read_csv(scores_path)
    # Swap the pool_index of two rows belonging to the same question, so the
    # (question_id, chunk_id) bijection is untouched but the positions lie.
    same_question = {}
    for row in rows:
        same_question.setdefault(row["question_id"], []).append(row)
    pair_rows = next(group for group in same_question.values() if len(group) >= 2)
    pair_rows[0]["pool_index"], pair_rows[1]["pool_index"] = (
        pair_rows[1]["pool_index"],
        pair_rows[0]["pool_index"],
    )
    _write_csv(scores_path, fieldnames, rows)
    _resync_output_hash(run_dir, "reranker_scores.csv", scores_path)

    with pytest.raises(SystemExit, match="does not match its position in the cache-base pool"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


# ---------------------------------------------------------------------------
# Point 6: the S5 gate-5 label-isolation failures that were missing coverage.
# ---------------------------------------------------------------------------


def test_nonzero_labels_consumed_hotpotqa_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["arm_identities"]["topk_relevance"]["labels_consumed_hotpotqa"] = 1
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="does not declare zero HotpotQA labels consumed"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")


def test_nonzero_dev_rows_read_is_refused(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"
    _produce_run(synthetic_run, run_dir)
    manifest = _read_manifest(run_dir)
    manifest["dev_rows_read"] = 1
    _write_manifest(run_dir, manifest)

    with pytest.raises(SystemExit, match="declares nonzero dev_rows_read"):
        _analyze(synthetic_run, run_dir, tmp_path / "out")
