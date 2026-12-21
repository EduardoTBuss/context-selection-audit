"""Synthetic, offline contract tests for the Item-12 production runner."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

import scripts.run_item12_reranker as runner
from conftest import ten_feature_record, write_feature_cache
from fuzzy_context.data.cross_encoder_provider import stable_sigmoid
from fuzzy_context.evaluation.splits import SplitManifest, freeze_manifest
from fuzzy_context.experiments.feature_cache import load_pools
from fuzzy_context.experiments.reranker import (
    ARMS,
    NORMATIVE_DOCUMENTS,
    ORACLE_ARM,
    RERANKER_ARM,
    groups,
)
from fuzzy_context.experiments.runtime import sha256_file, sha256_file_eol_normalized
from scripts.run_item12_reranker import (
    RunCensus,
    _code_hashes,
    _evaluate_group,
    _git_head,
    _load_and_validate_pools,
    _normative_hashes,
    _runtime_versions,
    _tracked_dirty,
    main,
)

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
        dataset_revision="synthetic-item12",
        salt="item12-test",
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
        # The checkpoint demands score == stable_sigmoid(logit) bit-exactly, as the
        # real provider guarantees; the fake must honour the same contract.
        scores = [stable_sigmoid(value) for value in logits]
        return logits, scores


SYNTHETIC_COMMIT = "c" * 40


def _environment(commit: str = SYNTHETIC_COMMIT) -> dict[str, object]:
    return {
        "python": "synthetic-python",
        "platform": "synthetic-platform",
        "packages": {"numpy": "synthetic"},
        "git_commit": commit,
        "git_dirty": True,  # untracked state is allowed; tracked state is separate.
    }


def _run(
    bundle: SyntheticRun,
    out: Path,
    scorer: FakeScorer,
    *,
    fault_hook=None,
    tracked_dirty=False,
    environment_factory=_environment,
    head_commit=SYNTHETIC_COMMIT,
) -> int:
    return main(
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
        environment_factory=environment_factory,
        snapshot_resolver=lambda _model, _revision: bundle.snapshot,
        runtime_versions_factory=lambda: {
            "torch_version": "synthetic-torch",
            "transformers_version": "synthetic-transformers",
            "torch_num_threads": 1,
        },
        tracked_dirty_checker=lambda _repository: tracked_dirty,
        expected_census=bundle.census,
        expected_model_hashes=bundle.hashes,
        fault_hook=fault_hook,
        head_commit_resolver=lambda _repository: head_commit,
    )


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_complete_synthetic_run_writes_exact_artifacts_and_hashes(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    scorer = FakeScorer(synthetic_run.hashes)
    assert _run(synthetic_run, out, scorer) == 0

    assert sorted(path.name for path in out.iterdir()) == [
        "curve.csv",
        "manifest.json",
        "reranker_scores.csv",
    ]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    scores = _csv_rows(out / "reranker_scores.csv")
    curve = _csv_rows(out / "curve.csv")
    assert manifest["status"] == "completed"
    assert len(scores) == synthetic_run.census.score_rows
    assert len(curve) == synthetic_run.census.curve_rows
    assert manifest["counts"]["score_rows_actual"] == len(scores)
    assert manifest["counts"]["curve_rows_actual"] == len(curve)
    assert manifest["outputs"]["reranker_scores.csv"]["sha256"] == sha256_file(
        out / "reranker_scores.csv"
    )
    assert manifest["outputs"]["curve.csv"]["sha256"] == sha256_file(
        out / "curve.csv"
    )
    assert set(manifest["gbm_fits"]) == {"256", "512", "1024", "2048"}
    assert manifest["dev_rows_read"] == 0


def test_dev_never_reaches_scorer_and_provider_gets_only_question_and_texts(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    scorer = FakeScorer(synthetic_run.hashes)
    _run(synthetic_run, tmp_path / "out", scorer)
    expected = [
        (pool.question, pool.texts)
        for pool in synthetic_run.pools
        if pool.split in {"train", "test"}
    ]
    assert scorer.calls == expected
    dev_questions = {
        pool.question for pool in load_pools(synthetic_run.cache, splits=["dev"])
    }
    assert dev_questions.isdisjoint(question for question, _texts in scorer.calls)
    assert {row["split"] for row in _csv_rows(tmp_path / "out" / "reranker_scores.csv")} == {
        "train",
        "test",
    }


class RaiseOnce:
    def __init__(self, event: str) -> None:
        self.event = event
        self.raised = False

    def __call__(self, event: str, _key: str | None) -> None:
        if event == self.event and not self.raised:
            self.raised = True
            raise RuntimeError(f"synthetic crash at {event}")


@pytest.mark.parametrize("event", ["after_score_question", "after_curve_group"])
def test_crash_resume_is_byte_identical_without_duplicates(
    synthetic_run: SyntheticRun, tmp_path: Path, event: str
) -> None:
    clean = tmp_path / "clean"
    resumed = tmp_path / "resumed"
    _run(synthetic_run, clean, FakeScorer(synthetic_run.hashes))

    with pytest.raises(RuntimeError, match="synthetic crash"):
        _run(
            synthetic_run,
            resumed,
            FakeScorer(synthetic_run.hashes),
            fault_hook=RaiseOnce(event),
        )
    assert json.loads((resumed / "manifest.json").read_text(encoding="utf-8"))[
        "status"
    ] == "failed"
    _run(synthetic_run, resumed, FakeScorer(synthetic_run.hashes))

    assert (resumed / "reranker_scores.csv").read_bytes() == (
        clean / "reranker_scores.csv"
    ).read_bytes()
    assert (resumed / "curve.csv").read_bytes() == (clean / "curve.csv").read_bytes()
    assert len(_csv_rows(resumed / "reranker_scores.csv")) == synthetic_run.census.score_rows
    assert len(_csv_rows(resumed / "curve.csv")) == synthetic_run.census.curve_rows


@pytest.mark.parametrize(
    ("case", "path", "replacement"),
    [
        ("commit", ("environment_at_start", "git_commit"), "other-commit"),
        ("code", ("code", "pipeline_sha256"), "0" * 64),
        ("cache", ("cache", "sha256"), "1" * 64),
        ("cache manifest", ("cache", "manifest", "sha256"), "2" * 64),
        ("split", ("splits", "sha256"), "3" * 64),
        (
            "normative",
            (
                "normative_documents",
                "docs/preregistro/item12_reranker_cross_encoder.md",
                "sha256",
            ),
            "4" * 64,
        ),
        (
            "model revision",
            ("model", "cross_encoder_model_revision"),
            "different-revision",
        ),
        ("schema", ("schemas", "curve.csv"), ["wrong"]),
        ("batch", ("matrix", "cross_encoder_batch_size"), 31),
        ("matrix", ("matrix", "arms"), ["wrong"]),
    ],
)
def test_resume_refuses_every_frozen_identity_divergence(
    synthetic_run: SyntheticRun,
    tmp_path: Path,
    case: str,
    path: tuple[str, ...],
    replacement,
) -> None:
    out = tmp_path / f"resume_{case.replace(' ', '_')}"
    with pytest.raises(RuntimeError, match="after_manifest"):
        _run(
            synthetic_run,
            out,
            FakeScorer(synthetic_run.hashes),
            fault_hook=RaiseOnce("after_manifest"),
        )
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cursor = manifest
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = replacement
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    scorer = FakeScorer(synthetic_run.hashes)
    with pytest.raises(SystemExit, match="refusing resume"):
        _run(synthetic_run, out, scorer)
    assert scorer.calls == []


def test_missing_reranker_pair_is_an_error_without_fallback(
    synthetic_run: SyntheticRun,
) -> None:
    test_pool = next(pool for pool in synthetic_run.pools if pool.split == "test")
    scores = {chunk_id: 0.5 for chunk_id in test_pool.chunk_ids[:-1]}
    group = next(group for group in groups() if group.arm == RERANKER_ARM)
    with pytest.raises(ValueError, match="not bijective"):
        _evaluate_group(group, [test_pool], {test_pool.question_id: scores})


def test_weight_hash_divergence_aborts_before_first_inference(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    (synthetic_run.snapshot / "model.safetensors").write_bytes(b"changed weights")
    scorer = FakeScorer(synthetic_run.hashes)
    with pytest.raises(ValueError, match="hash mismatch"):
        _run(synthetic_run, tmp_path / "out", scorer)
    assert scorer.calls == []
    assert not (tmp_path / "out" / "reranker_scores.csv").exists()


def test_curve_enforces_budget_and_oracle_dominance(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    _run(synthetic_run, out, FakeScorer(synthetic_run.hashes))
    rows = _csv_rows(out / "curve.csv")
    by_question: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        assert int(row["selected_tokens"]) <= int(row["budget_tokens"])
        key = (row["budget_tokens"], row["question_id"])
        by_question.setdefault(key, {})[row["arm"]] = float(row["gold_recall"])
    for values in by_question.values():
        assert set(values) == set(ARMS)
        assert values[ORACLE_ARM] >= max(values.values())


def test_tracked_dirty_refuses_but_untracked_state_does_not(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    dirty_scorer = FakeScorer(synthetic_run.hashes)
    with pytest.raises(SystemExit, match="tracked working tree is dirty"):
        _run(
            synthetic_run,
            tmp_path / "dirty",
            dirty_scorer,
            tracked_dirty=True,
        )
    assert dirty_scorer.calls == []

    # _environment deliberately reports generic git_dirty=True, representing
    # untracked files; the dedicated tracked gate is false, so the run proceeds.
    assert _run(
        synthetic_run,
        tmp_path / "untracked",
        FakeScorer(synthetic_run.hashes),
        tracked_dirty=False,
    ) == 0


def test_completed_output_is_refused_without_overwrite(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    _run(synthetic_run, out, FakeScorer(synthetic_run.hashes))
    before = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in ("manifest.json", "reranker_scores.csv", "curve.csv")
    }
    scorer = FakeScorer(synthetic_run.hashes)
    with pytest.raises(SystemExit, match="completed"):
        _run(synthetic_run, out, scorer)
    after = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in before
    }
    assert after == before
    assert scorer.calls == []


# --- Provenance: hashes reproducible from the commit, gate, commit, model ----


def _pipeline_tree(root: Path) -> Path:
    """Minimal repository layout that the code/normative hashers accept."""
    files = [
        *runner.SCRIPT_CODE_PATHS,
        "src/fuzzy_context/__init__.py",
        "src/fuzzy_context/features/primitives.py",
        *NORMATIVE_DOCUMENTS,
    ]
    for relative in files:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"# {relative}\nvalue = 1\n".encode("utf-8"))
    return root


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _git_repository(root: Path) -> Path:
    _pipeline_tree(root)
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return root


def test_text_hashes_do_not_depend_on_checkout_line_endings(tmp_path: Path) -> None:
    root = _pipeline_tree(tmp_path / "repo")
    code_lf = _code_hashes(root)
    documents_lf = _normative_hashes(root)
    for relative in ("src/fuzzy_context/features/primitives.py", NORMATIVE_DOCUMENTS[0]):
        path = root / relative
        raw_lf = sha256_file(path)
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        assert sha256_file(path) != raw_lf  # the bytes really changed
    assert _code_hashes(root) == code_lf
    assert _normative_hashes(root) == documents_lf


def test_split_hash_does_not_depend_on_line_endings(synthetic_run: SyntheticRun) -> None:
    text = synthetic_run.splits.read_bytes().replace(b"\r\n", b"\n")
    digests = []
    for payload in (text, text.replace(b"\n", b"\r\n")):
        synthetic_run.splits.write_bytes(payload)
        _train, _test, info = _load_and_validate_pools(
            synthetic_run.cache, synthetic_run.splits, synthetic_run.census
        )
        digests.append(info["sha256"])
    assert digests[0] == digests[1] == sha256_file_eol_normalized(synthetic_run.splits)


def test_manifest_declares_text_hash_method_and_batching(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert _run(synthetic_run, out, FakeScorer(synthetic_run.hashes)) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["text_hash_method"] == "sha256_crlf_to_lf"
    assert manifest["matrix"]["cross_encoder_batching"] == "per_question_pool"
    assert manifest["splits"]["sha256"] == sha256_file_eol_normalized(synthetic_run.splits)


def test_code_fingerprint_covers_the_whole_source_tree(tmp_path: Path) -> None:
    files = _code_hashes(REPOSITORY)["files"]
    source = {
        path.relative_to(REPOSITORY).as_posix()
        for path in (REPOSITORY / "src" / "fuzzy_context").rglob("*.py")
        if "__pycache__" not in path.parts
    }
    assert set(files) == source | {
        "scripts/run_item12_reranker.py",
        "scripts/run_data_efficiency.py",
    }
    for relative in (
        "src/fuzzy_context/features/primitives.py",
        "src/fuzzy_context/experiments/confound_grid.py",
        "src/fuzzy_context/features/registry.py",
        "src/fuzzy_context/evaluation/splits.py",
        "src/fuzzy_context/data/hotpotqa.py",
    ):
        assert relative in files
    assert "scripts/analyze_item12_reranker.py" not in files
    assert not any("__pycache__" in relative for relative in files)

    root = _pipeline_tree(tmp_path / "repo")
    before = _code_hashes(root)["pipeline_sha256"]
    new_module = root / "src" / "fuzzy_context" / "experiments" / "confound_grid.py"
    new_module.parent.mkdir(parents=True)
    new_module.write_text("FAMILY_BUDGETS = (256,)\n", encoding="utf-8")
    assert _code_hashes(root)["pipeline_sha256"] != before


def test_real_gate_refuses_untracked_pipeline_files(tmp_path: Path) -> None:
    root = _git_repository(tmp_path / "repo")
    assert _tracked_dirty(root) is False

    # Untracked file outside the pipeline: allowed.
    (root / "notes.txt").write_text("scratch\n", encoding="utf-8")
    assert _tracked_dirty(root) is False

    # Untracked pipeline module: refused, naming it.
    stray = root / "src" / "fuzzy_context" / "stray.py"
    stray.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="src/fuzzy_context/stray.py"):
        _tracked_dirty(root)
    # Only staged, not committed: tracked, but the tracked state is dirty.
    _git(root, "add", "src/fuzzy_context/stray.py")
    assert _tracked_dirty(root) is True
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "stray")
    assert _tracked_dirty(root) is False

    # Untracked normative document: refused, naming it.
    document = root / NORMATIVE_DOCUMENTS[1]
    _git(root, "rm", "-q", "--cached", NORMATIVE_DOCUMENTS[1])
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "untrack")
    assert document.is_file()
    with pytest.raises(SystemExit, match="not tracked by git"):
        _tracked_dirty(root)


def test_git_head_uses_the_repository_not_the_process_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _git_repository(tmp_path / "repo")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert _git_head(root) == _git(root, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("recorded", "head", "message"),
    [
        ("unknown", "c" * 40, "not a 40-hex SHA"),
        ("C" * 40, "C" * 40, "not a 40-hex SHA"),
        ("a" * 40, "b" * 40, "differs from HEAD"),
    ],
)
def test_run_refuses_unverifiable_or_foreign_commit(
    synthetic_run: SyntheticRun, tmp_path: Path, recorded: str, head: str, message: str
) -> None:
    scorer = FakeScorer(synthetic_run.hashes)
    with pytest.raises(SystemExit, match=message):
        _run(
            synthetic_run,
            tmp_path / "out",
            scorer,
            environment_factory=lambda: _environment(recorded),
            head_commit=head,
        )
    assert scorer.calls == []
    assert not (tmp_path / "out").exists()


def test_verified_commit_is_recorded(synthetic_run: SyntheticRun, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run(synthetic_run, out, FakeScorer(synthetic_run.hashes)) == 0
    environment = json.loads((out / "manifest.json").read_text(encoding="utf-8"))[
        "environment_at_start"
    ]
    assert environment["git_commit"] == SYNTHETIC_COMMIT
    assert environment["git_commit_verified_against_head"] is True


def test_default_environment_is_always_checked_against_head(
    synthetic_run: SyntheticRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The CLI path injects nothing: the real snapshot must be verified.
    monkeypatch.setattr(runner, "_git_head", lambda _repository: "f" * 40)
    scorer = FakeScorer(synthetic_run.hashes)
    with pytest.raises(SystemExit, match="refusing Item-12: recorded git_commit"):
        main(
            ["--cache", str(synthetic_run.cache), "--out", str(tmp_path / "out")],
            scorer_factory=lambda: scorer,
            repository=REPOSITORY,
            tracked_dirty_checker=lambda _repository: False,
        )
    assert scorer.calls == []


def test_tokenizer_files_and_class_are_recorded(
    synthetic_run: SyntheticRun, tmp_path: Path
) -> None:
    (synthetic_run.snapshot / "tokenizer.json").write_bytes(b'{"tok": 1}')
    (synthetic_run.snapshot / "vocab.txt").write_bytes(b"[PAD]\n[UNK]\n")

    class SyntheticTokenizer:
        pass

    scorer = FakeScorer(synthetic_run.hashes)
    scorer._tokenizer = SyntheticTokenizer()
    out = tmp_path / "out"
    assert _run(synthetic_run, out, scorer) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["tokenizer_file_sha256"] == {
        "tokenizer.json": sha256_file(synthetic_run.snapshot / "tokenizer.json"),
        "vocab.txt": sha256_file(synthetic_run.snapshot / "vocab.txt"),
        "special_tokens_map.json": None,  # absent from the snapshot
    }
    assert manifest["cross_encoder_tokenizer_class"].endswith("SyntheticTokenizer")

    bare = tmp_path / "bare"
    assert _run(synthetic_run, bare, FakeScorer(synthetic_run.hashes)) == 0
    assert "cross_encoder_tokenizer_class" not in json.loads(
        (bare / "manifest.json").read_text(encoding="utf-8")
    )


def test_runtime_versions_include_tokenizer_hub_and_sklearn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Fake torch/transformers: the real ones would not fit this machine's memory.
    torch = types.SimpleNamespace(__version__="t", get_num_threads=lambda: 3)
    transformers = types.SimpleNamespace(__version__="x")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    versions = _runtime_versions()
    assert versions["torch_version"] == "t"
    for key in ("tokenizers_version", "huggingface_hub_version", "scikit_learn_version"):
        assert key in versions
    assert versions["scikit_learn_version"]  # the GBM depends on it; must be installed
