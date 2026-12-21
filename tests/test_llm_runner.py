"""Offline runner contract: synthetic rows, RecordingExecutor, no model/network."""

from __future__ import annotations

import csv
import json
import socket
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from conftest import hotpot_row, make_record
from fuzzy_context.evaluation.protocol import QueryKey
from fuzzy_context.evaluation.splits import DEFAULT_RATIOS, SplitManifest, freeze_manifest
from fuzzy_context.experiments.runtime import sha256_file
from fuzzy_context.llm import cli
from fuzzy_context.llm.checkpoint import BatchJournal, UncertainBatchError, run_lock
from fuzzy_context.llm.executor import CallBudget, CallBudgetExceeded, LocalCausalExecutor, RecordingExecutor
from fuzzy_context.llm.identity import DecodingConfig, RunIdentity
from fuzzy_context.llm.inputs import select_frozen_rows
from fuzzy_context.llm.planning import EvalConfig, check_closed_book, prepare_plan
from fuzzy_context.llm.prompts import ANSWER_WITH_CONTEXT_V1, CLOSED_BOOK_V1
from fuzzy_context.llm.runner import run_evaluation
from fuzzy_context.llm.scorer import SCORER_VERSIONS


@pytest.fixture(autouse=True)
def forbid_model_and_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("runner tests must not load a model or touch the network")
    monkeypatch.setattr(LocalCausalExecutor, "_ensure_loaded", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def bundle():
    records = [make_record(row_id=f"q{i}", split="dev") for i in range(5)]
    manifest = SplitManifest("hotpotqa", "a" * 40, "fixture", DEFAULT_RATIOS,
                             {r.question_id: "dev" for r in records})
    return records, manifest


def executor(cap=20, closed_book=False, cls=RecordingExecutor):
    identity = RunIdentity(
        cli.default_snapshot(), CLOSED_BOOK_V1 if closed_book else ANSWER_WITH_CONTEXT_V1,
        DecodingConfig(), "+".join(SCORER_VERSIONS),
    )
    return cls(identity, budget=CallBudget(cap), answers=("Ernest Rutherford", "UNKNOWN", "wrong"))


def run(bundle, out, model=None, **kwargs):
    records, manifest = bundle
    return run_evaluation(records, split_manifest=manifest,
                          config=kwargs.pop("config", EvalConfig(budgets=(20,), batch_size=2)),
                          executor=model or executor(), out=out, **kwargs)


def csv_rows(out):
    with (out / "results.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_max_calls_is_required_before_any_data_loading(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main([])
    assert error.value.code == 2
    assert "--max-calls" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_max_calls_invalid_cli(value):
    with pytest.raises(SystemExit) as error:
        cli.parser().parse_args(["--max-calls", value])
    assert error.value.code == 2


def test_dry_run_spends_zero_and_writes_exact_plan(bundle, tmp_path):
    model = executor(cap=10)
    result = run(bundle, tmp_path, model, dry_run=True,
                 config=EvalConfig(budgets=(10, 20), batch_size=2))
    assert result["planned_calls"] == 10
    assert result["budget"] == {"limit": 10, "used": 0, "remaining": 10}
    assert model.prompts == []
    assert result["resolved"] == {}
    assert result["identity"] == model.identity.describe()
    assert result["split_manifest"]["digest_sha256"] == bundle[1].digest
    assert "Question:" in (tmp_path / "example_prompt.txt").read_text()
    assert csv_rows(tmp_path) == []
    assert not list((tmp_path / "batches").glob("*.json"))
    for name, digest in result["artifact_sha256"].items():
        assert sha256_file(tmp_path / name) == digest
    assert (tmp_path / "manifest.sha256").read_text().startswith(sha256_file(tmp_path / "manifest.json"))


def test_dry_run_above_cap_is_informative_but_live_refuses(bundle, tmp_path):
    model = executor(cap=1)
    result = run(bundle, tmp_path, model, dry_run=True)
    assert not result["fits_call_budget"]
    with pytest.raises(CallBudgetExceeded, match="requires 5"):
        run(bundle, tmp_path, model)
    assert model.budget.used == 0
    assert not model.prompts


def test_dry_plan_can_be_executed_without_replanning_identity(bundle, tmp_path):
    model = executor(cap=5)
    preview = run(bundle, tmp_path, model, dry_run=True)
    result = run(bundle, tmp_path, model)
    assert preview["run_sha256"] == result["run_sha256"]
    assert result["status"] == "complete"
    assert model.budget.used == 5


@pytest.mark.parametrize("selector", ["topk", "fuzzy", "aggregate"])
def test_selectors_budget_order_metrics_and_gold_isolation(bundle, tmp_path, selector):
    model = executor(cap=10)
    config = EvalConfig(selector=selector, budgets=(20, 50), batch_size=3)
    result = run(bundle, tmp_path, model, config=config)
    rows = csv_rows(tmp_path)
    assert len(rows) == result["planned_calls"] == 10
    assert len({(r["question_id"], r["budget_tokens"]) for r in rows}) == 10
    assert all(int(r["context_tokens"]) <= int(r["budget_tokens"]) for r in rows)
    assert rows[0]["exact_match"] == "True"
    assert rows[1]["refused"] == "True" and rows[1]["exact_match"] == "False"
    assert rows[2]["refused"] == "False" and rows[2]["exact_match"] == "False"
    assert "gold_paragraph_recall" in rows[0]
    records, manifest = bundle
    changed = [replace(r, answer="answer never sent to selector", gold_chunk_ids=frozenset(
        {r.pool[-1].chunk_id})) for r in records]
    original = prepare_plan(records, manifest, config, model.identity)
    alternate = prepare_plan(changed, manifest, config, model.identity)
    assert [t["context"] for t in original["tasks"]] == [t["context"] for t in alternate["tasks"]]
    for task in original["tasks"]:
        record = next(r for r in records if r.question_id == task["question_id"])
        assert task["context"] == "\n\n".join(
            c.text for c in record.pool if c.chunk_id in task["selected_ids"])


def test_complete_resume_never_regenerates_or_rewrites_rows(bundle, tmp_path):
    run(bundle, tmp_path, executor(cap=5))
    before = (tmp_path / "results.csv").stat().st_mtime_ns
    raw_before = {p.name: p.read_bytes() for p in (tmp_path / "batches").glob("*.json")}
    resumed = executor(cap=5)
    result = run(bundle, tmp_path, resumed)
    assert resumed.prompts == []
    assert resumed.budget.used == result["completed_calls"] == 5
    assert (tmp_path / "results.csv").stat().st_mtime_ns == before
    assert raw_before == {p.name: p.read_bytes() for p in (tmp_path / "batches").glob("*.json")}


def test_interruption_between_batches_resumes_next_question(bundle, tmp_path, monkeypatch):
    reserve = BatchJournal.reserve
    def stop_before_next(self, index):
        if index == 1:
            raise KeyboardInterrupt("fixture between batches")
        return reserve(self, index)
    monkeypatch.setattr(BatchJournal, "reserve", stop_before_next)
    first = executor(cap=5)
    with pytest.raises(KeyboardInterrupt):
        run(bundle, tmp_path, first)
    assert first.budget.used == 2
    first_rows = csv_rows(tmp_path)
    first_response = (tmp_path / "batches" / "000000.response.json").read_bytes()
    monkeypatch.setattr(BatchJournal, "reserve", reserve)
    resumed = executor(cap=5)
    result = run(bundle, tmp_path, resumed)
    assert len(resumed.prompts) == 3
    assert resumed.budget.used == 5
    assert csv_rows(tmp_path)[:2] == first_rows
    assert result["budget"]["remaining"] == 0
    assert (tmp_path / "batches" / "000000.response.json").read_bytes() == first_response


def test_raw_checkpoint_recovers_after_export_failure_without_repaying(bundle, tmp_path, monkeypatch):
    from fuzzy_context.llm import runner
    append = runner.append_missing_rows
    def fail_after_raw(path, rows):
        if rows:
            raise OSError("fixture CSV failure")
        return append(path, rows)
    monkeypatch.setattr(runner, "append_missing_rows", fail_after_raw)
    with pytest.raises(OSError, match="CSV failure"):
        run(bundle, tmp_path, executor(cap=5))
    assert (tmp_path / "batches" / "000000.response.json").exists()
    monkeypatch.setattr(runner, "append_missing_rows", append)
    resumed = executor(cap=5)
    run(bundle, tmp_path, resumed)
    assert len(resumed.prompts) == 3
    assert len(csv_rows(tmp_path)) == 5


def test_uncertain_batch_is_reserved_and_never_retried(bundle, tmp_path, monkeypatch):
    complete = BatchJournal.complete
    def interrupted_write(*args):
        raise OSError("fixture lost response write")
    monkeypatch.setattr(BatchJournal, "complete", interrupted_write)
    first = executor(cap=5)
    with pytest.raises(OSError, match="lost response"):
        run(bundle, tmp_path, first)
    assert len(first.prompts) == 2
    monkeypatch.setattr(BatchJournal, "complete", complete)
    resumed = executor(cap=5)
    with pytest.raises(UncertainBatchError, match="Automatic retry refused"):
        run(bundle, tmp_path, resumed)
    assert resumed.prompts == []
    assert resumed.budget.used == 2
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["status"] == "blocked_uncertain_batch"
    assert saved["unresolved_batches"][0]["count"] == 2
    assert csv_rows(tmp_path) == []


def test_torn_csv_tail_resumes_by_appending_missing_bytes(bundle, tmp_path, monkeypatch):
    from fuzzy_context.llm import runner
    append = runner.append_missing_rows
    def partial_export(path, rows):
        append(path, rows)
        if rows:
            path.write_bytes(path.read_bytes()[:-3])
            raise OSError("fixture killed inside CSV row")
    monkeypatch.setattr(runner, "append_missing_rows", partial_export)
    with pytest.raises(OSError, match="inside CSV row"):
        run(bundle, tmp_path, executor(cap=5))
    prefix = (tmp_path / "results.csv").read_bytes()
    monkeypatch.setattr(runner, "append_missing_rows", append)
    resumed = executor(cap=5)
    run(bundle, tmp_path, resumed)
    assert (tmp_path / "results.csv").read_bytes().startswith(prefix)
    assert len(csv_rows(tmp_path)) == 5
    assert len(resumed.prompts) == 3


@pytest.mark.parametrize("field", ["selector", "batch_size", "budgets"])
def test_changed_configuration_cannot_mix_with_checkpoint(bundle, tmp_path, field):
    config = EvalConfig(budgets=(20,), batch_size=2)
    run(bundle, tmp_path, config=config)
    updates = {"selector": "aggregate", "batch_size": 3, "budgets": (30,)}
    model = executor()
    with pytest.raises(ValueError, match="resume identity/input/config mismatch"):
        run(bundle, tmp_path, model, config=replace(config, **{field: updates[field]}))
    assert model.prompts == []


def test_changed_gold_or_model_identity_cannot_mix_with_checkpoint(bundle, tmp_path):
    run(bundle, tmp_path)
    records, manifest = bundle
    changed = [replace(records[0], answer="different answer"), *records[1:]]
    with pytest.raises(ValueError, match="resume identity/input/config mismatch"):
        run((changed, manifest), tmp_path)
    model = executor()
    model._identity = replace(model.identity, decoding=DecodingConfig(max_new_tokens=16))
    with pytest.raises(ValueError, match="resume identity/input/config mismatch"):
        run(bundle, tmp_path, model)


def test_checkpoint_tampering_fails_before_new_call(bundle, tmp_path):
    run(bundle, tmp_path)
    path = tmp_path / "batches" / "000000.response.json"
    saved = json.loads(path.read_text())
    saved["payload"]["generations"][0]["text"] = "tampered"
    path.write_text(json.dumps(saved))
    model = executor()
    with pytest.raises(ValueError, match="checkpoint digest mismatch"):
        run(bundle, tmp_path, model)
    assert not model.prompts


def test_csv_tampering_fails_before_new_call(bundle, tmp_path):
    run(bundle, tmp_path)
    path = tmp_path / "results.csv"
    path.write_text(path.read_text().replace("Ernest Rutherford", "altered"))
    model = executor()
    with pytest.raises(ValueError, match="CSV differs"):
        run(bundle, tmp_path, model)
    assert not model.prompts


@pytest.mark.parametrize("tokens,context", [(1, "paragraph"), (0, "hidden context")])
def test_closed_book_guardrail_rejects_nonempty_context(tokens, context):
    model = executor(closed_book=True)
    with pytest.raises(ValueError, match="closed-book requires"):
        check_closed_book(model.identity, QueryKey("hotpotqa", "a" * 40, "q0"), context, tokens)
    assert model.budget.used == 0


def test_closed_book_routes_through_guardrail_and_calls_once_per_question(bundle, tmp_path, monkeypatch):
    from fuzzy_context.llm import planning
    guard = planning.ClosedBookRecord
    observed = []
    def record_guard(**kwargs):
        observed.append(kwargs)
        return guard(**kwargs)
    monkeypatch.setattr(planning, "ClosedBookRecord", record_guard)
    model = executor(cap=5, closed_book=True)
    result = run(bundle, tmp_path, model,
                 config=EvalConfig(closed_book=True, budgets=(256, 512), batch_size=2))
    rows = csv_rows(tmp_path)
    assert len(rows) == result["planned_calls"] == 5
    assert all(r["context_tokens"] == r["budget_tokens"] == "0" for r in rows)
    assert all(float(r["gold_paragraph_recall"]) == 0 for r in rows)
    assert all(r["context_tokens"] == 0 for r in observed)
    assert sum(r["status"] == "ok" for r in observed) == 5
    assert all("Answer the question from memory." in p for p in model.prompts)
    assert all("Context:" not in p for p in model.prompts)


def test_closed_book_rejects_wrong_prompt_before_call(bundle, tmp_path):
    model = executor()
    with pytest.raises(ValueError, match="runner identity"):
        run(bundle, tmp_path, model, config=EvalConfig(closed_book=True))
    assert not model.prompts


def test_question_missing_from_manifest_is_error_even_after_limit(bundle):
    _, manifest = bundle
    rows = [hotpot_row(row_id="q0"), hotpot_row(row_id="new")]
    with pytest.raises(KeyError, match="not in the frozen manifest"):
        select_frozen_rows(rows, manifest, split="dev", limit=1)


def test_split_filter_uses_assignments_not_row_position(bundle):
    _, manifest = bundle
    manifest = replace(manifest, assignments={"hotpotqa:q0": "train", "hotpotqa:q1": "dev"})
    rows = [hotpot_row(row_id="q0"), hotpot_row(row_id="q1")]
    assert select_frozen_rows(rows, manifest, split="dev", limit=1) == [rows[1]]


@pytest.mark.parametrize("kind", ["absent", "wrong_split", "duplicate", "no_gold", "empty"])
def test_invalid_records_fail_before_spending(bundle, tmp_path, kind):
    records, manifest = bundle
    if kind == "absent":
        manifest = replace(manifest, assignments={records[0].question_id: "dev"})
    elif kind == "wrong_split":
        manifest = replace(manifest, assignments={r.question_id: "train" for r in records})
    elif kind == "duplicate":
        records = [records[0], records[0]]
    elif kind == "no_gold":
        records = [replace(records[0], gold_chunk_ids=frozenset())]
    else:
        records = []
    model = executor()
    with pytest.raises((ValueError, KeyError)):
        run((records, manifest), tmp_path, model)
    assert model.budget.used == 0


class BatchedRecordingExecutor(RecordingExecutor):
    @property
    def resolved(self):
        return {"test_fixture": "RecordingExecutor; no tensors loaded"}

    def generate_batch(self, items, *, batch_size):
        self.batch_lengths = getattr(self, "batch_lengths", []) + [len(items)]
        assert len(items) <= batch_size
        return [self.generate(*item) for item in items]


def test_batch_api_used_and_resolved_observations_saved(bundle, tmp_path):
    model = executor(cap=5, cls=BatchedRecordingExecutor)
    result = run(bundle, tmp_path, model)
    assert model.batch_lengths == [2, 2, 1]
    assert result["resolved"] == model.resolved
    assert [b["calls"] for b in result["batches"]] == [2, 2, 1]
    assert all(b["elapsed_seconds"] >= 0 for b in result["batches"])


def test_os_lock_excludes_concurrent_writer_and_releases(tmp_path):
    with run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="another runner"):
            with run_lock(tmp_path):
                pytest.fail("lock permitted a second writer")
    with run_lock(tmp_path):
        pass


def test_cpu_and_two_gpu_configuration_use_existing_snapshot_factories():
    cpu = cli.configured_snapshot(cli.parser().parse_args(["--max-calls", "1"]))
    gpu = cli.configured_snapshot(cli.parser().parse_args(["--max-calls", "1", "--placement", "auto"]))
    assert cpu.dtype == "float32" and cpu.placement == "cpu"
    assert gpu.dtype == "float16" and gpu.placement == "auto"
    assert gpu.max_memory == {"0": "11GiB", "1": "11GiB"}


def test_model_override_needs_its_own_revision():
    args = cli.parser().parse_args(["--max-calls", "1", "--model-id", "another/model"])
    with pytest.raises(ValueError, match="supplied together"):
        cli.configured_snapshot(args)


def test_cli_dry_run_writes_manifest_with_offline_fixtures(bundle, tmp_path, monkeypatch, capsys):
    records, manifest = bundle
    frozen = freeze_manifest(manifest, tmp_path / "splits.json")
    monkeypatch.setattr(cli, "load_cached_records", lambda *args: (records, {"fixture": True}))
    model = executor(cap=10)
    monkeypatch.setattr(cli, "LocalCausalExecutor", lambda *args, **kwargs: model)
    out = tmp_path / "output"
    assert cli.main(["--dry-run", "--max-calls", "10", "--limit", "5", "--selector", "topk",
                     "--split-manifest", str(frozen), "--out", str(out)]) == 0
    assert "planned_calls=5" in capsys.readouterr().out
    assert model.budget.used == 0
    payload = json.loads((out / "manifest.json").read_text())
    assert payload["provenance"]["split_manifest_sha256"] == sha256_file(frozen)
    assert "scripts/run_llm_eval.py" in payload["provenance"]["source_sha256"]


@pytest.mark.parametrize("cached_revision", ["a" * 40, "b" * 40])
def test_cache_loader_pins_both_revisions_and_refuses_latest_fallback(
    bundle, tmp_path, monkeypatch, cached_revision,
):
    from fuzzy_context.llm.inputs import load_cached_records
    records, manifest = bundle
    observed = {}
    class CachedRows(list):
        cache_files = [{"filename": str(tmp_path / cached_revision / "validation.arrow")}]
        _fingerprint = "fixture-fingerprint"
    def load_dataset(*args, **kwargs):
        observed["dataset"] = kwargs
        return CachedRows(hotpot_row(row_id=f"q{i}") for i in range(5))
    class Tokenizer:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            observed["tokenizer"] = kwargs
            return cls()
        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return text.split()
    fake_datasets, fake_transformers = ModuleType("datasets"), ModuleType("transformers")
    fake_datasets.load_dataset = load_dataset
    fake_transformers.AutoTokenizer = Tokenizer
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    for flag in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(flag, "0")
    snapshot = cli.default_snapshot()
    if cached_revision != manifest.dataset_revision:
        with pytest.raises(ValueError, match="does not confirm the frozen revision"):
            load_cached_records(manifest, snapshot, EvalConfig(), 5)
        assert "tokenizer" not in observed
    else:
        loaded, provenance = load_cached_records(manifest, snapshot, EvalConfig(), 5)
        assert [r.question_id for r in loaded] == [r.question_id for r in records]
        assert observed["dataset"]["revision"] == manifest.dataset_revision
        assert observed["tokenizer"] == {"revision": snapshot.revision, "local_files_only": True}
        assert provenance["n_discarded"] == 0
        import os
        assert all(os.environ[flag] == "1" for flag in
                   ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"))
