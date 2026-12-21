"""Offline synthetic contracts for the Item-13 runner and its analysis handoff."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from fuzzy_context.data.cross_encoder_provider import stable_sigmoid
from fuzzy_context.data.musique_source import MUSIQUE_EVAL_FILENAME, eval_file_sha256
from fuzzy_context.evaluation.musique_eval import build_eval_manifest, freeze_eval_manifest
from fuzzy_context.experiments.feature_cache import load_pools
from fuzzy_context.experiments.reranker_cache import CurveCheckpoint, ScoreCheckpoint
from fuzzy_context.experiments.reranker import SCORE_COLUMNS
from fuzzy_context.experiments.runtime import sha256_file
from fuzzy_context.experiments.transfer_contract import (
    CURVE_COLUMNS, RULE_IDS, THEOREM_DEAD_RULES, expected_curve_rows,
    parse_activation_census,
)
from fuzzy_context.experiments.transfer_runner import run
from fuzzy_context.experiments import transfer_runner
from fuzzy_context.experiments import provenance
from fuzzy_context.models.features import STATIC_FEATURE_NAMES
from scripts.analyze_item13_transfer import main as analyze_main
from scripts import run_item12_reranker as item12_runner
from tests.item13_synthetic import item12_summary

REPOSITORY = Path(__file__).resolve().parents[1]


def test_item12_and_item13_share_provenance_implementations():
    for name, shared in (
        ("_code_hashes", provenance.code_hashes),
        ("_normative_hashes", provenance.normative_hashes),
        ("_tracked_dirty", provenance.tracked_dirty),
        ("_verify_commit", provenance.verify_commit),
    ):
        assert getattr(item12_runner, name).func is shared
        assert getattr(transfer_runner, name).func is shared


def _csv(path: Path, header, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(header))
        writer.writeheader()
        writer.writerows(rows)
    return path


class FakeProvider:
    identity = {"model": "synthetic"}

    def score_with_logits(self, question, texts):
        logits = [float(index) / 4 for index in range(len(texts))]
        return logits, [stable_sigmoid(value) for value in logits]


class FakeEstimator:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, matrix):
        positive = np.full(len(matrix), 0.55)
        return np.column_stack((1 - positive, positive))


class FakeItem11:
    estimator = FakeEstimator()


class FakeItem12:
    def score_chunks(self, pool, budget, *, question):
        return {chunk.chunk_id: 0.5 for chunk in pool}


def _fit_item11(arm, n, seed, view):
    assert view.question_ids and all(q.startswith("hotpotqa:") for q in view.question_ids)
    return FakeItem11(), {"arm": arm, "n": n, "seed": seed, "budget": view.budget.max_tokens}


def _fit_item12(train, scores, budget):
    assert set(scores) == {pool.question_id for pool in train}
    return FakeItem12(), {"arm": "item12_gbm", "budget": budget.max_tokens}


@pytest.fixture
def bundle(tmp_path: Path):
    hotpot = tmp_path / "hotpot.csv"
    musique = tmp_path / "musique.csv"
    columns = ("question_id", "split", "question", "chunk_id", "pool_index", "text", "token_count",
               *STATIC_FEATURE_NAMES, "is_gold")

    def rows(ids, split):
        for qid in ids:
            for index in range(6):
                yield {"question_id": qid, "split": split, "question": f"Question {qid}",
                       "chunk_id": f"{qid}:p{index}", "pool_index": index,
                       "text": f"paragraph {index} contains entity {qid}", "token_count": 30,
                       **{name: 0.5 if name in {"reliability", "recency"} else (index + 1) / 7
                          for name in STATIC_FEATURE_NAMES},
                       "is_gold": int(index in {1, 3})}

    train_ids = [f"hotpotqa:h{i}" for i in range(6)]
    test_ids = [f"musique:m{i}" for i in range(4)]
    dev_id = "musique:seen"
    _csv(hotpot, columns, rows(train_ids, "train"))
    _csv(musique, columns, rows(test_ids, "test"))
    _csv(musique.with_name("musique-dev.csv"), columns, rows([dev_id], "dev"))
    hotpot_manifest = tmp_path / "hotpot-manifest.json"
    hotpot_manifest.write_text(json.dumps({"sha256": {hotpot.name: sha256_file(hotpot)}}), encoding="utf-8")
    source = tmp_path / MUSIQUE_EVAL_FILENAME
    with source.open("w", encoding="utf-8") as handle:
        for qid in [dev_id, *test_ids]:
            handle.write(json.dumps({"id": qid.split(":", 1)[1],
                                     "question_decomposition": [{}, {}],
                                     "paragraphs": [{"is_supporting": index in {1, 3}}
                                                    for index in range(6)]}) + "\n")
    eval_manifest = freeze_eval_manifest(
        build_eval_manifest([dev_id, *test_ids], excluded=[dev_id],
                            source_sha256=eval_file_sha256(source)),
        tmp_path / "eval" / "manifest.json",
    )
    eval_payload = json.loads(eval_manifest.read_text(encoding="utf-8"))
    musique_manifest = tmp_path / "musique-manifest.json"
    musique_manifest.write_text(json.dumps({
        "sha256": {musique.name: sha256_file(musique)},
        "splits_manifest": {"digest_sha256": eval_payload["digest_sha256"]},
        "only_split": "test",
        "limit": None, "manifest_questions_absent_from_source": 0,
        "skipped_gold_not_in_pool": 0,
    }), encoding="utf-8")
    score_rows = (
        {"question_id": qid, "split": "train", "chunk_id": f"{qid}:p{index}",
         "pool_index": index, "logit": 0.0, "cross_encoder_score": 0.5}
        for qid in train_ids for index in range(6)
    )
    scores = _csv(tmp_path / "reranker_scores.csv", SCORE_COLUMNS, score_rows)
    scores_manifest = tmp_path / "scores-manifest.json"
    scores_manifest.write_text(json.dumps({"outputs": {scores.name: {"sha256": sha256_file(scores)}}}),
                               encoding="utf-8")
    golden = tmp_path / "golden.json"
    golden.write_text('{"PASS": true}', encoding="utf-8")
    out = tmp_path / "run"
    args = dict(repository=REPOSITORY, out=out, refit_golden=golden,
                hotpotqa_cache=hotpot, hotpotqa_cache_manifest=hotpot_manifest,
                hotpotqa_reranker_scores=scores, hotpotqa_reranker_manifest=scores_manifest,
                musique_cache=musique, musique_cache_manifest=musique_manifest,
                musique_eval_manifest=eval_manifest, musique_file=source,
                provider_factory=FakeProvider, model_identity_factory=lambda provider: provider.identity,
                fit_item11=_fit_item11, fit_item12=_fit_item12,
                tracked_dirty_checker=lambda repository: False,
                min_eval_questions=1, logistic_n=6, gbm_n=6)
    return args


def test_cached_pool_dataset_identity_and_label_barrier(bundle):
    hotpot = load_pools(bundle["hotpotqa_cache"])[0]
    musique = load_pools(bundle["musique_cache"])[0]
    from fuzzy_context.schemas import ContextBudget
    budget = ContextBudget(max_tokens=256)
    assert hotpot.pool_at(budget)[0].dataset_id == hotpot.record_at(budget).dataset_id == "hotpotqa"
    assert musique.pool_at(budget)[0].dataset_id == musique.record_at(budget).dataset_id == "musique"
    assert all("gold" not in chunk.features for chunk in musique.pool_at(budget))
    assert not hasattr(musique.pool_at(budget)[0], "gold_chunk_ids")


def test_unknown_dataset_prefix_is_rejected(bundle):
    from dataclasses import replace
    from fuzzy_context.schemas import ContextBudget
    pool = load_pools(bundle["hotpotqa_cache"])[0]
    with pytest.raises(ValueError, match="unknown dataset prefix"):
        replace(pool, question_id="other:question").pool_at(ContextBudget(max_tokens=256))


def test_score_checkpoint_dev_is_opt_in(bundle, tmp_path):
    dev = load_pools(bundle["musique_cache"].with_name("musique-dev.csv"), splits=["dev"])
    with pytest.raises(ValueError, match="dev must never"):
        ScoreCheckpoint(tmp_path / "default.csv", dev)
    checkpoint = ScoreCheckpoint(tmp_path / "smoke.csv", dev, allow_dev=True)
    assert checkpoint.done == set()


def test_shared_curve_checkpoint_uses_seed_in_item13_group_key(tmp_path):
    groups = (
        transfer_runner.TransferGroup(("logistic_n10", 11, 256)),
        transfer_runner.TransferGroup(("logistic_n10", 12, 256)),
    )
    ids = ("musique:a", "musique:b")
    path = tmp_path / "curve.csv"

    def open_checkpoint():
        return CurveCheckpoint(
            path, groups, ids, columns=CURVE_COLUMNS,
            row_group_key=transfer_runner._transfer_row_group_key,
            row_validator=transfer_runner._transfer_curve_row_valid,
        )

    def rows(group):
        return [
            {"arm": "logistic_n10", "seed": group.cell[1], "budget_tokens": 256,
             "in_family": 1, "question_id": qid, "gold_recall": 0.5,
             "selected_tokens": 30, "n_selected": 1}
            for qid in ids
        ]

    checkpoint = open_checkpoint()
    for group in groups:
        checkpoint.append_group(group, rows(group))
    assert checkpoint.validate_complete()["actual_groups"] == 2
    with path.open("ab") as handle:
        handle.write(b"logistic_n10,12,256,1,musique:a,0.5")
    repaired = open_checkpoint()
    assert repaired.done == {groups[0].key}
    assert groups[1].key in repaired.repaired
    repaired.append_group(groups[1], rows(groups[1]))
    assert repaired.validate_complete()["actual_rows"] == 4


def test_complete_curve_census_and_analysis_handoff(bundle, tmp_path):
    assert run(**bundle) == 0
    out = bundle["out"]
    with (out / "curve.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == CURVE_COLUMNS
        rows = list(reader)
    assert len(rows) == expected_curve_rows(4)
    assert all(int(row["selected_tokens"]) <= int(row["budget_tokens"]) for row in rows)
    by_point = {}
    for row in rows:
        key = row["question_id"], row["budget_tokens"]
        by_point.setdefault(key, {})[row["arm"]] = max(
            float(row["gold_recall"]), by_point.get(key, {}).get(row["arm"], 0)
        )
    assert all(point["oracle_ceiling"] >= max(point.values()) for point in by_point.values())
    census = parse_activation_census(json.loads((out / "activation_census.json").read_text(encoding="utf-8")))
    assert all(cell.rule_firings[rule] == 0 for cell in census.cells.values() for rule in THEOREM_DEAD_RULES)
    assert all(set(cell.rule_firings) == set(RULE_IDS) for cell in census.cells.values())
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["n_questions"] == 4
    reference = item12_summary(tmp_path / "item12-summary.json")
    assert analyze_main(["--run", str(out), "--out", str(tmp_path / "analysis"),
                         "--item12-summary", str(reference)], repository=REPOSITORY,
                        tracked_dirty_checker=lambda repository: False,
                        min_eval_questions=1, bootstrap_replicates=99) == 0


def test_resume_repairs_partial_group_without_duplicates(bundle):
    def stop(event, key):
        if event == "after_curve_group":
            raise KeyboardInterrupt("synthetic interruption")
    with pytest.raises(KeyboardInterrupt):
        run(**{**bundle, "fault_hook": stop})
    curve = bundle["out"] / "curve.csv"
    with curve.open("ab") as handle:
        handle.write(b"topk_relevance,,256,1,musique:partial,0.5")
    assert run(**bundle) == 0
    with curve.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == expected_curve_rows(4)
    assert len({(row["arm"], row["seed"], row["budget_tokens"], row["question_id"]) for row in rows}) == len(rows)


def test_resume_scores_after_question_interruption(bundle):
    def stop(event, key):
        if event == "after_score_question":
            raise KeyboardInterrupt("stop after one committed score question")
    with pytest.raises(KeyboardInterrupt):
        run(**{**bundle, "fault_hook": stop})
    assert run(**bundle) == 0
    with (bundle["out"] / "reranker_scores.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 * 6
    assert len({(row["question_id"], row["chunk_id"]) for row in rows}) == len(rows)


@pytest.mark.parametrize("failure", ["missing_golden", "failed_golden", "cache_hash", "dirty", "wrong_split", "cache_split", "smoke_artifacts"])
def test_preconditions_refuse_before_scoring(bundle, failure, tmp_path):
    calls = []
    class GuardProvider(FakeProvider):
        def __init__(self):
            calls.append("provider")
    args = {**bundle, "provider_factory": GuardProvider}
    if failure == "missing_golden":
        args["refit_golden"] = tmp_path / "missing.json"
    elif failure == "failed_golden":
        args["refit_golden"].write_text('{"PASS": false}', encoding="utf-8")
    elif failure == "cache_hash":
        args["hotpotqa_cache_manifest"].write_text('{"sha256": {"hotpot.csv": "wrong"}}', encoding="utf-8")
    elif failure == "dirty":
        args["tracked_dirty_checker"] = lambda repository: True
    elif failure == "wrong_split":
        rows = list(csv.DictReader(args["musique_cache"].open(newline="", encoding="utf-8")))
        rows[0]["split"] = "dev"
        _csv(args["musique_cache"], rows[0].keys(), rows)
        meta = json.loads(args["musique_cache_manifest"].read_text(encoding="utf-8"))
        meta["sha256"][args["musique_cache"].name] = sha256_file(args["musique_cache"])
        args["musique_cache_manifest"].write_text(json.dumps(meta), encoding="utf-8")
    elif failure == "cache_split":
        meta = json.loads(args["musique_cache_manifest"].read_text(encoding="utf-8"))
        meta["only_split"] = "dev"
        args["musique_cache_manifest"].write_text(json.dumps(meta), encoding="utf-8")
    else:
        args["smoke_dev"] = True
        args["out"] = REPOSITORY / "artifacts" / "synthetic-forbidden"
    with pytest.raises((SystemExit, ValueError)):
        run(**args)
    assert not calls


def test_floor_writes_stopped_manifest_before_provider(bundle):
    args = {**bundle, "min_eval_questions": 5,
            "provider_factory": lambda: pytest.fail("provider loaded below floor")}
    assert run(**args) == 2
    assert json.loads((bundle["out"] / "manifest.json").read_text(encoding="utf-8"))["status"] == "stopped_below_floor"


def test_smoke_dev_uses_burned_question_outside_artifacts(bundle):
    dev_cache = bundle["musique_cache"].with_name("musique-dev.csv")
    meta = json.loads(bundle["musique_cache_manifest"].read_text(encoding="utf-8"))
    meta["sha256"] = {dev_cache.name: sha256_file(dev_cache)}
    meta["only_split"] = "dev"
    dev_manifest = dev_cache.with_name("musique-manifest.json")
    dev_manifest.write_text(json.dumps(meta), encoding="utf-8")
    args = {**bundle, "smoke_dev": True, "musique_cache": dev_cache,
            "musique_cache_manifest": dev_manifest}
    assert run(**args) == 0
    manifest = json.loads((bundle["out"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["smoke"] is True and manifest["evaluation_split"] == "dev"
    assert manifest["question_ids"] == ["musique:seen"]


def test_hops_stops_before_fetching_first_test_question_in_smoke(bundle, tmp_path, monkeypatch):
    dev = load_pools(bundle["musique_cache"].with_name("musique-dev.csv"), splits=["dev"])
    with bundle["musique_file"].open(encoding="utf-8") as handle:
        first_dev_row = json.loads(handle.readline())

    def guarded_rows(*args, **kwargs):
        yield first_dev_row
        raise AssertionError("advanced to the first MuSiQue test question")

    monkeypatch.setattr(transfer_runner, "iter_eval_rows", guarded_rows)
    hops = tmp_path / "hops.csv"
    transfer_runner._write_hops(hops, bundle["musique_file"], "synthetic-sha", dev, [])
    with hops.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle)) == [{"question_id": "musique:seen", "hops": "2"}]


def test_discarded_question_has_no_source_support_and_still_stops_at_dev(bundle, tmp_path, monkeypatch):
    dev = load_pools(bundle["musique_cache"].with_name("musique-dev.csv"), splits=["dev"])
    with bundle["musique_file"].open(encoding="utf-8") as handle:
        dev_row = json.loads(handle.readline())
    discarded = {"id": "d0", "paragraphs": [{"is_supporting": False}]}

    def guarded_rows(*args, **kwargs):
        yield discarded
        yield dev_row
        raise AssertionError("advanced to a MuSiQue test question")

    monkeypatch.setattr(transfer_runner, "iter_eval_rows", guarded_rows)
    transfer_runner._write_hops(tmp_path / "hops.csv", bundle["musique_file"],
                                "synthetic-sha", dev, ["musique:d0"])
    discarded["paragraphs"][0]["is_supporting"] = True
    with pytest.raises(ValueError, match="discarded MuSiQue question"):
        transfer_runner._write_hops(tmp_path / "bad-hops.csv", bundle["musique_file"],
                                    "synthetic-sha", dev, ["musique:d0"])
