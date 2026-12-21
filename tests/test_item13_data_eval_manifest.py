"""Item 13, F4a, M2: the frozen MuSiQue evaluation manifest (gates 2 and 3).

The burned 50 go to ``dev`` and every other question to ``test``; the manifest
is digest-verified on load, refuses edits and refuses refreezing, exactly like
``evaluation/splits.py`` (same code, ``evaluation.frozen``); freezing reads the
source ``id`` and nothing else.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from item13_data_fixtures import GuardedRow, musique_row, write_eval_file
from fuzzy_context.data.musique_source import MUSIQUE_EVAL_FILENAME, MUSIQUE_REVISION, eval_file_sha256
from fuzzy_context.evaluation import musique_eval
from fuzzy_context.evaluation.musique_eval import (
    MANIFEST_FILENAME,
    MusiqueEvalManifest,
    build_eval_manifest,
    eval_question_ids,
    freeze_eval_manifest,
    load_eval_manifest,
    read_excluded_ids,
)
from fuzzy_context.evaluation.split_lookup import load_split_lookup
from fuzzy_context.evaluation.splits import (
    SplitManifest,
    build_manifest,
    freeze_manifest,
)
from scripts.freeze_musique_eval import PROVENANCE_FILENAME, freeze

N_TOTAL = 60
N_BURNED = 50


def _ids(n: int = N_TOTAL) -> list[str]:
    return [f"musique:{hops}hop__{i:04d}" for i, hops in zip(range(n), [2, 3, 4] * n)]


def _manifest(ids: list[str] | None = None, burned: list[str] | None = None) -> MusiqueEvalManifest:
    ids = _ids() if ids is None else ids
    burned = ids[:N_BURNED] if burned is None else burned
    return build_eval_manifest(ids, excluded=burned, source_sha256="ab" * 32)


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------


def test_the_burned_fifty_are_dev_and_everything_else_is_test() -> None:
    ids = _ids()
    manifest = _manifest(ids)
    assert manifest.counts == {"train": 0, "dev": N_BURNED, "test": N_TOTAL - N_BURNED}
    assert set(manifest.question_ids("dev")) == set(ids[:N_BURNED])
    assert set(manifest.question_ids("test")) == set(ids[N_BURNED:])
    assert manifest.question_ids("train") == ()
    for qid in ids[:N_BURNED]:
        assert manifest.split_of(qid) == "dev"
    for qid in ids[N_BURNED:]:
        assert manifest.split_of(qid) == "test"


def test_the_burned_set_is_by_identity_not_by_position() -> None:
    ids = _ids()
    burned = ids[10:60]  # not a prefix
    manifest = _manifest(ids, burned)
    assert set(manifest.question_ids("dev")) == set(burned)
    assert manifest.excluded_question_ids == tuple(sorted(burned))


def test_an_unknown_question_is_refused_not_assigned() -> None:
    with pytest.raises(KeyError, match="not in the frozen item-13"):
        _manifest().split_of("musique:never_seen")


def test_an_excluded_id_absent_from_the_file_is_refused() -> None:
    ids = _ids()
    with pytest.raises(ValueError, match="not in the source file"):
        _manifest(ids, [*ids[:49], "musique:ghost"])


def test_a_repeated_question_id_in_the_file_is_refused() -> None:
    ids = _ids()
    with pytest.raises(ValueError, match="repeats a question id"):
        _manifest([*ids, ids[0]], ids[:N_BURNED])


def test_the_manifest_records_revision_file_and_sha() -> None:
    described = _manifest().describe()
    assert described["dataset_revision"] == MUSIQUE_REVISION
    assert described["source_file"] == MUSIQUE_EVAL_FILENAME
    assert described["source_sha256"] == "ab" * 32
    assert described["excluded_question_ids"] == sorted(described["excluded_question_ids"])
    assert len(described["excluded_question_ids"]) == N_BURNED
    assert described["reads_no_label"] is True


# ---------------------------------------------------------------------------
# Freezing discipline, shared with splits.py
# ---------------------------------------------------------------------------


def test_the_digest_is_recomputed_on_load_and_is_order_free(tmp_path: Path) -> None:
    ids = _ids()
    manifest = _manifest(ids)
    shuffled = build_eval_manifest(
        list(reversed(ids)), excluded=list(reversed(ids[:N_BURNED])), source_sha256="ab" * 32
    )
    assert shuffled.digest == manifest.digest
    path = freeze_eval_manifest(manifest, tmp_path / MANIFEST_FILENAME)
    loaded = load_eval_manifest(path)
    assert loaded.digest == manifest.digest
    assert json.loads(path.read_text(encoding="utf-8"))["digest_sha256"] == manifest.digest


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda p: p.__setitem__("source_sha256", "cd" * 32), id="source-sha"),
        pytest.param(lambda p: p.__setitem__("dataset_revision", "0" * 40), id="revision"),
        pytest.param(
            lambda p: p["assignments"].pop(sorted(p["assignments"])[-1]), id="drop-a-test-question"
        ),
        pytest.param(
            lambda p: p["assignments"].__setitem__("musique:smuggled", "test"), id="add-a-question"
        ),
    ],
)
def test_a_manually_edited_manifest_is_refused(tmp_path: Path, edit) -> None:
    path = freeze_eval_manifest(_manifest(), tmp_path / MANIFEST_FILENAME)
    payload = json.loads(path.read_text(encoding="utf-8"))
    edit(payload)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its own digest"):
        load_eval_manifest(path)


def test_moving_a_question_between_dev_and_test_is_refused(tmp_path: Path) -> None:
    path = freeze_eval_manifest(_manifest(), tmp_path / MANIFEST_FILENAME)
    payload = json.loads(path.read_text(encoding="utf-8"))
    test_question = next(q for q, s in payload["assignments"].items() if s == "test")
    payload["assignments"][test_question] = "dev"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dev split must be exactly the excluded"):
        load_eval_manifest(path)


def test_edited_counts_are_refused_even_with_intact_assignments(tmp_path: Path) -> None:
    path = freeze_eval_manifest(_manifest(), tmp_path / MANIFEST_FILENAME)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["counts"]["test"] += 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="recorded"):
        load_eval_manifest(path)


def test_refreezing_is_refused(tmp_path: Path) -> None:
    target = tmp_path / MANIFEST_FILENAME
    freeze_eval_manifest(_manifest(), target)
    before = target.read_bytes()
    with pytest.raises(FileExistsError, match="already holds the frozen item-13"):
        freeze_eval_manifest(_manifest(), target)
    assert target.read_bytes() == before


def test_a_hotpotqa_split_file_is_not_accepted_as_an_eval_manifest(tmp_path: Path) -> None:
    split = build_manifest(["hotpotqa:a", "hotpotqa:b"], dataset_id="hotpotqa",
                           dataset_revision="r", salt="s")
    path = freeze_manifest(split, tmp_path / "hotpotqa_splits.json")
    with pytest.raises(ValueError, match="not an item-13 evaluation manifest"):
        load_eval_manifest(path)


def test_split_lookup_dispatches_each_manifest_to_its_own_verifying_loader(
    tmp_path: Path,
) -> None:
    split = build_manifest(["hotpotqa:a", "hotpotqa:b"], dataset_id="hotpotqa",
                           dataset_revision="r", salt="s")
    hotpot_path = freeze_manifest(split, tmp_path / "hotpotqa_splits.json")
    eval_path = freeze_eval_manifest(_manifest(), tmp_path / MANIFEST_FILENAME)
    assert isinstance(load_split_lookup(hotpot_path), SplitManifest)
    loaded = load_split_lookup(eval_path)
    assert isinstance(loaded, MusiqueEvalManifest)
    assert loaded.digest == _manifest().digest


# ---------------------------------------------------------------------------
# Reads identities only
# ---------------------------------------------------------------------------


def test_freezing_reads_only_the_id_field(tmp_path: Path) -> None:
    """Rows with ``paragraphs`` absent or None, no question, no answer: still fine."""
    path = write_eval_file(
        tmp_path,
        [{"id": "2hop__a"}, {"id": "3hop__b", "paragraphs": None}, {"id": "4hop__c", "paragraphs": []}],
    )
    ids = eval_question_ids(path, expected_sha256=eval_file_sha256(path))
    assert ids == ["musique:2hop__a", "musique:3hop__b", "musique:4hop__c"]


def test_no_field_but_id_is_ever_accessed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    guarded = [
        GuardedRow(musique_row(f"2hop__{i}"), allowed=frozenset({"id"})) for i in range(4)
    ]
    monkeypatch.setattr(musique_eval, "iter_eval_rows", lambda path, expected_sha256: iter(guarded))
    ids = eval_question_ids(tmp_path / MUSIQUE_EVAL_FILENAME, expected_sha256="x")
    assert len(ids) == 4
    assert all(row.read == ["id"] for row in guarded)


def test_the_excluded_ids_are_the_distinct_question_ids_of_the_feature_table(
    tmp_path: Path,
) -> None:
    table = tmp_path / "musique_features.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset_id", "question_id", "is_gold"])
        writer.writeheader()
        for qid in ["musique:b", "musique:b", "musique:a", "musique:b", "musique:c"]:
            writer.writerow({"dataset_id": "musique", "question_id": qid, "is_gold": 1})
    assert read_excluded_ids(table) == ("musique:b", "musique:a", "musique:c")


# ---------------------------------------------------------------------------
# The freeze script, end to end on a synthetic file
# ---------------------------------------------------------------------------


def _write_feature_table(path: Path, question_ids: list[str]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "chunk_id", "is_gold"])
        writer.writeheader()
        for qid in question_ids:
            for index in range(3):
                writer.writerow({"question_id": qid, "chunk_id": f"{qid}#{index:02d}", "is_gold": 0})
    return path


def test_the_freeze_script_writes_a_loadable_manifest_and_provenance(tmp_path: Path) -> None:
    raw_ids = [f"2hop__{i:03d}" for i in range(8)]
    eval_file = write_eval_file(tmp_path / "snap", [{"id": i} for i in raw_ids])
    burned = [f"musique:{i}" for i in raw_ids[:3]]
    table = _write_feature_table(tmp_path / "features.csv", burned)
    out = tmp_path / "musique_eval"

    provenance = freeze(
        out_dir=out, excluded_from=table, eval_file=eval_file,
        expected_excluded=3, environment={"git_commit": "test"},
    )
    manifest = load_eval_manifest(out / MANIFEST_FILENAME)
    assert manifest.counts == {"train": 0, "dev": 3, "test": 5}
    assert manifest.source_sha256 == eval_file_sha256(eval_file)
    assert provenance["digest_of_manifest"] == manifest.digest
    assert provenance["excluded_are_the_first_rows_of_the_file"] is True
    assert (out / PROVENANCE_FILENAME).is_file()

    with pytest.raises(FileExistsError):
        freeze(out_dir=out, excluded_from=table, eval_file=eval_file,
               expected_excluded=3, environment={})


def test_the_freeze_script_writes_nothing_when_the_count_is_wrong(tmp_path: Path) -> None:
    eval_file = write_eval_file(tmp_path / "snap", [{"id": f"q{i}"} for i in range(5)])
    table = _write_feature_table(tmp_path / "features.csv", ["musique:q0", "musique:q1"])
    out = tmp_path / "musique_eval"
    with pytest.raises(ValueError, match="expected 50"):
        freeze(out_dir=out, excluded_from=table, eval_file=eval_file,
               expected_excluded=50, environment={})
    assert not out.exists()


def test_the_freeze_script_refuses_the_train_file(tmp_path: Path) -> None:
    train = tmp_path / "musique_ans_v1.0_train.jsonl"
    train.write_text('{"id": "q0"}\n', encoding="utf-8")
    table = _write_feature_table(tmp_path / "features.csv", ["musique:q0"])
    with pytest.raises(ValueError, match="may read only"):
        freeze(out_dir=tmp_path / "out", excluded_from=table, eval_file=train,
               expected_excluded=1, environment={})
