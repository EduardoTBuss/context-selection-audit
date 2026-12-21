"""Item 13, F4a, M3: the generic feature-cache builder.

Golden model: ``_legacy_build`` below is a frozen copy of the pre-F4a loop of
``scripts/build_feature_cache.py`` (commit 7126c32), with the models injected
instead of loaded and its own mirrored ``_paragraph_texts``. The generic
builder, driven by ``HotpotQASource``, must write the SAME BYTES on synthetic
rows. The byte-identity against the real frozen cache is the maestro's
``--limit 20`` regression (it needs the real tokenizer and dense encoder).

MuSiQue runs end to end on a synthetic two-question file: frozen evaluation
manifest -> pinned loader -> builder -> ``experiments.feature_cache`` reader.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from conftest import hotpot_row
from item13_data_fixtures import (
    FakeDense,
    GuardedRow,
    fake_models,
    musique_row,
    write_eval_file,
)
from fuzzy_context.data import hotpotqa
from fuzzy_context.data.musique_source import MUSIQUE_REVISION, eval_file_sha256
from fuzzy_context.evaluation.musique_eval import (
    MANIFEST_FILENAME,
    MusiqueEvalManifest,
    build_eval_manifest,
    freeze_eval_manifest,
)
from fuzzy_context.evaluation.splits import SplitManifest, build_manifest, freeze_manifest
from fuzzy_context.experiments import cache_sources
from fuzzy_context.experiments.cache_builder import (
    BUILD_BUDGET_TOKENS,
    CACHE_COLUMNS,
    build,
    cache_filename,
    cache_manifest,
    manifest_filename,
)
from fuzzy_context.experiments.cache_sources import (
    HotpotQASource,
    MusiqueSource,
    NoSupportingParagraph,
    musique_source,
)
from fuzzy_context.experiments.feature_cache import load_pools
from fuzzy_context.experiments.runtime import sha256_file
from fuzzy_context.features.dense import DENSE_SCORE_EXTRA
from fuzzy_context.models.features import FEATURE_NAMES, STATIC_FEATURE_NAMES
from fuzzy_context.schemas import ContextBudget
from scripts import build_feature_cache as script

# ---------------------------------------------------------------------------
# Golden model: the pre-F4a HotpotQA loop, frozen
# ---------------------------------------------------------------------------

_LEGACY_COLUMNS = (
    "question_id", "split", "question", "chunk_id", "pool_index", "text", "token_count",
    *STATIC_FEATURE_NAMES, "is_gold",
)


def _legacy_paragraph_texts(row: dict) -> list[str]:
    titles = list(row["context"]["title"])
    sentence_lists = [list(item) for item in row["context"]["sentences"]]
    return [f"{t}: {''.join(s).strip()}" for t, s in zip(titles, sentence_lists)]


def _legacy_build(rows, manifest: SplitManifest, models, cache_path: Path, limit: int | None) -> None:
    written = 0
    with cache_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_LEGACY_COLUMNS))
        writer.writeheader()
        for row in rows:
            if limit is not None and written >= limit:
                break
            question_id = f"{hotpotqa.DATASET_ID}:{row['id']}"
            try:
                split = manifest.split_of(question_id)
            except KeyError:
                continue
            texts = _legacy_paragraph_texts(row)
            extras = {DENSE_SCORE_EXTRA: models.dense.score(row["question"], texts)}
            try:
                record = hotpotqa.build_record(
                    row, split=split, count_tokens=models.count_tokens,
                    budget_tokens=2048, feature_names=FEATURE_NAMES, extras=extras,
                )
            except hotpotqa.GoldNotInPool:
                continue
            for index, chunk in enumerate(record.pool):
                writer.writerow({
                    "question_id": record.question_id, "split": record.split,
                    "question": record.question, "chunk_id": chunk.chunk_id,
                    "pool_index": index, "text": chunk.text, "token_count": chunk.token_count,
                    **{name: chunk.feature(name) for name in STATIC_FEATURE_NAMES},
                    "is_gold": int(record.is_gold(chunk.chunk_id)),
                })
            written += 1


_GOLDS = (
    ("Alpha Particle", "Ernest Rutherford"),
    ("Beta Decay", "Gamma Ray"),
    ("Helium", "Alpha Particle"),
    ("Ernest Rutherford",),
)
_QUESTIONS = (
    "who named the alpha particle emitted in decay",
    "what does beta decay emit, and is it a photon",
    "which noble gas has two protons",
    'is the "gamma ray" a photon, yes or no?',
)


def _hotpot_rows(n: int = 9) -> list[dict]:
    return [
        hotpot_row(
            row_id=f"h{i:03d}",
            question=_QUESTIONS[i % len(_QUESTIONS)],
            gold_titles=_GOLDS[i % len(_GOLDS)],
            n_paragraphs=3 + i % 3,
        )
        for i in range(n)
    ]


def _hotpot_manifest(rows: list[dict], *, leave_out: int = 1) -> SplitManifest:
    ids = [f"hotpotqa:{row['id']}" for row in rows]
    # The last ``leave_out`` rows are absent from the frozen split, as a row
    # added to a dataset after the freeze would be.
    return build_manifest(ids[: len(ids) - leave_out], dataset_id="hotpotqa",
                          dataset_revision="test-rev", salt="item13-f4a-tests")


@pytest.mark.parametrize("limit", [None, 1, 4])
def test_hotpotqa_through_the_generic_source_writes_the_legacy_bytes(
    tmp_path: Path, limit: int | None
) -> None:
    rows = _hotpot_rows()
    manifest = _hotpot_manifest(rows)
    legacy = tmp_path / "legacy.csv"
    _legacy_build(rows, manifest, fake_models(), legacy, limit)

    source = HotpotQASource(
        split_manifest=manifest, split_manifest_path=tmp_path / "unused.json",
        rows_factory=lambda: iter(rows),
    )
    summary = build(source, out_dir=tmp_path / "new", models=fake_models(),
                    limit=limit, progress_every=0)
    new = Path(str(summary["cache_path"]))
    assert new.name == "hotpotqa_feature_cache.csv"
    assert new.read_bytes() == legacy.read_bytes()
    assert summary["skipped_absent_from_split_manifest"] == (1 if limit is None else 0)


def test_the_column_list_is_the_legacy_one() -> None:
    assert CACHE_COLUMNS == _LEGACY_COLUMNS
    assert BUILD_BUDGET_TOKENS == 2048
    assert script.CACHE_COLUMNS is CACHE_COLUMNS
    assert script.build is build


def test_hotpotqa_paragraph_texts_equal_the_retired_mirror() -> None:
    for row in _hotpot_rows():
        assert hotpotqa.paragraph_texts(row) == _legacy_paragraph_texts(row)
        record = hotpotqa.build_record(row, split="train", count_tokens=len, budget_tokens=64)
        assert [c.text for c in record.pool] == _legacy_paragraph_texts(row)


def test_a_question_seen_twice_in_the_source_is_refused(tmp_path: Path) -> None:
    rows = _hotpot_rows(3)
    source = HotpotQASource(
        split_manifest=_hotpot_manifest(rows, leave_out=0),
        split_manifest_path=tmp_path / "unused.json",
        rows_factory=lambda: iter([*rows, rows[0]]),
    )
    with pytest.raises(ValueError, match="appears twice"):
        build(source, out_dir=tmp_path, models=fake_models(), limit=None, progress_every=0)


# ---------------------------------------------------------------------------
# MuSiQue, end to end on a synthetic file
# ---------------------------------------------------------------------------


def _musique_setup(tmp_path: Path, rows: list[dict], burned: list[str]) -> tuple[Path, Path]:
    eval_file = write_eval_file(tmp_path / "snapshot", rows)
    manifest = build_eval_manifest(
        [f"musique:{row['id']}" for row in rows],
        excluded=[f"musique:{b}" for b in burned],
        source_sha256=eval_file_sha256(eval_file),
    )
    manifest_path = freeze_eval_manifest(manifest, tmp_path / "musique_eval" / MANIFEST_FILENAME)
    return eval_file, manifest_path


TWO_ROWS = [
    musique_row("2hop__seen", supporting=(1, 4), n_paragraphs=20),
    musique_row("3hop__unseen", supporting=(0, 2, 5), n_paragraphs=20),
]


def test_musique_two_questions_round_trip_through_the_feature_cache_reader(tmp_path: Path) -> None:
    eval_file, manifest_path = _musique_setup(tmp_path, TWO_ROWS, ["2hop__seen"])
    source = musique_source(manifest_path, eval_file)
    summary = build(source, out_dir=tmp_path / "out", models=fake_models(),
                    limit=None, progress_every=0)

    assert Path(str(summary["cache_path"])).name == "musique_feature_cache.csv"
    assert summary["questions_cached"] == 2
    assert summary["manifest_questions_absent_from_source"] == 0
    assert summary["gold_chunks_census"] == {"2": 1, "3": 1}

    pools = load_pools(Path(str(summary["cache_path"])))
    assert [p.question_id for p in pools] == ["musique:2hop__seen", "musique:3hop__unseen"]
    assert [p.split for p in pools] == ["dev", "test"]
    for pool, row in zip(pools, TWO_ROWS):
        assert source.split_manifest.split_of(pool.question_id) == pool.split
        assert len(pool.chunk_ids) == 20
        supporting = {i for i, p in enumerate(row["paragraphs"]) if p["is_supporting"]}
        assert pool.gold_chunk_ids == {f"{pool.question_id}#{i:02d}" for i in supporting}
        assert list(pool.texts) == source.paragraph_texts(row)
        for static in pool.static_features:
            assert static["reliability"] == 0.5 and static["recency"] == 0.5  # constant_on musique


def test_is_gold_never_reaches_a_candidate_chunk(tmp_path: Path) -> None:
    eval_file, manifest_path = _musique_setup(tmp_path, TWO_ROWS, ["2hop__seen"])
    summary = build(musique_source(manifest_path, eval_file), out_dir=tmp_path / "out",
                    models=fake_models(), limit=None, progress_every=0)
    header = Path(str(summary["cache_path"])).read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(CACHE_COLUMNS)
    for pool in load_pools(Path(str(summary["cache_path"]))):
        for chunk in pool.pool_at(ContextBudget(512)):
            assert not {"is_gold", "is_supporting", "gold"} & set(chunk.features)
            assert not any("gold" in name or "support" in name for name in vars(type(chunk)))


def test_only_split_dev_touches_nothing_but_the_ids_of_test_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [
        musique_row("2hop__d1", supporting=(0, 1)),
        musique_row("2hop__t1", supporting=(2, 3)),
        musique_row("3hop__d2", supporting=(0, 2, 4)),
        musique_row("4hop__t2", supporting=(1, 2, 3, 4)),
        musique_row("2hop__t3", supporting=(0, 5)),
    ]
    eval_file, manifest_path = _musique_setup(tmp_path, rows, ["2hop__d1", "3hop__d2"])
    source = musique_source(manifest_path, eval_file)

    guarded: list[GuardedRow] = []
    pulled: list[str] = []

    def guarded_rows(path, expected_sha256) -> Iterator[Mapping[str, object]]:
        for row in rows:
            pulled.append(row["id"])
            allowed = None if row["id"] in {"2hop__d1", "3hop__d2"} else frozenset({"id"})
            guarded.append(GuardedRow(row, allowed=allowed))
            yield guarded[-1]

    monkeypatch.setattr(cache_sources, "iter_eval_rows", guarded_rows)
    dense = FakeDense()
    summary = build(source, out_dir=tmp_path / "out", models=fake_models(dense),
                    limit=None, progress_every=0, only_split="dev")

    pools = load_pools(Path(str(summary["cache_path"])))
    assert [p.question_id for p in pools] == ["musique:2hop__d1", "musique:3hop__d2"]
    assert {p.split for p in pools} == {"dev"}
    assert summary["skipped_other_split"] == 1
    assert summary["manifest_questions_absent_from_source"] == 0
    # Stopped once both dev questions were handled: the last two rows never pulled.
    assert pulled == ["2hop__d1", "2hop__t1", "3hop__d2"]
    assert len(dense.calls) == 2
    test_row = next(g for g in guarded if g["id"] == "2hop__t1")
    assert set(test_row.read) == {"id"}


def test_an_empty_requested_split_reads_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MuSiQue has no train split: ``--only-split train`` must not parse one row."""
    eval_file, manifest_path = _musique_setup(tmp_path, TWO_ROWS, ["2hop__seen"])
    source = musique_source(manifest_path, eval_file)

    def no_rows(path, expected_sha256):
        raise AssertionError("the source was opened for an empty split")

    monkeypatch.setattr(cache_sources, "iter_eval_rows", no_rows)
    summary = build(source, out_dir=tmp_path / "out", models=fake_models(),
                    limit=None, progress_every=0, only_split="train")
    assert summary["questions_cached"] == 0
    lines = Path(str(summary["cache_path"])).read_text(encoding="utf-8").splitlines()
    assert lines == [",".join(CACHE_COLUMNS)]


def test_only_split_rejects_an_unknown_split(tmp_path: Path) -> None:
    eval_file, manifest_path = _musique_setup(tmp_path, TWO_ROWS, ["2hop__seen"])
    with pytest.raises(ValueError, match="only_split"):
        build(musique_source(manifest_path, eval_file), out_dir=tmp_path / "o",
              models=fake_models(), limit=None, progress_every=0, only_split="validation")


def test_a_question_without_supporting_paragraph_is_skipped_and_counted(tmp_path: Path) -> None:
    rows = [*TWO_ROWS, musique_row("2hop__nogold", supporting=())]
    eval_file, manifest_path = _musique_setup(tmp_path, rows, ["2hop__seen"])
    source = musique_source(manifest_path, eval_file)
    assert source.gold_not_in_pool is NoSupportingParagraph
    summary = build(source, out_dir=tmp_path / "out", models=fake_models(),
                    limit=None, progress_every=0)
    assert summary["questions_cached"] == 2
    assert summary["skipped_gold_not_in_pool"] == 1


def test_the_source_refuses_bytes_other_than_the_frozen_ones(tmp_path: Path) -> None:
    eval_file, manifest_path = _musique_setup(tmp_path, TWO_ROWS, ["2hop__seen"])
    write_eval_file(eval_file.parent, [TWO_ROWS[0]])  # file changed after the freeze
    with pytest.raises(ValueError, match="froze"):
        musique_source(manifest_path, eval_file)


def test_the_source_refuses_a_manifest_of_another_revision(tmp_path: Path) -> None:
    eval_file = write_eval_file(tmp_path, TWO_ROWS)
    other = MusiqueEvalManifest(
        dataset_id="musique", repository="dgslibisey/MuSiQue", dataset_revision="0" * 40,
        source_file=eval_file.name, source_sha256=eval_file_sha256(eval_file),
        excluded_question_ids=("musique:2hop__seen",),
        assignments={"musique:2hop__seen": "dev", "musique:3hop__unseen": "test"},
    )
    with pytest.raises(ValueError, match="pinned to"):
        MusiqueSource(eval_file=eval_file, split_manifest=other,
                      split_manifest_path=tmp_path / "m.json")


# ---------------------------------------------------------------------------
# Cache manifest and CLI
# ---------------------------------------------------------------------------


def test_the_musique_cache_manifest_records_every_hash(tmp_path: Path) -> None:
    eval_file, manifest_path = _musique_setup(tmp_path, TWO_ROWS, ["2hop__seen"])
    source = musique_source(manifest_path, eval_file)
    summary = build(source, out_dir=tmp_path / "out", models=fake_models(),
                    limit=None, progress_every=0)
    payload = cache_manifest(source, summary, environment={"git_commit": "x"},
                             sha256_of=sha256_file)
    cache = Path(str(summary["cache_path"]))
    assert payload["sha256"] == {cache.name: sha256_file(cache)}
    assert payload["dataset"] == {
        "repository": "dgslibisey/MuSiQue", "revision": MUSIQUE_REVISION,
        "file": "musique_ans_v1.0_dev.jsonl", "file_sha256": eval_file_sha256(eval_file),
    }
    assert payload["splits_manifest"]["sha256"] == sha256_file(manifest_path)
    assert payload["splits_manifest"]["digest_sha256"] == source.split_manifest.digest


def test_the_musique_manifest_can_never_overwrite_the_hotpotqa_one() -> None:
    assert manifest_filename("hotpotqa") == "manifest.json"
    assert manifest_filename("musique") == "musique_manifest.json"
    assert cache_filename("musique") == "musique_feature_cache.csv"


def test_the_old_command_line_is_unchanged() -> None:
    args = script.parse_args(["--out", "artifacts/cache"])
    assert args.dataset == "hotpotqa"
    assert args.only_split is None and args.limit is None
    assert script.DEFAULT_SPLITS["hotpotqa"] == "artifacts/splits/hotpotqa_splits.json"


def test_the_cli_builds_the_musique_dev_smoke_with_injected_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_file, manifest_path = _musique_setup(tmp_path, TWO_ROWS, ["2hop__seen"])
    monkeypatch.setattr(script, "load_models", lambda: fake_models())
    monkeypatch.setattr(script, "snapshot_environment_at_start", lambda: {"git_commit": "t"})
    out = tmp_path / "smoke"
    code = script.main([
        "--dataset", "musique", "--only-split", "dev", "--out", str(out),
        "--splits", str(manifest_path), "--musique-file", str(eval_file), "--progress-every", "0",
    ])
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["musique_feature_cache.csv",
                                                      "musique_manifest.json"]
    printed = json.loads(capsys.readouterr().out)
    assert printed["questions_cached"] == 1 and printed["only_split"] == "dev"
    written = json.loads((out / "musique_manifest.json").read_text(encoding="utf-8"))
    assert written["sha256"]["musique_feature_cache.csv"] == sha256_file(
        out / "musique_feature_cache.csv"
    )


def test_the_cli_hotpotqa_path_writes_manifest_json_with_split_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _hotpot_rows(4)
    splits_path = freeze_manifest(_hotpot_manifest(rows, leave_out=0), tmp_path / "splits.json")
    monkeypatch.setattr(script, "load_models", lambda: fake_models())
    monkeypatch.setattr(script, "snapshot_environment_at_start", lambda: {"git_commit": "t"})
    monkeypatch.setattr(
        cache_sources.HotpotQASource, "iter_rows", lambda self: iter(rows)
    )
    out = tmp_path / "cache"
    assert script.main(["--out", str(out), "--splits", str(splits_path),
                        "--progress-every", "0"]) == 0
    written = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert written["dataset"] == {"repository": "hotpotqa/hotpot_qa",
                                  "configuration": "distractor", "split": "validation"}
    assert written["splits_manifest"]["sha256"] == sha256_file(splits_path)
    assert written["sha256"]["hotpotqa_feature_cache.csv"] == sha256_file(
        out / "hotpotqa_feature_cache.csv"
    )
    assert written["questions_cached"] == 4
