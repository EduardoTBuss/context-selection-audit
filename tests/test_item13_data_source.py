"""Item 13, F4a, M1: the pinned MuSiQue loader (analysis-plan gate 7).

The loader must refuse every file but ``musique_ans_v1.0_dev.jsonl`` - the train
file of the same snapshot first of all - check the SHA-256 before any row is
handed out, preserve file order, and build paragraph strings with the ADAPTER's
function (identity, not a copy). All fixtures are synthetic.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from item13_data_fixtures import musique_row, word_tokens, write_eval_file, write_jsonl
from fuzzy_context.data import musique, musique_source
from fuzzy_context.data.musique_source import (
    MUSIQUE_EVAL_FILENAME,
    MUSIQUE_REPOSITORY,
    MUSIQUE_REVISION,
    eval_file_sha256,
    iter_eval_rows,
    resolve_eval_file,
)


def test_the_pinned_constants_are_the_preregistered_ones() -> None:
    assert MUSIQUE_REPOSITORY == "dgslibisey/MuSiQue"
    assert MUSIQUE_REVISION == "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
    assert MUSIQUE_EVAL_FILENAME == "musique_ans_v1.0_dev.jsonl"


# ---------------------------------------------------------------------------
# Refusal of every undeclared file
# ---------------------------------------------------------------------------


def test_the_train_file_is_refused_before_it_is_opened(tmp_path: Path) -> None:
    train = write_jsonl(tmp_path / "musique_ans_v1.0_train.jsonl", [musique_row("t1")])
    with pytest.raises(ValueError, match="may read only"):
        iter_eval_rows(train, expected_sha256=None)
    with pytest.raises(ValueError, match="may read only"):
        iter_eval_rows(train, expected_sha256=hashlib.sha256(b"").hexdigest())


def test_not_even_a_digest_of_the_train_file_is_computed(tmp_path: Path) -> None:
    train = write_jsonl(tmp_path / "musique_ans_v1.0_train.jsonl", [musique_row("t1")])
    with pytest.raises(ValueError, match="may read only"):
        eval_file_sha256(train)


@pytest.mark.parametrize(
    "name",
    [
        "musique_full_v1.0_dev.jsonl",
        "musique_ans_v1.0_test.jsonl",
        "rows.jsonl",
        "musique_ans_v1.0_dev.jsonl.bak",
        "MUSIQUE_ANS_V1.0_DEV.JSONL",
    ],
)
def test_any_other_name_is_refused(tmp_path: Path, name: str) -> None:
    path = write_jsonl(tmp_path / name, [musique_row("x1")])
    with pytest.raises(ValueError, match="may read only"):
        iter_eval_rows(path, expected_sha256=None)


def test_a_divergent_sha_raises_at_call_time_before_any_row(tmp_path: Path) -> None:
    path = write_eval_file(tmp_path, [musique_row("a"), musique_row("b")])
    # The CALL raises: no iterator over the wrong bytes ever reaches the caller.
    with pytest.raises(ValueError, match="not the declared evaluation file"):
        iter_eval_rows(path, expected_sha256="0" * 64)


def test_an_edited_file_fails_the_sha_it_was_frozen_with(tmp_path: Path) -> None:
    path = write_eval_file(tmp_path, [musique_row("a"), musique_row("b")])
    frozen = eval_file_sha256(path)
    write_eval_file(tmp_path, [musique_row("a"), musique_row("b", supporting=(0,))])
    with pytest.raises(ValueError, match="not the declared evaluation file"):
        iter_eval_rows(path, expected_sha256=frozen)


def test_the_file_sha_is_sha256_of_the_raw_bytes(tmp_path: Path) -> None:
    path = write_eval_file(tmp_path, [musique_row("a")])
    assert eval_file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def test_file_order_is_preserved(tmp_path: Path) -> None:
    ids = ["4hop__z", "2hop__a", "3hop__m", "2hop__b"]
    path = write_eval_file(tmp_path, [musique_row(i) for i in ids])
    rows = list(iter_eval_rows(path, expected_sha256=eval_file_sha256(path)))
    assert [row["id"] for row in rows] == ids


def test_blank_lines_are_skipped_and_a_non_object_line_raises(tmp_path: Path) -> None:
    path = tmp_path / MUSIQUE_EVAL_FILENAME
    path.write_text('{"id": "a"}\n\n{"id": "b"}\n', encoding="utf-8")
    assert [r["id"] for r in iter_eval_rows(path, expected_sha256=None)] == ["a", "b"]
    path.write_text('{"id": "a"}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        list(iter_eval_rows(path, expected_sha256=None))


# ---------------------------------------------------------------------------
# Resolution inside the pinned snapshot
# ---------------------------------------------------------------------------


def _snapshot_file(hub: Path) -> Path:
    return (
        hub / "datasets--dgslibisey--MuSiQue" / "snapshots" / MUSIQUE_REVISION / MUSIQUE_EVAL_FILENAME
    )


def test_resolve_finds_the_file_in_the_pinned_snapshot(tmp_path: Path) -> None:
    target = _snapshot_file(tmp_path)
    write_jsonl(target, [musique_row("a")])
    assert resolve_eval_file(tmp_path) == target


def test_resolve_refuses_a_missing_file_and_other_revisions(tmp_path: Path) -> None:
    other = tmp_path / "datasets--dgslibisey--MuSiQue" / "snapshots" / ("f" * 40)
    write_jsonl(other / MUSIQUE_EVAL_FILENAME, [musique_row("a")])
    with pytest.raises(FileNotFoundError, match="no fallback"):
        resolve_eval_file(tmp_path)


def test_resolve_honours_hf_hub_cache_then_hf_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = tmp_path / "hub_cache"
    home = tmp_path / "hf_home"
    write_jsonl(_snapshot_file(hub), [musique_row("a")])
    write_jsonl(_snapshot_file(home / "hub"), [musique_row("a")])

    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HOME", str(home))
    assert resolve_eval_file() == _snapshot_file(hub)

    monkeypatch.delenv("HF_HUB_CACHE")
    assert resolve_eval_file() == _snapshot_file(home / "hub")


# ---------------------------------------------------------------------------
# FONTE ÚNICA: the paragraph string is the adapter's
# ---------------------------------------------------------------------------


def test_paragraph_texts_is_the_adapter_function_itself() -> None:
    assert musique_source.paragraph_texts is musique.paragraph_texts


def test_paragraph_texts_equal_the_pool_texts_the_adapter_builds() -> None:
    row = musique_row("2hop__eq", n_paragraphs=20)
    record = musique.build_record(row, split="dev", count_tokens=word_tokens, budget_tokens=2048)
    assert musique_source.paragraph_texts(row) == [chunk.text for chunk in record.pool]


def test_the_public_paragraph_formula_is_unchanged() -> None:
    """The behaviour of the former ``_paragraph_text``: title, ': ', stripped text."""
    assert musique.paragraph_text("Title", "  body text \n") == "Title: body text"


def test_paragraph_texts_never_reads_the_support_label() -> None:
    row = musique_row("2hop__nolabel")
    for paragraph in row["paragraphs"]:
        del paragraph["is_supporting"]
    assert len(musique_source.paragraph_texts(row)) == len(row["paragraphs"])
