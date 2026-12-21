"""M7 of Item 13: ``scripts/verify_transfer_refit.py``, the gate-6 golden refit.

The fixtures are produced by the FROZEN RUNNERS themselves (Item 11
``run_data_efficiency.main`` and Item 12 ``run_item12_reranker.main`` with the
offline injections their own tests use) on a synthetic cache, so the gate is
checked against artefacts it did not write. The synthetic train split has
exactly 1488 questions - ``gbm_n`` n = 1488 is the whole train split by design
(D3/D10), and at 8 paragraphs per question both GBMs cross the 10k-row
early-stopping threshold, the same regime as the real run (14,830 rows).
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from fuzzy_context.data.cross_encoder_provider import stable_sigmoid
from fuzzy_context.evaluation.splits import SplitManifest, freeze_manifest
from fuzzy_context.experiments.runtime import sha256_file

REPOSITORY = Path(__file__).resolve().parents[1]
N_TRAIN, N_TEST, N_DEV, N_CHUNKS = 1488, 5, 2, 8
COMMIT = "d" * 40


# ---------------------------------------------------------------------------
# Synthetic inputs, written by the frozen runners
# ---------------------------------------------------------------------------


def write_random_cache(path: Path, *, seed: int = 13) -> Path:
    """A cache CSV in the builder's exact column order, with random features."""
    from fuzzy_context.models.features import STATIC_FEATURE_NAMES
    from scripts.build_feature_cache import CACHE_COLUMNS

    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits = ["train"] * N_TRAIN + ["test"] * N_TEST + ["dev"] * N_DEV
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CACHE_COLUMNS))
        writer.writeheader()
        for index, split in enumerate(splits):
            question_id = f"hotpotqa:{split}{index:05d}"
            gold = set(rng.sample(range(N_CHUNKS), 2))
            for position in range(N_CHUNKS):
                features = {name: round(rng.random(), 4) for name in STATIC_FEATURE_NAMES}
                if position in gold:  # a learnable, noisy signal
                    features["relevance"] = round(0.4 + 0.6 * rng.random(), 4)
                writer.writerow(
                    {
                        "question_id": question_id,
                        "split": split,
                        "question": f"which entity links clue {index} and clue {index + 1}",
                        "chunk_id": f"{question_id}#{position:02d}",
                        "pool_index": position,
                        "text": " ".join(
                            f"w{rng.randrange(60)}" for _ in range(rng.randrange(5, 40))
                        ),
                        "token_count": rng.randrange(20, 420),
                        **features,
                        "is_gold": int(position in gold),
                    }
                )
    return path


class _FakeCrossEncoder:
    """Deterministic stand-in honouring the provider contract score = sigmoid(logit)."""

    def __init__(self, hashes: dict[str, str]) -> None:
        self._hashes = hashes

    @property
    def identity(self) -> dict[str, object]:
        return {
            "cross_encoder_model_id": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "cross_encoder_model_revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
            "cross_encoder_config_sha256": self._hashes["config.json"],
            "cross_encoder_weights_sha256": self._hashes["model.safetensors"],
            "cross_encoder_batch_size": 32,
            "cross_encoder_max_length": 512,
        }

    def score_with_logits(self, question: str, texts):
        logits = [((sum(text.encode("utf-8")) % 23) - 11) / 4 for text in texts]
        return logits, [stable_sigmoid(value) for value in logits]


@dataclass(frozen=True)
class Inputs:
    cache: Path
    cache_manifest: Path
    item11_curve: Path
    item11_manifest: Path
    item12_curve: Path
    item12_manifest: Path
    reranker_scores: Path

    def argv(self, out: Path, **override: Path) -> list[str]:
        values = {**self.__dict__, **override}
        return [
            "--cache", str(values["cache"]),
            "--cache-manifest", str(values["cache_manifest"]),
            "--item11-curve", str(values["item11_curve"]),
            "--item11-manifest", str(values["item11_manifest"]),
            "--item12-curve", str(values["item12_curve"]),
            "--item12-manifest", str(values["item12_manifest"]),
            "--reranker-scores", str(values["reranker_scores"]),
            "--out", str(out),
        ]


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> Inputs:
    import scripts.run_data_efficiency as item11
    import scripts.run_item12_reranker as item12
    from fuzzy_context.experiments.feature_cache import load_pools

    root = tmp_path_factory.mktemp("item13_refit")
    cache = write_random_cache(root / "cache" / "hotpotqa_feature_cache.csv")
    cache_manifest = root / "cache" / "manifest.json"
    cache_manifest.write_text(
        json.dumps({"sha256": {cache.name: sha256_file(cache)}}), encoding="utf-8"
    )

    # Item 11: more cells than the gate reads (gbm_n n=10, logistic_n n=1488),
    # so the streaming filter is exercised too.
    item11_out = root / "data_efficiency"
    assert item11.main(
        [
            "--cache", str(cache),
            "--out", str(item11_out),
            "--arms", "logistic_n", "gbm_n",
            "--n-grid", "10", "1488",
            "--seeds", "11", "12", "13", "14", "15",
        ]
    ) == 0

    pools = load_pools(cache, splits=["train", "test"])
    assignments = {
        f"hotpotqa:{split}{index:05d}": split
        for index, split in enumerate(
            ["train"] * N_TRAIN + ["test"] * N_TEST + ["dev"] * N_DEV
        )
    }
    splits = freeze_manifest(
        SplitManifest(
            dataset_id="hotpotqa",
            dataset_revision="synthetic-item13",
            salt="item13-refit",
            ratios={"train": 0.5, "dev": 0.2, "test": 0.3},
            assignments=assignments,
        ),
        root / "splits.json",
    )
    snapshot = root / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_bytes(b'{"synthetic": true}\n')
    (snapshot / "model.safetensors").write_bytes(b"synthetic weights")
    hashes = {name: sha256_file(snapshot / name) for name in ("config.json", "model.safetensors")}
    item12_out = root / "reranker"
    assert item12.main(
        [
            "--cache", str(cache),
            "--cache-manifest", str(cache_manifest),
            "--splits", str(splits),
            "--out", str(item12_out),
        ],
        scorer_factory=lambda: _FakeCrossEncoder(hashes),
        repository=REPOSITORY,
        environment_factory=lambda: {
            "python": "synthetic",
            "platform": "synthetic",
            "packages": {},
            "git_commit": COMMIT,
            "git_dirty": True,
        },
        snapshot_resolver=lambda _model, _revision: snapshot,
        runtime_versions_factory=lambda: {"torch_version": "synthetic"},
        tracked_dirty_checker=lambda _repository: False,
        expected_census=item12.RunCensus(
            train_questions=N_TRAIN,
            test_questions=N_TEST,
            train_pairs=sum(len(p.chunk_ids) for p in pools if p.split == "train"),
            test_pairs=sum(len(p.chunk_ids) for p in pools if p.split == "test"),
        ),
        expected_model_hashes=hashes,
        head_commit_resolver=lambda _repository: COMMIT,
    ) == 0

    return Inputs(
        cache=cache,
        cache_manifest=cache_manifest,
        item11_curve=item11_out / "curve.csv",
        item11_manifest=item11_out / "manifest.json",
        item12_curve=item12_out / "curve.csv",
        item12_manifest=item12_out / "manifest.json",
        reranker_scores=item12_out / "reranker_scores.csv",
    )


def _gate(argv: list[str]) -> int:
    from scripts.verify_transfer_refit import main

    return main(argv)


def _rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_rows(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def _rehash(manifest: Path, target: Path, *keys: str, value: str) -> Path:
    """A copy of ``manifest`` whose recorded hash at ``keys`` is ``value``."""
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    node = payload
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# PASS, FAIL, refusal
# ---------------------------------------------------------------------------


def test_the_refit_reproduces_the_runner_curves_exactly(inputs: Inputs, tmp_path: Path) -> None:
    out = tmp_path / "refit_golden.json"
    assert _gate(inputs.argv(out)) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["PASS"] is True
    groups = {group["group"]: group for group in report["groups"]}
    # 6 Item-11 cells + 1 Item-12 GBM, per budget.
    assert len(groups) == 7 * 4
    assert "logistic_n:n=10:seed=15:budget=2048" in groups
    assert "gbm_n:n=1488:seed=11:budget=256" in groups
    assert "reranker_plus_supervised:budget=1024" in groups
    assert not any(key.startswith("gbm_n:n=10:") for key in groups)
    for group in groups.values():
        assert group["n_compared"] == N_TEST and group["n_divergent"] == 0
        assert group["identity_matches_manifest"] is True
    assert report["totals"]["rows_compared"] == 28 * N_TEST
    assert report["census"] == {"train_questions": N_TRAIN, "test_questions": N_TEST}
    assert set(report["inputs"]) >= {"cache", "item11_curve", "item12_curve", "reranker_scores"}
    # Both GBMs ran in the real run's regime: early stopping on (> 10k rows).
    manifest12 = json.loads(inputs.item12_manifest.read_text(encoding="utf-8"))
    assert manifest12["gbm_fits"]["256"]["early_stopping_auto_threshold_crossed"] is True


def test_a_forged_divergence_fails_the_gate(inputs: Inputs, tmp_path: Path) -> None:
    # Item 11: one recall moved.  Item 12: one row deleted.
    header11, rows11 = _rows(inputs.item11_curve)
    target = next(
        row for row in rows11 if row["cell_id"] == "logistic_n:n=10:seed=13:budget=512"
    )
    target["gold_recall"] = "0.0" if float(target["gold_recall"]) > 0 else "1.0"
    forged11 = tmp_path / "curve11.csv"
    _write_rows(forged11, header11, rows11)

    header12, rows12 = _rows(inputs.item12_curve)
    dropped = next(
        row for row in rows12
        if row["arm"] == "reranker_plus_supervised" and row["budget_tokens"] == "2048"
    )
    forged12 = tmp_path / "curve12.csv"
    _write_rows(forged12, header12, [row for row in rows12 if row is not dropped])

    # The forger also rewrites the manifests, so the hash check passes and the
    # CONTENT comparison is what has to catch it.
    manifest11 = _rehash(
        inputs.item11_manifest, tmp_path / "m11.json", "sha256", "curve.csv",
        value=sha256_file(forged11),
    )
    manifest12 = _rehash(
        inputs.item12_manifest, tmp_path / "m12.json", "outputs", "curve.csv", "sha256",
        value=sha256_file(forged12),
    )
    out = tmp_path / "refit_golden.json"
    argv = inputs.argv(
        out,
        item11_curve=forged11,
        item11_manifest=manifest11,
        item12_curve=forged12,
        item12_manifest=manifest12,
    )
    assert _gate(argv) == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["PASS"] is False
    failed = {group["group"]: group for group in report["groups"] if not group["pass"]}
    assert set(failed) == {
        "logistic_n:n=10:seed=13:budget=512",
        "reranker_plus_supervised:budget=2048",
    }
    moved = failed["logistic_n:n=10:seed=13:budget=512"]
    assert moved["n_divergent"] == 1
    assert moved["examples"][0]["question_id"] == target["question_id"]
    assert moved["examples"][0]["recorded"]["gold_recall"] == target["gold_recall"]
    missing = failed["reranker_plus_supervised:budget=2048"]
    assert missing["n_missing_in_curve"] == 1 and missing["n_divergent"] == 1
    assert missing["examples"][0]["recorded"] is None
    assert report["totals"]["rows_divergent"] == 2


@pytest.mark.parametrize(
    "field", ["cache", "item11_curve", "item12_curve", "reranker_scores"]
)
def test_an_input_whose_hash_differs_from_its_manifest_is_refused(
    inputs: Inputs, tmp_path: Path, field: str
) -> None:
    original: Path = getattr(inputs, field)
    tampered = tmp_path / original.name
    shutil.copyfile(original, tampered)
    with tampered.open("ab") as handle:
        handle.write(b"\n")
    out = tmp_path / "refit_golden.json"
    with pytest.raises(SystemExit, match=f"refusing gate 6: {field}"):
        _gate(inputs.argv(out, **{field: tampered}))
    assert not out.exists(), "a refused gate must not publish a verdict"


def test_an_incomplete_run_manifest_is_refused(inputs: Inputs, tmp_path: Path) -> None:
    manifest = _rehash(inputs.item12_manifest, tmp_path / "m12.json", "status", value="running")
    out = tmp_path / "refit_golden.json"
    with pytest.raises(SystemExit, match="not 'completed'"):
        _gate(inputs.argv(out, item12_manifest=manifest))
    assert not out.exists()


def test_duplicated_rows_are_counted_not_silently_merged(tmp_path: Path) -> None:
    from scripts.verify_transfer_refit import compare_group, read_recorded

    header = ["arm", "budget_tokens", "in_family", "question_id", "gold_recall",
              "selected_tokens", "n_selected"]
    row = {"arm": "x", "budget_tokens": "256", "in_family": "1", "question_id": "q1",
           "gold_recall": "0.5", "selected_tokens": "200", "n_selected": "2"}
    path = tmp_path / "curve.csv"
    _write_rows(path, header, [row, {**row, "arm": "skip"}, row])
    recorded, duplicates = read_recorded(
        path, header, lambda r: "g" if r["arm"] == "x" else None
    )
    assert recorded == {"g": {"q1": ("0.5", "200", "2")}} and duplicates == {"g": 1}
    result = compare_group(
        "g", 256, recorded["g"], {"q1": (0.5, 200, 2)},
        duplicates=1, recorded_identity={"a": 1}, identity={"a": 1},
    )
    assert result["n_divergent"] == 0 and result["pass"] is False
