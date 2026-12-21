"""Freeze the item-13 MuSiQue evaluation manifest (F4a, M2).

    python scripts/freeze_musique_eval.py
    python scripts/freeze_musique_eval.py --out artifacts/musique_eval \
        --excluded-from artifacts/musique/musique_features.csv

Run it ONCE, after the pre-registration is frozen. It refuses to overwrite.

It reads the declared file (``musique_ans_v1.0_dev.jsonl`` of the pinned
snapshot; the loader refuses any other, the train file included) and touches
only the ``id`` of each row. The 50 burned questions come from the
``question_id`` column of the item-5 exploration table. Output:

    <out>/manifest.json             the frozen, digest-verified manifest
    <out>/freeze_provenance.json    environment, input hashes, sanity facts
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from fuzzy_context.data.musique_source import eval_file_sha256, resolve_eval_file
from fuzzy_context.evaluation.frozen import refuse_existing
from fuzzy_context.evaluation.musique_eval import (
    MANIFEST_FILENAME,
    build_eval_manifest,
    eval_question_ids,
    freeze_eval_manifest,
    read_excluded_ids,
)
from fuzzy_context.experiments.runtime import (
    sha256_file,
    snapshot_environment_at_start,
    write_json,
)

DEFAULT_OUT = "artifacts/musique_eval"
DEFAULT_EXCLUDED_FROM = "artifacts/musique/musique_features.csv"
PROVENANCE_FILENAME = "freeze_provenance.json"
# Pre-registration 3.1: the 50 questions inspected on 2026-09-19.
DECLARED_EXCLUDED = 50


def freeze(
    *,
    out_dir: Path,
    excluded_from: Path,
    eval_file: Path,
    expected_excluded: int,
    environment: dict[str, object],
) -> dict[str, object]:
    """Build, check and write both files. Nothing is written if a check fails."""
    manifest_path = out_dir / MANIFEST_FILENAME
    provenance_path = out_dir / PROVENANCE_FILENAME
    for target in (manifest_path, provenance_path):
        refuse_existing(target, f"{target} exists; the item-13 manifest is frozen once")

    excluded = read_excluded_ids(excluded_from)
    if len(excluded) != expected_excluded:
        raise ValueError(
            f"{excluded_from} lists {len(excluded)} distinct questions, "
            f"expected {expected_excluded}"
        )
    source_sha256 = eval_file_sha256(eval_file)
    question_ids = eval_question_ids(eval_file, expected_sha256=source_sha256)
    manifest = build_eval_manifest(
        question_ids, excluded=excluded, source_sha256=source_sha256
    )

    freeze_eval_manifest(manifest, manifest_path)
    provenance = {
        "frozen_manifest": manifest_path.name,
        "manifest_sha256": sha256_file(manifest_path),
        "digest_of_manifest": manifest.digest,
        "source_file": {"path": str(eval_file), "sha256": source_sha256},
        "excluded_from": {"path": str(excluded_from), "sha256": sha256_file(excluded_from)},
        "counts": manifest.counts,
        # Pre-registration 3.1 states the burned 50 are the first 50 of the file.
        # Recorded as a checked fact, not assumed.
        "excluded_are_the_first_rows_of_the_file": (
            set(question_ids[: len(excluded)]) == set(excluded)
        ),
        "environment_at_start": environment,
    }
    write_json(provenance, provenance_path)
    return provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--excluded-from", default=DEFAULT_EXCLUDED_FROM)
    parser.add_argument(
        "--musique-file",
        default=None,
        help="Explicit path to musique_ans_v1.0_dev.jsonl (default: the pinned snapshot).",
    )
    parser.add_argument("--hub-cache", default=None)
    parser.add_argument("--expected-excluded", type=int, default=DECLARED_EXCLUDED)
    args = parser.parse_args()

    environment = snapshot_environment_at_start()
    eval_file = (
        Path(args.musique_file)
        if args.musique_file
        else resolve_eval_file(None if args.hub_cache is None else Path(args.hub_cache))
    )
    provenance = freeze(
        out_dir=Path(args.out),
        excluded_from=Path(args.excluded_from),
        eval_file=eval_file,
        expected_excluded=args.expected_excluded,
        environment=environment,
    )
    print(json.dumps({k: v for k, v in provenance.items() if k != "environment_at_start"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
