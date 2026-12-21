"""Freeze the per-question split of a dataset and write its hashed manifest.

Item 9. The guardrails in ``evaluation/protocol.py`` already refuse a question
that crosses splits; what was missing was the frozen answer to "which split".

    python scripts/freeze_splits.py --dataset hotpotqa
    python scripts/freeze_splits.py --dataset hotpotqa --limit 1000 --out artifacts/splits

Run it ONCE per dataset. It refuses to overwrite an existing manifest, because a
split that can be regenerated after seeing a result is not frozen.

The assignment reads question IDENTITY only - never the text, never a feature,
never the gold set - so it cannot stratify the evaluation by difficulty.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

from fuzzy_context.data.hotpotqa import DATASET_ID as HOTPOTQA_ID
from fuzzy_context.evaluation import build_manifest, freeze_manifest
from fuzzy_context.experiments.runtime import environment, sha256_file, write_json

# The cached revision of the HotpotQA snapshot every number so far came from.
# Recorded, not guessed: a split frozen against one revision does not transfer
# to another, and the manifest has to say which one it belongs to.
HOTPOTQA_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"

# Declared on 2026-09-19. Changing it reshuffles every question, so it goes in
# the manifest and any change needs a dated note saying why.
DEFAULT_SALT = "fuzzy-context-harness/p1/2026-09-19"

SOURCES = {
    HOTPOTQA_ID: {
        "repository": "hotpotqa/hotpot_qa",
        "configuration": "distractor",
        "split": "validation",
        "revision": HOTPOTQA_REVISION,
    }
}


def hotpotqa_question_ids(limit: int | None) -> list[str]:
    """Identities only. The adapter is not run, so no feature is ever computed."""
    from datasets import load_dataset

    source = SOURCES[HOTPOTQA_ID]
    rows = load_dataset(source["repository"], source["configuration"], split=source["split"])
    ids = [f"{HOTPOTQA_ID}:{row_id}" for row_id in rows["id"]]
    return ids if limit is None else ids[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(SOURCES), default=HOTPOTQA_ID)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--salt", default=DEFAULT_SALT)
    parser.add_argument("--out", default="artifacts/splits")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Refreeze an existing split. Requires a dated note in the handoff saying why.",
    )
    args = parser.parse_args()

    source = SOURCES[args.dataset]
    question_ids = hotpotqa_question_ids(args.limit)
    manifest = build_manifest(
        question_ids,
        dataset_id=args.dataset,
        dataset_revision=source["revision"],
        salt=args.salt,
    )

    out = Path(args.out)
    path = out / f"{args.dataset}_splits.json"
    freeze_manifest(manifest, path, overwrite=args.overwrite)

    write_json(
        {
            "frozen_manifest": path.name,
            "manifest_sha256": sha256_file(path),
            "digest_of_assignments": manifest.digest,
            "source": source,
            "n_questions": len(question_ids),
            "counts": manifest.counts,
            "limit_applied": args.limit,
            "supervision_note": (
                "Labels consumed by any calibrator must come from 'train' only, and "
                "they count against the supervision budget of section 44.3."
            ),
            "environment": environment(),
        },
        out / f"{args.dataset}_splits_manifest.json",
    )

    print(f"frozen: {path}")
    print(f"counts: {manifest.counts}")
    print(f"digest: {manifest.digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
