"""Unpack the raw results and check every released file against its recorded SHA-256.

    python reproduce/verify.py

Uses only the standard library. Exits non-zero on the first kind of mismatch found.
"""
from __future__ import annotations

import hashlib
import json
import lzma
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def unpack() -> None:
    for packed in sorted(ART.rglob("*.csv.xz")):
        target = packed.with_suffix("")
        if not target.exists():
            partial = target.with_suffix(".part")
            with lzma.open(packed) as src, partial.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            partial.replace(target)


def expected() -> list[tuple[Path, str, str]]:
    """(file, recorded hash, where the hash was recorded)."""
    out = []
    m11 = load(ART / "data_efficiency/manifest.json")
    m12 = load(ART / "reranker/manifest.json")
    m13 = load(ART / "musique_transfer/manifest.json")
    m6 = load(ART / "confound/manifest.json")
    for name, digest in m11["sha256"].items():
        out.append((ART / "data_efficiency" / name, digest, "Item 11 run manifest"))
    for name, record in m12["outputs"].items():
        out.append((ART / "reranker" / name, record["sha256"], "Item 12 run manifest"))
    for name, record in m13["outputs"].items():
        digest = record["sha256"] if isinstance(record, dict) else record
        out.append((ART / "musique_transfer" / name, digest, "Item 13 run manifest"))
    for name, digest in m6["artifact_sha256"].items():
        out.append((ART / "confound" / name, digest, "Item 6 run manifest"))
    for item, manifest in (("Item 11", m11), ("Item 12", m12), ("Item 13", m13)):
        for name, record in manifest["normative_documents"].items():
            out.append((ROOT / name, record["sha256"], f"{item} run manifest (preregistration)"))
    for record in load(ROOT / "docs/preregistration_index.json")["documents"]:
        out.append((ROOT / record["file"], record["sha256"], "preregistration index"))
    return out


def main() -> int:
    unpack()
    failures = 0
    for path, digest, source in expected():
        ok = path.exists() and sha256(path) == digest
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {path.relative_to(ROOT).as_posix()}  [{source}]")
    print(f"\n{failures} mismatch(es)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
