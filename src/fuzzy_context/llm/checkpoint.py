"""Durable batch journal and append-only CSV; no automatic uncertain retries.

A request is fsynced before generation. Its raw response is committed before
scoring. A request without a response is deliberately NOT replayed: a process
can die after generation but before persisting it, and no local file protocol
can prove whether that call was paid. OS locks prevent concurrent writers and
are released by the OS even when the worker is killed.
"""

from __future__ import annotations

import csv
import io
import json
import os
from contextlib import contextmanager
from pathlib import Path

from fuzzy_context.experiments.runtime import write_json

from .identity import sha256_mapping


CSV_FIELDS = (
    "question_id", "dataset_id", "split", "budget_tokens", "selector",
    # exact_match / token_f1 / containment are three readings of the SAME answer
    # and are always emitted together. refused is NOT an accuracy: it is a
    # selector failure (the context lacked the answer), while a confident wrong
    # answer is a model failure, and merging them hides which one the harness caused.
    "prediction", "gold_answer", "exact_match", "token_f1", "containment",
    "refused", "gold_paragraph_recall",
    "n_selected", "context_tokens", "prompt_tokens", "completion_tokens", "batch_id",
)


class UncertainBatchError(RuntimeError):
    """A reserved batch has no durable response; retry would risk double payment."""


def atomic_json(payload: dict, path: Path) -> None:
    """Reuse the canonical writer, then flush and replace on the same filesystem."""
    temporary = path.with_name(path.name + ".tmp")
    write_json(payload, temporary)
    with temporary.open("r+b") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def create_sealed(payload: dict, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"immutable checkpoint already exists: {path}")
    atomic_json({"sha256": sha256_mapping(payload), "payload": payload}, path)


def read_sealed(path: Path) -> dict:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    payload = envelope["payload"]
    if envelope["sha256"] != sha256_mapping(payload):
        raise ValueError(f"checkpoint digest mismatch: {path}")
    return payload


@contextmanager
def run_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".runner.lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"another runner owns {directory}") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def append_missing_rows(path: Path, rows: list[dict]) -> None:
    """Recover an interrupted export from raw responses without repeating calls.

    Existing BYTES must be an exact prefix of the journal-derived CSV. This
    also repairs a process killed inside a row (or a UTF-8 character) by adding
    only the missing suffix; no already-written byte is replaced.
    """
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    expected = buffer.getvalue().encode("utf-8")
    existing = path.read_bytes() if path.exists() else b""
    if not expected.startswith(existing):
        raise ValueError(f"CSV differs from durable responses: {path}")
    if existing == expected:
        return
    with path.open("ab") as handle:
        handle.write(expected[len(existing):])
        handle.flush()
        os.fsync(handle.fileno())


class BatchJournal:
    def __init__(self, directory: Path, run: dict, plan: dict, batch_size: int):
        self.directory = directory
        self.tasks = plan["tasks"]
        self.batch_size = batch_size
        self.run_sha256 = sha256_mapping(run)
        self.batches = directory / "batches"
        self.batches.mkdir(exist_ok=True)
        path = directory / "plan.json"
        payload = {"run": run, "run_sha256": self.run_sha256, **plan}
        if path.exists():
            if read_sealed(path) != payload:
                raise ValueError("resume identity/input/config mismatch; use a separate output directory")
        else:
            if any(self.batches.iterdir()) or (directory / "results.csv").exists():
                raise ValueError("orphan checkpoints without plan.json")
            create_sealed(payload, path)

    def request(self, index: int) -> dict:
        start = index * self.batch_size
        tasks = self.tasks[start:start + self.batch_size]
        return {"run_sha256": self.run_sha256, "batch_id": index,
                "start": start, "count": len(tasks),
                "keys": [[t["question_id"], t["budget_tokens"]] for t in tasks]}

    @property
    def n_batches(self) -> int:
        return (len(self.tasks) + self.batch_size - 1) // self.batch_size

    def path(self, index: int, kind: str) -> Path:
        return self.batches / f"{index:06d}.{kind}.json"

    def load(self) -> tuple[list[dict], list[dict], int]:
        responses, pending = [], []
        used = 0
        gap = False
        expected_paths = set()
        for index in range(self.n_batches):
            request_path = self.path(index, "request")
            response_path = self.path(index, "response")
            expected_paths.update((request_path, response_path))
            if not request_path.exists():
                gap = True
                if response_path.exists():
                    raise ValueError("response without reserved request")
                continue
            if gap or pending:
                raise ValueError("noncontiguous batch journal")
            request = read_sealed(request_path)
            if request != self.request(index):
                raise ValueError("batch request does not match plan")
            used += request["count"]
            if response_path.exists():
                response = read_sealed(response_path)
                if response["request"] != request or len(response["generations"]) != request["count"]:
                    raise ValueError("batch response does not match request")
                responses.append(response)
            else:
                pending.append(request)
        if set(self.batches.glob("*.json")) - expected_paths:
            raise ValueError("unexpected batch files")
        return responses, pending, used

    def reserve(self, index: int) -> dict:
        request = self.request(index)
        create_sealed(request, self.path(index, "request"))
        return request

    def complete(self, index: int, response: dict) -> None:
        create_sealed(response, self.path(index, "response"))
