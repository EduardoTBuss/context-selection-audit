"""Checkpointed LLM evaluation, independent of model size and hardware."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from fuzzy_context.data.records import QuestionRecord
from fuzzy_context.evaluation.splits import SplitManifest
from fuzzy_context.experiments.runtime import environment, sha256_file

from .checkpoint import (
    BatchJournal, UncertainBatchError, append_missing_rows, atomic_json,
    create_sealed, run_lock,
)
from .executor import CallBudgetExceeded, Generation, LlmExecutor
from .planning import EvalConfig, prepare_plan, score_generation


def run_evaluation(
    records: Sequence[QuestionRecord], *, split_manifest: SplitManifest,
    config: EvalConfig, executor: LlmExecutor, out: str | Path,
    dry_run: bool = False, provenance: dict | None = None,
) -> dict:
    """Plan before loading weights; resume from durable responses, never guesses.

    ``max_calls`` is the executor's explicit CallBudget, for the WHOLE run,
    including earlier invocations. Dry runs share the same plan as live runs.
    A changed identity, batch size, input, or code digest needs another directory.
    """
    if type(executor.budget.limit) is not int or executor.budget.limit < 1:
        raise ValueError("max_calls must be a positive integer")
    plan = prepare_plan(records, split_manifest, config, executor.identity)
    directory = Path(out)
    # What goes into the SEALED payload is the run's IDENTITY - anything that can
    # change an output. Two deliberate exclusions, each a bug fix:
    #
    # 1. ``max_calls`` is OPERATIONAL, not identity. It can only cause a refusal;
    #    it can never change a generated token. Sealing it broke the main reason
    #    resume exists: "the budget ran out, raise the cap and continue" was
    #    rejected as an identity mismatch. The cap still travels into the
    #    manifest, where it is a record rather than a constraint on resuming.
    #
    # 2. The split manifest enters by its DIGEST, not by its 7 405 assignments.
    #    The digest already pins the split exactly - that is what
    #    ``load_manifest`` verifies - so embedding the whole map made plan.json
    #    420 KB for a two-question run and added nothing a reader could check
    #    that the digest does not.
    run = {
        "format_version": 1, "identity": executor.identity.describe(),
        "configuration": config.describe(),
        "split_manifest": {
            "dataset_id": split_manifest.dataset_id,
            "dataset_revision": split_manifest.dataset_revision,
            "salt": split_manifest.salt,
            "digest_sha256": split_manifest.digest,
            "counts": split_manifest.counts,
        },
        "executor_class": f"{type(executor).__module__}.{type(executor).__qualname__}",
        "provenance": provenance or {},
    }
    with run_lock(directory):
        journal = BatchJournal(directory, run, plan, config.batch_size)
        responses, pending, used = journal.load()
        if executor.budget.used not in (0, used):
            raise ValueError("executor budget includes calls outside this journal")
        if used > executor.budget.limit:
            raise CallBudgetExceeded("journal calls exceed the declared cap")
        executor.budget.used = used
        current_environment = environment()
        if not (directory / "environment.json").exists():
            create_sealed(current_environment, directory / "environment.json")
        example = executor.identity.prompt_template.format(
            question=plan["tasks"][0]["question"], context=plan["tasks"][0]["context"],
        )
        example_path = directory / "example_prompt.txt"
        if example_path.exists():
            if example_path.read_text(encoding="utf-8") != example:
                raise ValueError("example prompt differs from the immutable plan")
        else:
            example_path.write_text(example, encoding="utf-8")

        rows: list[dict] = []
        for response in responses:
            rows.extend(_score_batch(response, journal, executor, split_manifest, config))
        append_missing_rows(directory / "results.csv", rows)

        def save_manifest(status: str, error: str | None = None) -> dict:
            # Reconcile durable reservations even after an exception. Never call
            # a failed generation "incorrect", and never reset the spent count.
            observed, unresolved, reserved = journal.load()
            artifact_paths = [directory / "plan.json", directory / "environment.json",
                              example_path, directory / "results.csv"]
            artifact_paths.extend(sorted(journal.batches.glob("*.json")))
            observed_resolved = [r["resolved"] for r in observed]
            payload = {
                "purpose": "Data production only; NOT a scientific result.",
                "status": status, "error": error, "dry_run": dry_run,
                "run_sha256": journal.run_sha256, **run,
                "n_questions": len(records), "planned_calls": len(plan["tasks"]),
                "completed_calls": sum(r["request"]["count"] for r in observed),
                "new_calls_needed": len(plan["tasks"]) - reserved,
                "fits_call_budget": len(plan["tasks"]) <= executor.budget.limit,
                "budget": {"limit": executor.budget.limit, "used": reserved,
                           "remaining": executor.budget.limit - reserved},
                "unresolved_batches": unresolved,
                "resolved": observed_resolved[-1] if observed_resolved else {},
                "resolved_note": "Observed by executor; empty when no model was loaded.",
                "batches": [{"batch_id": r["request"]["batch_id"],
                             "calls": r["request"]["count"],
                             "elapsed_seconds": r["elapsed_seconds"],
                             "resolved": r["resolved"]} for r in observed],
                "environment_current_invocation": current_environment,
                "metric_note": "Gold recall, exact match and refusal are separate columns.",
                "artifact_sha256": {p.relative_to(directory).as_posix(): sha256_file(p)
                                    for p in artifact_paths},
            }
            atomic_json(payload, directory / "manifest.json")
            # A manifest cannot contain its own digest; keep a sidecar instead.
            (directory / "manifest.sha256").write_text(
                sha256_file(directory / "manifest.json") + "  manifest.json\n", encoding="utf-8",
            )
            return payload

        save_manifest("dry_run" if dry_run else "ready")
        if dry_run:
            return save_manifest("dry_run")
        if pending:
            save_manifest("blocked_uncertain_batch")
            raise UncertainBatchError(
                f"batch {pending[0]['batch_id']} has reserved calls without a durable response: "
                f"{pending[0]['keys']}. Automatic retry refused to prevent double payment."
            )
        if len(plan["tasks"]) > executor.budget.limit:
            save_manifest("blocked_call_budget")
            raise CallBudgetExceeded(
                f"plan requires {len(plan['tasks'])} calls, --max-calls is {executor.budget.limit}"
            )
        try:
            for index in range(len(responses), journal.n_batches):
                request = journal.reserve(index)
                tasks = plan["tasks"][request["start"]:request["start"] + request["count"]]
                items = [(t["question_id"], t["question"], t["context"]) for t in tasks]
                started = time.perf_counter()
                generate_batch = getattr(executor, "generate_batch", None)
                if generate_batch is not None:
                    generations = generate_batch(items, batch_size=config.batch_size)
                else:
                    # RecordingExecutor's public single-call API stays unchanged.
                    generations = [executor.generate(*item) for item in items]
                response = {
                    "request": request, "generations": [asdict(g) for g in generations],
                    "elapsed_seconds": time.perf_counter() - started,
                    "resolved": dict(getattr(executor, "resolved", {})),
                }
                # Durable raw output comes BEFORE validation/scoring/CSV export.
                journal.complete(index, response)
                if executor.budget.used != request["start"] + request["count"]:
                    raise ValueError("executor did not honour the shared CallBudget")
                rows.extend(_score_batch(response, journal, executor, split_manifest, config))
                append_missing_rows(directory / "results.csv", rows)
                save_manifest("running")
        except BaseException as error:
            save_manifest("interrupted", f"{type(error).__name__}: {error}")
            raise
        return save_manifest("complete")


def _score_batch(response, journal, executor, split_manifest, config) -> list[dict]:
    request = response["request"]
    tasks = journal.tasks[request["start"]:request["start"] + request["count"]]
    if len(response["generations"]) != len(tasks):
        raise ValueError("executor returned the wrong number of generations")
    return [score_generation(task, Generation(**raw), identity=executor.identity,
                             manifest=split_manifest, config=config,
                             batch_id=request["batch_id"])
            for task, raw in zip(tasks, response["generations"], strict=True)]
