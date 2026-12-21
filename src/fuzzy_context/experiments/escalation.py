"""The escalation ledger: "STOP AND REPORT" as an artefact, not as a crash.

Section 6.5 says that if the feature count passes what a human can write rules
for, the agent stops and reports, and the strategy (clustering, sparse
partition, ANFIS) is a decision for Eduardo and Juliano. ``rule_base_for``
already enforces that by raising ``NotImplementedError``.

Raising is right inside a library and wrong inside a grid. A grid that dies on
its first unapproved cell produces nothing; a grid that silently skips the cell
produces a curve with an invisible hole. So the grid catches the escalation and
WRITES IT DOWN, with the feature set, its size and the grid size a full
partition would need.

That ledger is a RESULT. It is the measured location of the boundary in section
6.1 - the one ``analysis/feasibility.py`` predicts from declared ceilings - and
the two are meant to be compared. A ledger entry is not a failure report.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fuzzy_context.engine.fuzzy_rules import grid_rule_count, rule_base_for


@dataclass(frozen=True, slots=True)
class EscalationEntry:
    """One feature set that has no approved hand-written rule base."""

    feature_names: tuple[str, ...]
    reason: str
    subset_name: str = ""
    n_terms: int = 3

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def full_grid_rules(self) -> int:
        """Rules a complete partition over this set would need. The ceiling."""
        return grid_rule_count(self.n_features, self.n_terms)

    def describe(self) -> dict[str, object]:
        return {
            "subset_name": self.subset_name,
            "features": list(self.feature_names),
            "n_features": self.n_features,
            "n_terms_per_feature": self.n_terms,
            "full_grid_rules": self.full_grid_rules,
            "reason": self.reason,
            "decision_owner": "Eduardo and Juliano (section 6.5)",
        }


@dataclass
class EscalationLedger:
    """Every cell the grid could not run with a hand-written rule base."""

    entries: list[EscalationEntry] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    def try_rule_base(self, feature_names: Sequence[str], *, subset_name: str = ""):
        """The approved rule base for this set, or None with a ledger entry.

        Returning ``None`` instead of re-raising is the whole point: the caller
        runs the arms it can and records the arm it cannot, in one pass.
        """
        names = tuple(feature_names)
        try:
            return rule_base_for(names)
        except NotImplementedError as escalation:
            self.entries.append(
                EscalationEntry(
                    feature_names=names,
                    reason=str(escalation),
                    subset_name=subset_name,
                )
            )
            return None

    def smallest_escalated(self) -> int | None:
        """Size of the smallest feature set that had to escalate.

        This is the MEASURED boundary, to be read against the PREDICTED one in
        ``analysis/feasibility.py``. If they disagree, the prediction was wrong
        and the measurement wins.
        """
        if not self.entries:
            return None
        return min(entry.n_features for entry in self.entries)

    def describe(self) -> dict[str, object]:
        by_size: dict[int, int] = {}
        for entry in self.entries:
            by_size[entry.n_features] = by_size.get(entry.n_features, 0) + 1
        return {
            "n_escalations": len(self.entries),
            "smallest_escalated_feature_count": self.smallest_escalated(),
            "escalations_by_feature_count": dict(sorted(by_size.items())),
            "note": (
                "A hand-written rule base exists for exactly one feature set: the "
                "core five. Every other set in the grid escalates BY DESIGN "
                "(section 6.5). This ledger is the measured boundary, not an error log."
            ),
            "entries": [entry.describe() for entry in self.entries],
        }

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.describe(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return target
