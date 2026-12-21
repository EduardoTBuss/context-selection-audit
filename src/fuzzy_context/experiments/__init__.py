"""Experiment designs: which cells exist, and why. No I/O lives here.

Keeping the design separate from the run is what lets the design be tested
offline in milliseconds, and it is what keeps a pre-registered grid from being
quietly edited inside a script.
"""

from .confound_grid import (
    CONTROL_BUDGETS,
    FAMILY_BUDGETS,
    SeriesACell,
    SeriesBCell,
    series_a_cells,
    series_b_cells,
)
from .escalation import EscalationEntry, EscalationLedger

__all__ = [
    "CONTROL_BUDGETS",
    "FAMILY_BUDGETS",
    "EscalationEntry",
    "EscalationLedger",
    "SeriesACell",
    "SeriesBCell",
    "series_a_cells",
    "series_b_cells",
]
