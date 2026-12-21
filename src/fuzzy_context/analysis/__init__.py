"""Diagnostic instrumentation. Read-only wrappers around the production engine.

Nothing here changes the 20-rule base or any selector. These are probes used to
answer "which features and which rules actually drive the decision", which is a
measurement question, not a design change.
"""

from .ablation import ABLATABLE_FEATURES, AblatedEngine, CountingEngine, NEUTRAL_VALUE

__all__ = [
    "ABLATABLE_FEATURES",
    "AblatedEngine",
    "CountingEngine",
    "NEUTRAL_VALUE",
]
