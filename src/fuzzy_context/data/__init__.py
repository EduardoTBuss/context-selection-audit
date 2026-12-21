"""Dataset adapters, feature extraction and the ANFIS handoff table."""

from .features import DEGENERATE_SIGNALS
from .records import QuestionRecord
from .tabular import DEFAULT_BUDGETS, columns, describe_table, write_csv

# DECLARED_CONSTANT deliberately NOT re-exported here: fuzzy_context.features
# imports fuzzy_context.data.features, so re-exporting it back created a circular
# import that made `import fuzzy_context.features` fail on its own. Import it from
# fuzzy_context.features, which is where it is defined.
__all__ = [
    "DEFAULT_BUDGETS",
    # Deprecated alias of DECLARED_CONSTANT, kept so the pre-registry scripts
    # still run. The registry is now the single source of truth.
    "DEGENERATE_SIGNALS",
    "QuestionRecord",
    "columns",
    "describe_table",
    "write_csv",
]
