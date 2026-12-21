"""Run the local LLM evaluation CLI from this checkout, even with another editable install."""

from pathlib import Path
import sys

# Bridge worktrees must never import the coordinator's editable checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fuzzy_context.llm.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
