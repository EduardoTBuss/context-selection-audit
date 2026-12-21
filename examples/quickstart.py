"""Small synthetic comparison; not a benchmark or contrafactual detector."""

import json
from dataclasses import asdict

from fuzzy_context.schemas import CandidateChunk, ContextBudget
from fuzzy_context.selectors.adaptive_fuzzy_selector import AdaptiveFuzzySelector
from fuzzy_context.selectors.baseline_topk import BaselineTopKSelector


def main() -> None:
    # Counts are fixture values. Real callers must use the model tokenizer.
    pool = [
        CandidateChunk(
            chunk_id="unreliable", text="Unverified claim about the answer.",
            token_count=10,
            features={"relevance": .99, "reliability": .05, "recency": .8,
                      "redundancy": 0.0, "token_cost": .5}, question_id="synthetic-q1", dataset_id="demo",
        ),
        CandidateChunk(
            chunk_id="primary", text="Reliable evidence for the first step.",
            token_count=10,
            features={"relevance": .95, "reliability": .95, "recency": .8,
                      "redundancy": 0.0, "token_cost": .5}, question_id="synthetic-q1", dataset_id="demo",
        ),
        CandidateChunk(
            chunk_id="support", text="Independent information connecting the second fact.",
            token_count=10,
            features={"relevance": .85, "reliability": .95, "recency": .8,
                      "redundancy": 0.0, "token_cost": .5}, question_id="synthetic-q1", dataset_id="demo",
        ),
    ]
    budget = ContextBudget(max_tokens=20)
    results = {
        "topk": asdict(BaselineTopKSelector().select(pool, budget)),
        "fuzzy": asdict(AdaptiveFuzzySelector().select(pool, budget)),
    }
    print(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
