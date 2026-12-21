"""The registered features, tier by tier.

Every entry here cites the inventory of section 6.2 and carries the reason it is
allowed to exist. Features 1-5 are the original set; they wrap the already
verified implementations in ``fuzzy_context.features.primitives`` rather than
reimplementing them, so the numbers published before this refactor stay valid.

``DECLARED_CONSTANT`` replaces the old ``DEGENERATE_SIGNALS`` table. The change
matters: a degenerate signal is now a property of the FEATURE, declared next to
its justification, instead of a note in a separate dictionary that a reader has
to find.
"""

from __future__ import annotations

from .answer_type import answer_type_match as answer_type_match_values
from .connectivity import pool_connectivity
from .coverage import question_term_coverage
from .cross_encoder import CROSS_ENCODER_SCORE_EXTRA, validate_cross_encoder_scores
from .dense import DENSE_SCORE_EXTRA, scale_dense_scores
from .positional import pool_position
from .primitives import (
    bm25_relevance,
    constant_signal,
    static_redundancy,
    token_cost as token_cost_shares,
)
from .registry import FeatureRegistry, FeatureSpec, PoolContext

REGISTRY = FeatureRegistry()

# Datasets with no provenance axis and no temporal axis. Stated, never fabricated.
_NO_PROVENANCE = {
    "hotpotqa": "constant 0.5 - the source carries no provenance annotation",
    "musique": "constant 0.5 - the source carries no provenance annotation",
}
_NO_TIME = {
    "hotpotqa": "constant 0.5 - the corpus has no temporal axis",
    "musique": "constant 0.5 - the corpus has no temporal axis",
}


def _relevance(context: PoolContext) -> list[float]:
    return bm25_relevance(context.question, context.texts)


def _redundancy(context: PoolContext) -> list[float]:
    return static_redundancy(context.texts)


def _token_cost(context: PoolContext) -> list[float]:
    # Budget-relative by construction. This is the value the selector actually
    # uses at run time, which is what makes the exported table and the live
    # selector read the SAME vector (section 1 of the handoff).
    return token_cost_shares(context.token_counts, context.budget_tokens)


def _declared_constant_or_extra(key: str, name: str, constant_on: dict[str, str]):
    """Real signal where the dataset has one; declared constant where it does not."""

    def extract(context: PoolContext) -> list[float]:
        if context.dataset_id in constant_on:
            return [constant_signal()] * context.size
        values = context.require_extra(key, name)
        values = [float(v) for v in values]  # type: ignore[union-attr]
        if len(values) != context.size:
            raise ValueError(f"extras[{key!r}] has {len(values)} values for {context.size} chunks")
        return values

    return extract


REGISTRY.register(
    FeatureSpec(
        name="relevance",
        inventory_id=1,
        tier="core",
        justification=(
            "Lexical query-document match (Okapi BM25), min-max scaled within the pool so "
            "the rules read it as a degree rather than a raw retrieval score. Exists in any "
            "dataset and is the single signal every baseline shares, which makes it the "
            "reference axis for feature-parity controls."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_relevance,
    )
)

REGISTRY.register(
    FeatureSpec(
        name="redundancy",
        inventory_id=2,
        tier="core",
        justification=(
            "How much a candidate repeats the rest of the pool, as maximum pairwise lexical "
            "Jaccard. Duplicated content spends budget without adding evidence. Declared "
            "limitation (section 38.5): this is the STATIC approximation; the adaptive "
            "selector overrides it with redundancy against what it has already admitted, so "
            "the exported table and the live selector differ on this feature by design."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_redundancy,
    )
)

REGISTRY.register(
    FeatureSpec(
        name="token_cost",
        inventory_id=3,
        tier="core",
        justification=(
            "The candidate's share of the token budget, from the tokenizer of the downstream "
            "model. It is what makes selection a constrained problem rather than a ranking "
            "problem, and it is budget-relative, so the same chunk has a different cost under "
            "a 256-token and a 1024-token budget."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_token_cost,
        budget_dependent=True,
    )
)

REGISTRY.register(
    FeatureSpec(
        name="reliability",
        inventory_id=4,
        tier="core",
        justification=(
            "Graded provenance trust. RGB (Chen et al., AAAI 2024) labels documents as noisy, "
            "counterfactual or outdated, which is external, peer-reviewed and citable rather "
            "than fabricated. It is the axis no state-of-the-art context selector models, so "
            "it is the differentiator and not decoration."
        ),
        source_datasets=("rgb",),
        constant_on=_NO_PROVENANCE,
        extractor=_declared_constant_or_extra("reliability", "reliability", _NO_PROVENANCE),
    )
)

REGISTRY.register(
    FeatureSpec(
        name="recency",
        inventory_id=5,
        tier="core",
        justification=(
            "How fresh the evidence is. LongMemEval aligns evidence per session across long "
            "dialogues and is the only chosen dataset with a real temporal axis; it enters in "
            "P2. Declared constant everywhere else rather than invented."
        ),
        source_datasets=("longmemeval",),
        constant_on=_NO_TIME,
        extractor=_declared_constant_or_extra("recency", "recency", _NO_TIME),
    )
)


# ---------------------------------------------------------------------------
# Tier "extended": inventory entries 6-10 of section 6.2, added 2026-09-19.
#
# These are what take the dimensionality ladder from its first rung (5) to its
# second (7) and third (10). They are NOT a proposal to extend the hand-written
# rule base: ``rule_base_for`` still raises for any set other than the core
# five, and section 6.5 keeps that decision with Eduardo and Juliano.
#
# Every one of them is registered with the failure mode it is known to have, in
# its own justification, BEFORE it is measured. Item 3 is the reason: a
# degenerate input that nobody declared silently killed 16 of 20 rules.


def _position(context: PoolContext) -> list[float]:
    return pool_position(context.size)


def _dense_score(context: PoolContext) -> list[float]:
    raw = context.require_extra(DENSE_SCORE_EXTRA, "dense_score")
    return scale_dense_scores(raw, context.size)  # type: ignore[arg-type]


def _question_coverage(context: PoolContext) -> list[float]:
    return question_term_coverage(context.question, context.texts)


def _connectivity(context: PoolContext) -> list[float]:
    return pool_connectivity(context.texts)


def _answer_type_match(context: PoolContext) -> list[float]:
    return answer_type_match_values(context.question, context.texts)


def _cross_encoder(context: PoolContext) -> list[float]:
    raw = context.require_extra(CROSS_ENCODER_SCORE_EXTRA, "cross_encoder")
    return validate_cross_encoder_scores(raw, context.size)  # type: ignore[arg-type]


REGISTRY.register(
    FeatureSpec(
        name="position",
        inventory_id=6,
        tier="extended",
        justification=(
            "Normalised index of the candidate in the pool. 'Lost in the Middle' (Liu et "
            "al., TACL 2024) is the canonical evidence that WHERE evidence sits changes "
            "whether a model uses it, and this project already needs a position control: "
            "item 3 measured that 36.4% of questions were decided by a top-score tie broken "
            "on pool order. Kept RAW rather than U-shaped so the rule base interprets the "
            "shape instead of the feature asserting it. Declared risk: pool order is a "
            "property of the source, so this can read dataset construction instead of a "
            "real signal; position_gold_correlation reports that, per dataset."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_position,
    )
)

REGISTRY.register(
    FeatureSpec(
        name="dense_score",
        inventory_id=7,
        tier="extended",
        justification=(
            "Bi-encoder similarity between question and candidate, min-max scaled within "
            "the pool by the same scaler BM25 uses. It is a DIFFERENT CHANNEL, not a better "
            "BM25: it recovers paraphrase that shares no rare term and it rewards topical "
            "similarity that BM25 ignores, so where the two disagree is information a single "
            "merged relevance input would destroy. Requires extras['dense_score']; there is "
            "no fallback on purpose, because a silent fallback would make a 7-feature run "
            "secretly a 6-feature run and the dimensionality axis depends on a run having "
            "the features it claims."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_dense_score,
        requires_extras=(DENSE_SCORE_EXTRA,),
    )
)

REGISTRY.register(
    FeatureSpec(
        name="question_coverage",
        inventory_id=8,
        tier="extended",
        justification=(
            "Fraction of the question's discriminative terms present in the candidate. Not "
            "a second relevance: BM25 is min-max scaled within the pool and therefore purely "
            "RELATIVE, so in a pool where nothing answers the question the least useless "
            "candidate still scores 1.0. Coverage is ABSOLUTE and stays near zero for "
            "everybody there, which makes it the only cheap input able to support a rule of "
            "the form 'spend no budget when nothing covers the question'. Function words are "
            "removed by a document-frequency cut computed from the pool itself, with the "
            "threshold as a declared parameter, so no external stopword lexicon enters."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_question_coverage,
    )
)

REGISTRY.register(
    FeatureSpec(
        name="connectivity",
        inventory_id=9,
        tier="extended",
        justification=(
            "Normalised degree of the candidate in the pool's term co-occurrence graph. "
            "Multi-hop questions are answered by a CHAIN, and the bridge paragraph often "
            "scores poorly against the question alone; its value is that it links two other "
            "candidates, which no per-candidate score can see. Distinct from redundancy by "
            "shape, not by wording: redundancy is a MAX over pairs and is driven by the "
            "single most similar candidate, while this is a COUNT over pairs and is driven "
            "by how many it touches, so a duplicated pair in an unrelated pool saturates one "
            "and barely moves the other. Declared risk: both are lexical overlap and may "
            "correlate on real pools; item 6 must report that correlation and drop this "
            "feature if it turns out to be redundancy relabelled."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_connectivity,
    )
)

REGISTRY.register(
    FeatureSpec(
        name="answer_type_match",
        inventory_id=10,
        tier="extended",
        justification=(
            "Capped density of surface evidence matching the answer type the QUESTION asks "
            "for - a year for 'when', a capitalised name for 'who'. It is what a human does "
            "before reading, it costs one regex pass, and the expected type is inferred from "
            "the question alone: the gold answer string is never read, and PoolContext "
            "structurally has no answer field, so there is nothing to leak. Declared failure "
            "mode, stated before measuring: comparison and yes/no questions match no cue and "
            "receive the neutral 0.5 for the whole pool, which is exactly the degeneracy "
            "that killed 16 of 20 rules in item 3, so answer_type_census must report the "
            "unknown rate per dataset before this feature carries any claim."
        ),
        source_datasets=("hotpotqa", "musique", "rgb"),
        extractor=_answer_type_match,
    )
)

REGISTRY.register(
    FeatureSpec(
        name="cross_encoder",
        inventory_id=11,
        tier="reranker",
        justification=(
            "Out-of-domain neural pair relevance from the preregistered MS MARCO "
            "cross-encoder. It directly tests whether ranking quality, rather than "
            "budget allocation, explains the HotpotQA recall gap. The score is a "
            "precomputed sigmoid probability supplied explicitly through extras; "
            "missing scores are errors and never fall back to BM25 or dense retrieval."
        ),
        source_datasets=("hotpotqa",),
        extractor=_cross_encoder,
        requires_extras=(CROSS_ENCODER_SCORE_EXTRA,),
    )
)

DECLARED_CONSTANT: dict[str, dict[str, str]] = {
    spec.name: dict(spec.constant_on) for spec in REGISTRY.specs() if spec.constant_on
}
