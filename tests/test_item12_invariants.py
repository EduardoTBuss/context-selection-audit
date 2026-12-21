"""Cross-cutting Item 12 invariants (pre-registration §2/§3/§7, decisions I1-I7).

Each block pins one invariant that, if broken, would change what the Item 12
numbers mean without any single unit test noticing:

1. gold isolation of the score channel;
2. feature 11 has no fallback;
3. the cross-encoder is a score channel, never a fuzzy rule input;
4. the Item 11 vector is untouched and Item 12 appends exactly one column;
5. the model identity is frozen and matches the normative document byte for byte;
6. the 4 x 4 matrix and the expected counts match I2/I6;
7. no module imports a model runtime at import time.

Paths are derived from the IMPORTED package, never hard-coded to ``src/``, so the
same tests can be pointed at a mutated copy of the package (manual mutation
testing) without touching the working tree.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import inspect
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import fuzzy_context
from conftest import make_record
from fuzzy_context.data import cross_encoder_provider as provider_module
from fuzzy_context.data.cross_encoder_provider import (
    CROSS_ENCODER_BATCH_SIZE,
    CROSS_ENCODER_CONFIG_SHA256,
    CROSS_ENCODER_MAX_LENGTH,
    CROSS_ENCODER_WEIGHTS_SHA256,
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_CROSS_ENCODER_REVISION,
    CrossEncoderScorer,
    TransformerCrossEncoderScorer,
    stable_sigmoid,
)
from fuzzy_context.engine.fuzzy_rules import APPROVED_RULE_BASES, FEATURES, rule_base_for
from fuzzy_context.experiments import CONTROL_BUDGETS, FAMILY_BUDGETS
from fuzzy_context.experiments import reranker as design
from fuzzy_context.features import (
    CROSS_ENCODER_SCORE_EXTRA,
    DENSE_SCORE_EXTRA,
    REGISTRY,
    PoolContext,
    validate_cross_encoder_scores,
)
from fuzzy_context.models.features import FEATURE_NAMES, STATIC_FEATURE_NAMES
from fuzzy_context.models.features import feature_matrix as item11_feature_matrix
from fuzzy_context.models.reranker import ITEM12_FEATURE_NAMES, item12_feature_matrix
from fuzzy_context.schemas import CandidateChunk, ContextBudget

PACKAGE_DIR = Path(fuzzy_context.__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[1]
DECISIONS_DOC = REPO_ROOT / "docs/preregistro/item12_decisoes_implementacao_pre_run_2026-09-22.md"
PREREG_DOC = REPO_ROOT / "docs/preregistro/item12_reranker_cross_encoder.md"

GOLDISH = re.compile(r"gold|answer|label|truth|target|correct|support", re.IGNORECASE)


def ctx(extras=None, n: int = 3) -> PoolContext:
    return PoolContext(
        question="Which scientist discovered the alpha particle?",
        texts=tuple(f"alpha particle paragraph number {i}" for i in range(n)),
        token_counts=tuple(5 + i for i in range(n)),
        budget_tokens=256,
        dataset_id="hotpotqa",
        extras=extras or {},
    )


# ---------------------------------------------------------------------------
# 1. Gold isolation
# ---------------------------------------------------------------------------


def test_candidate_and_pool_context_carry_no_gold_field() -> None:
    for cls in (CandidateChunk, PoolContext):
        names = [field.name for field in dataclasses.fields(cls)]
        assert not [name for name in names if GOLDISH.search(name)], (cls, names)
    assert [f.name for f in dataclasses.fields(PoolContext)] == [
        "question", "texts", "token_counts", "budget_tokens", "dataset_id", "extras",
    ]


def test_feature_11_extractor_sees_only_a_pool_context() -> None:
    spec = REGISTRY.get("cross_encoder")
    params = list(inspect.signature(spec.extractor).parameters)
    assert params == ["context"]
    assert list(inspect.signature(validate_cross_encoder_scores).parameters) == [
        "raw_scores", "size",
    ]


@pytest.mark.parametrize("method", ["score", "score_with_logits", "score_logits"])
def test_provider_accepts_only_question_and_texts(method: str) -> None:
    params = list(inspect.signature(getattr(TransformerCrossEncoderScorer, method)).parameters)
    assert params == ["self", "question", "texts"]
    if hasattr(CrossEncoderScorer, method):
        proto = list(inspect.signature(getattr(CrossEncoderScorer, method)).parameters)
        assert proto == ["self", "question", "texts"]


def test_feature_11_reads_only_its_own_extra() -> None:
    scores = (0.91, 0.07, 0.42)
    clean = REGISTRY.get("cross_encoder").extract(ctx({CROSS_ENCODER_SCORE_EXTRA: scores}))
    poisoned = REGISTRY.get("cross_encoder").extract(
        ctx(
            {
                CROSS_ENCODER_SCORE_EXTRA: scores,
                "gold_chunk_ids": ("c0",),
                "answer": "Ernest Rutherford",
                "is_gold": (1.0, 0.0, 0.0),
                DENSE_SCORE_EXTRA: (0.3, 0.3, 0.3),
            }
        )
    )
    assert clean == poisoned == scores


# ---------------------------------------------------------------------------
# 2. Feature 11 without fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extras",
    [{}, {DENSE_SCORE_EXTRA: (0.2, 0.5, 0.9)}, {"cross_encoder": (0.2, 0.5, 0.9)}],
    ids=["no_extras", "only_dense", "misspelled_key"],
)
def test_missing_score_is_an_error_not_bm25_dense_or_zero(extras) -> None:
    with pytest.raises(KeyError, match="cross_encoder_score"):
        REGISTRY.get("cross_encoder").extract(ctx(extras))
    with pytest.raises(KeyError, match="cross_encoder_score"):
        REGISTRY.extract_pool(("relevance", "cross_encoder"), ctx(extras))


def test_extractor_itself_refuses_without_the_spec_guard() -> None:
    # FeatureSpec.extract checks requires_extras first; the extractor must fail
    # on its own too, so dropping the declaration cannot open a fallback path.
    with pytest.raises(KeyError, match="cross_encoder_score"):
        REGISTRY.get("cross_encoder").extractor(ctx({DENSE_SCORE_EXTRA: (0.1, 0.2, 0.3)}))


@pytest.mark.parametrize(
    "raw", [None, (), (0.5,), (0.5, 0.5, 0.5, 0.5), ("x", 0.1, 0.2), (0.1, float("nan"), 0.2)]
)
def test_malformed_score_payloads_fail_loudly(raw) -> None:
    with pytest.raises((TypeError, ValueError)):
        REGISTRY.get("cross_encoder").extract(ctx({CROSS_ENCODER_SCORE_EXTRA: raw}))


@pytest.mark.parametrize(
    "raw, size, message",
    [
        ((0.1, 0.2), 3, "has 2 scores for a pool of 3"),
        ((0.1, 0.2, 0.3, 0.4), 3, "has 4 scores for a pool of 3"),
        ((0.1, float("nan"), 0.3), 3, "not finite"),
        ((0.1, float("inf"), 0.3), 3, "not finite"),
        ((0.1, -1e-12, 0.3), 3, "outside"),
        ((0.1, 1.0 + 1e-12, 0.3), 3, "outside"),
    ],
)
def test_validator_is_a_guard_on_its_own(raw, size, message) -> None:
    # The runner may call the validator directly, without FeatureSpec.extract's
    # duplicate range/length checks in front of it; it must hold alone.
    with pytest.raises(ValueError, match=message):
        validate_cross_encoder_scores(raw, size)


def test_validator_keeps_values_and_bounds_exactly() -> None:
    assert validate_cross_encoder_scores((0.0, 1.0, 0.3), 3) == [0.0, 1.0, 0.3]


def test_feature_11_is_an_exact_pass_through_of_the_provider_scores() -> None:
    scores = (0.123456789, 0.987654321, 0.5)
    context = ctx({CROSS_ENCODER_SCORE_EXTRA: scores, DENSE_SCORE_EXTRA: (0.9, 0.1, 0.0)})
    out = REGISTRY.get("cross_encoder").extract(context)
    assert out == scores
    assert out != REGISTRY.get("relevance").extract(context)
    assert out != REGISTRY.get("dense_score").extract(context)


def test_adapter_without_cross_encoder_extra_fails() -> None:
    with pytest.raises(KeyError, match="cross_encoder_score"):
        make_record(feature_names=("cross_encoder",))


def test_item12_matrix_refuses_an_item11_pool_instead_of_defaulting() -> None:
    record = make_record(
        feature_names=FEATURE_NAMES,
        extras={DENSE_SCORE_EXTRA: [0.1, 0.2, 0.3, 0.4, 0.5]},
    )
    with pytest.raises(KeyError, match="cross_encoder"):
        item12_feature_matrix(record.pool, ContextBudget(512), question=record.question)


# ---------------------------------------------------------------------------
# 3. A score channel, never a rule input
# ---------------------------------------------------------------------------


def test_rule_base_for_still_refuses_more_than_five_features() -> None:
    assert len(rule_base_for(FEATURES)) > 0
    for names in (ITEM12_FEATURE_NAMES, FEATURE_NAMES, (*FEATURES, "cross_encoder")):
        with pytest.raises(NotImplementedError, match="STOP AND"):
            rule_base_for(names)
    swapped = (*FEATURES[:-1], "cross_encoder")  # still five, but not approved
    with pytest.raises(NotImplementedError):
        rule_base_for(swapped)


def test_no_approved_rule_base_mentions_the_cross_encoder() -> None:
    assert "cross_encoder" not in FEATURES
    for key in APPROVED_RULE_BASES:
        assert len(key) <= 5 and "cross_encoder" not in key


def _module_name(path: Path, package_dir: Path) -> str:
    parts = list(path.relative_to(package_dir.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports_and_names(path: Path, package_dir: Path) -> tuple[set[str], set[str]]:
    """Every module a file imports (relative imports resolved) and every name it uses."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    module = _module_name(path, package_dir)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    imported: set[str] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module or ""
            imported.add(target)
            for alias in node.names:
                imported.add(f"{target}.{alias.name}")
                names.add(alias.name)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return imported, names


def controller_violations(package_dir: Path) -> list[str]:
    """Fuzzy-controller modules that reach the Item 12 vector.

    A controller is any module under ``engine/`` or ``selectors/`` or any module
    that imports the engine. None may import ``models.reranker`` (directly or,
    for engine/selectors, transitively) nor name ``ITEM12_FEATURE_NAMES``.
    """
    root = package_dir.name
    graph: dict[str, set[str]] = {}
    names: dict[str, set[str]] = {}
    for path in sorted(package_dir.rglob("*.py")):
        module = _module_name(path, package_dir)
        graph[module], names[module] = _imports_and_names(path, package_dir)
    forbidden = f"{root}.models.reranker"

    def closure(start: str) -> set[str]:
        seen, stack = set(), [start]
        while stack:
            for dep in graph.get(stack.pop(), ()):
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)
        return seen

    violations = []
    for module, deps in graph.items():
        in_core = module.startswith((f"{root}.engine", f"{root}.selectors"))
        is_controller = in_core or any(dep.startswith(f"{root}.engine") for dep in deps)
        if not is_controller:
            continue
        reach = closure(module) if in_core else deps
        if any(dep == forbidden or dep.startswith(forbidden + ".") for dep in reach):
            violations.append(f"{module} imports {forbidden}")
        if "ITEM12_FEATURE_NAMES" in names[module]:
            violations.append(f"{module} names ITEM12_FEATURE_NAMES")
    return violations


def test_no_fuzzy_controller_imports_the_item12_vector() -> None:
    assert controller_violations(PACKAGE_DIR) == []


def test_controller_scanner_catches_a_planted_violation(tmp_path: Path) -> None:
    """The scanner is itself sabotaged here, so a silent scanner cannot pass."""
    pkg = tmp_path / "fuzzy_context"
    for sub in ("engine", "selectors", "models", "experiments"):
        (pkg / sub).mkdir(parents=True)
        (pkg / sub / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models" / "reranker.py").write_text("ITEM12_FEATURE_NAMES = ()\n", encoding="utf-8")
    (pkg / "models" / "bridge.py").write_text("from . import reranker\n", encoding="utf-8")
    (pkg / "engine" / "clean.py").write_text("X = 1\n", encoding="utf-8")
    assert controller_violations(pkg) == []

    (pkg / "selectors" / "sneaky.py").write_text(
        "from ..models.bridge import reranker\n", encoding="utf-8"
    )
    (pkg / "experiments" / "grid.py").write_text(
        "from fuzzy_context.engine import clean\n"
        "def f(m):\n    return m.ITEM12_FEATURE_NAMES\n",
        encoding="utf-8",
    )
    found = controller_violations(pkg)
    assert "fuzzy_context.selectors.sneaky imports fuzzy_context.models.reranker" in found
    assert "fuzzy_context.experiments.grid names ITEM12_FEATURE_NAMES" in found


# ---------------------------------------------------------------------------
# 4. Item 11 vector intact; Item 12 = Item 11 + ("cross_encoder",)
# ---------------------------------------------------------------------------

ITEM11_FROZEN = (
    "relevance", "redundancy", "token_cost", "reliability", "recency",
    "position", "dense_score", "question_coverage", "connectivity", "answer_type_match",
)


def test_item11_vector_is_byte_identical_and_item12_appends_one_column() -> None:
    assert FEATURE_NAMES == ITEM11_FROZEN
    assert "cross_encoder" not in STATIC_FEATURE_NAMES
    assert ITEM12_FEATURE_NAMES == ITEM11_FROZEN + ("cross_encoder",)
    spec = REGISTRY.get("cross_encoder")
    assert (spec.inventory_id, spec.tier, spec.budget_dependent) == (11, "reranker", False)
    assert [s.name for s in REGISTRY.specs() if s.inventory_id == 11] == ["cross_encoder"]


@pytest.mark.parametrize("budget", [256, 512, 1024, 2048])
def test_item12_matrix_is_item11_matrix_plus_the_score_column(budget: int) -> None:
    ce = [0.9, 0.2, 0.7, 0.1, 0.4]
    record = make_record(
        feature_names=ITEM12_FEATURE_NAMES,
        extras={DENSE_SCORE_EXTRA: [0.1, 0.2, 0.3, 0.4, 0.5], CROSS_ENCODER_SCORE_EXTRA: ce},
    )
    b = ContextBudget(budget)
    m12 = item12_feature_matrix(record.pool, b, question=record.question)
    m11 = item11_feature_matrix(record.pool, b, question=record.question)
    assert m12.shape == (5, 11) and m11.shape == (5, 10)
    np.testing.assert_array_equal(m12[:, :10], m11)
    np.testing.assert_array_equal(m12[:, 10], ce)


# ---------------------------------------------------------------------------
# 5. Frozen model identity against the normative document
# ---------------------------------------------------------------------------


def _i1_section() -> str:
    text = DECISIONS_DOC.read_text(encoding="utf-8")
    return text.split("## I1.", 1)[1].split("## I2.", 1)[0]


def test_provider_identity_matches_i1_parsed_from_the_document() -> None:
    i1 = _i1_section()
    repo = re.search(r"repositório:\s*`([^`]+)`", i1).group(1)
    revision = re.search(r"revisão imutável:\s*`([0-9a-f]{40})`", i1).group(1)
    config = re.search(r"`config\.json`:\s*`([0-9a-f]{64})`", i1).group(1)
    weights = re.search(r"`model\.safetensors`:\s*`([0-9a-f]{64})`", i1).group(1)
    assert repo == DEFAULT_CROSS_ENCODER_MODEL == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert revision == DEFAULT_CROSS_ENCODER_REVISION == "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    assert config == CROSS_ENCODER_CONFIG_SHA256
    assert config.startswith("380e02c9") and config.endswith("bacc")
    assert weights == CROSS_ENCODER_WEIGHTS_SHA256
    assert weights.startswith("821d1aa6") and weights.endswith("0ae")
    assert f"max_length={CROSS_ENCODER_MAX_LENGTH}" in i1
    assert f"batch_size={CROSS_ENCODER_BATCH_SIZE}" in i1
    assert 'truncation="longest_first"' in i1 and "local_files_only=True" in i1

    identity = TransformerCrossEncoderScorer().identity
    assert identity["cross_encoder_model_id"] == repo
    assert identity["cross_encoder_model_revision"] == revision
    assert identity["cross_encoder_config_sha256"] == config
    assert identity["cross_encoder_weights_sha256"] == weights
    assert identity["cross_encoder_truncation"] == "longest_first"
    assert identity["cross_encoder_pair_order"] == ["question", "paragraph"]
    assert (identity["cross_encoder_max_length"], identity["cross_encoder_batch_size"]) == (512, 32)
    assert identity["cross_encoder_local_files_only"] is True


def test_preregistration_names_the_same_model_and_never_dev() -> None:
    text = PREREG_DOC.read_text(encoding="utf-8")
    assert f"`{DEFAULT_CROSS_ENCODER_MODEL}`" in text
    assert "**Nunca o dev.**" in text


class _FakeVector:
    def __init__(self, values, log):
        self.values, self.log = values, log

    def detach(self):
        return self

    def to(self, **kwargs):
        self.log.append(("vector.to", kwargs))
        return self

    def tolist(self):
        return list(self.values)


class _FakeLogits:
    def __init__(self, rows, log):
        self.rows, self.log = rows, log
        self.ndim = 2
        self.shape = (len(rows), len(rows[0]) if rows else 1)

    def __getitem__(self, index):
        assert index == (slice(None), 0)
        return _FakeVector([row[0] for row in self.rows], self.log)


class _FakeEncoding:
    def __init__(self, pairs):
        self.pairs = pairs

    def to(self, device):
        assert device == "cpu"
        return self


class FakeRuntime:
    """Just enough of torch + transformers to observe the provider's calls."""

    def __init__(self, logit_fn=lambda q, t: (len(t) % 7) - 3.0, width: int = 1):
        self.log: list[tuple[str, object]] = []
        self.inference = False
        self.logit_fn, self.width = logit_fn, width
        runtime = self

        torch = types.ModuleType("torch")
        torch.float32 = "float32"

        @contextlib.contextmanager
        def inference_mode():
            runtime.inference = True
            try:
                yield
            finally:
                runtime.inference = False

        torch.inference_mode = inference_mode

        class Tokenizer:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                runtime.log.append(("tokenizer.from_pretrained", (name, kwargs)))
                return cls()

            def __call__(self, first, second, **kwargs):
                runtime.log.append(("tokenize", (list(first), list(second), kwargs)))
                return {"input_ids": _FakeEncoding(list(zip(first, second)))}

        class Model:
            @classmethod
            def from_pretrained(cls, name, **kwargs):
                runtime.log.append(("model.from_pretrained", (name, kwargs)))
                return cls()

            def to(self, **kwargs):
                runtime.log.append(("model.to", kwargs))
                return self

            def eval(self):
                runtime.log.append(("model.eval", None))
                return self

            def __call__(self, input_ids):
                assert runtime.inference, "forward pass outside torch.inference_mode()"
                rows = [
                    [runtime.logit_fn(q, t)] * runtime.width for q, t in input_ids.pairs
                ]
                return types.SimpleNamespace(logits=_FakeLogits(rows, runtime.log))

        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = Tokenizer
        transformers.AutoModelForSequenceClassification = Model
        self.modules = {"torch": torch, "transformers": transformers}

    def events(self, kind):
        return [payload for name, payload in self.log if name == kind]


@pytest.fixture
def fake_runtime(monkeypatch):
    def install(**kwargs):
        runtime = FakeRuntime(**kwargs)
        for name, module in runtime.modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        return runtime

    return install


def test_provider_loads_offline_pinned_and_batches_by_32(fake_runtime) -> None:
    runtime = fake_runtime()
    texts = [f"paragraph {'x' * i}" for i in range(70)]
    scorer = TransformerCrossEncoderScorer()
    logits, scores = scorer.score_with_logits("who?", texts)

    (tok_name, tok_kwargs), = runtime.events("tokenizer.from_pretrained")
    (model_name, model_kwargs), = runtime.events("model.from_pretrained")
    assert tok_name == model_name == DEFAULT_CROSS_ENCODER_MODEL
    assert tok_kwargs == {"revision": DEFAULT_CROSS_ENCODER_REVISION, "local_files_only": True}
    assert model_kwargs == {
        "revision": DEFAULT_CROSS_ENCODER_REVISION,
        "local_files_only": True,
        "use_safetensors": True,
        "torch_dtype": "float32",
    }
    assert runtime.events("model.to") == [{"device": "cpu", "dtype": "float32"}]
    assert len(runtime.events("model.eval")) == 1

    calls = runtime.events("tokenize")
    assert [len(second) for _first, second, _kw in calls] == [32, 32, 6]
    for first, second, kwargs in calls:
        assert set(first) == {"who?"}, "pair order must be (question, paragraph)"
        assert kwargs == {
            "padding": True,
            "truncation": "longest_first",
            "max_length": 512,
            "return_tensors": "pt",
        }
    assert [t for _f, second, _k in calls for t in second] == texts

    expected = [runtime.logit_fn("who?", t) for t in texts]
    assert logits == expected
    assert scores == [stable_sigmoid(x) for x in expected]

    scorer.score("again?", texts[:3])
    assert len(runtime.events("model.from_pretrained")) == 1, "the model loads once"


def test_provider_refuses_more_than_one_logit_per_pair(fake_runtime) -> None:
    fake_runtime(width=2)
    with pytest.raises(ValueError, match="exactly one logit"):
        TransformerCrossEncoderScorer().score("q?", ["a", "b"])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("method", ["score", "score_logits"])
def test_provider_refuses_non_finite_logits(fake_runtime, bad, method) -> None:
    # score_logits is checked on its own: the manifest-bound logit column comes
    # from it, and the sigmoid in score() must not be the only finiteness guard.
    fake_runtime(logit_fn=lambda q, t: bad if t == "b" else 0.0)
    with pytest.raises(ValueError, match="not finite"):
        getattr(TransformerCrossEncoderScorer(), method)("q?", ["a", "b", "c"])


def test_provider_refuses_non_string_paragraphs_before_loading(fake_runtime) -> None:
    runtime = fake_runtime()
    with pytest.raises(TypeError):
        TransformerCrossEncoderScorer().score("q?", ["a", 3])
    assert runtime.log == []


# ---------------------------------------------------------------------------
# 6. The frozen matrix and the expected counts
# ---------------------------------------------------------------------------


def test_matrix_is_exactly_four_arms_by_four_budgets() -> None:
    assert design.ARMS == (
        "topk_relevance", "reranker_topk", "oracle_ceiling", "reranker_plus_supervised",
    )
    assert FAMILY_BUDGETS == (256, 512, 1024) and CONTROL_BUDGETS == (2048,)
    assert design.ALL_BUDGETS == (256, 512, 1024, 2048)
    full = design.groups()
    assert len(full) == len(set(full)) == design.EXPECTED_GROUPS == 16
    assert [g.budget_tokens for g in full] == [b for b in design.ALL_BUDGETS for _ in range(4)]
    assert {g.key for g in full if not g.in_family} == {
        f"{arm}:budget=2048" for arm in design.ARMS
    }
    assert (design.TRAINING_SPLIT, design.EVALUATION_SPLIT, design.FORBIDDEN_SPLIT) == (
        "train", "test", "dev",
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arms": ()},
        {"arms": ("topk_relevance", "topk_relevance")},
        {"arms": ("fuzzy",)},
        {"budgets": ()},
        {"budgets": (256, 256)},
        {"budgets": (4096,)},
    ],
)
def test_groups_refuse_invented_or_repeated_cells(kwargs) -> None:
    with pytest.raises(ValueError):
        design.groups(**kwargs)


@pytest.mark.parametrize("arm, budget", [("fuzzy", 256), ("reranker_topk", 128), ("reranker_topk", 0)])
def test_reranker_group_refuses_cells_outside_the_matrix(arm, budget) -> None:
    with pytest.raises(ValueError):
        design.RerankerGroup(arm, budget)


def _pt_int(text: str) -> int:
    return int(text.replace(".", ""))


def test_expected_counts_match_i2_and_i6_parsed_from_the_document() -> None:
    doc = DECISIONS_DOC.read_text(encoding="utf-8")
    i2 = doc.split("## I2.", 1)[1].split("## I3.", 1)[0]
    i6 = doc.split("## I6.", 1)[1].split("## I7.", 1)[0]
    train = re.search(r"`train`: ([\d.]+) perguntas e ([\d.]+) parágrafos", i2)
    test = re.search(r"`test`: ([\d.]+) perguntas e ([\d.]+) parágrafos", i2)
    scores = re.search(r"([\d.]+) linhas de score em ([\d.]+) perguntas", i6)
    curve = re.search(r"([\d.]+) linhas de curva em (\d+) grupos, cada um com ([\d.]+)", i6)
    assert (_pt_int(train[1]), _pt_int(train[2])) == (
        design.EXPECTED_TRAIN_QUESTIONS, design.EXPECTED_TRAIN_PAIRS,
    ) == (1488, 14830)
    assert (_pt_int(test[1]), _pt_int(test[2])) == (
        design.EXPECTED_TEST_QUESTIONS, design.EXPECTED_TEST_PAIRS,
    ) == (3689, 36716)
    assert (_pt_int(scores[1]), _pt_int(scores[2])) == (
        design.EXPECTED_SCORE_ROWS, design.EXPECTED_SCORE_QUESTIONS,
    ) == (51546, 5177)
    assert (_pt_int(curve[1]), int(curve[2]), _pt_int(curve[3])) == (
        design.EXPECTED_CURVE_ROWS, design.EXPECTED_GROUPS, design.EXPECTED_TEST_QUESTIONS,
    ) == (59024, 16, 3689)
    assert "`dev`: **zero** linhas" in i2


def test_artefact_schemas_are_frozen() -> None:
    assert design.SCORE_COLUMNS == (
        "question_id", "split", "chunk_id", "pool_index", "logit", "cross_encoder_score",
    )
    assert design.CURVE_COLUMNS == (
        "arm", "budget_tokens", "in_family", "question_id",
        "gold_recall", "selected_tokens", "n_selected",
    )
    for doc in design.NORMATIVE_DOCUMENTS:
        assert (REPO_ROOT / doc).is_file(), doc


# ---------------------------------------------------------------------------
# 7. No model runtime at import time
# ---------------------------------------------------------------------------

HEAVY = ("torch", "transformers", "sentence_transformers")


def test_importing_every_module_loads_no_model_runtime() -> None:
    probe = (
        "import importlib, pkgutil, sys, fuzzy_context\n"
        "names = [m.name for m in pkgutil.walk_packages(fuzzy_context.__path__, 'fuzzy_context.')]\n"
        "for name in names: importlib.import_module(name)\n"
        "assert 'fuzzy_context.data.cross_encoder_provider' in names\n"
        "assert 'fuzzy_context.experiments.reranker_cache' in names\n"
        f"print(len(names), sorted(m for m in {HEAVY!r} if m in sys.modules))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(PACKAGE_DIR.parent)}
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env, timeout=300
    )
    assert result.returncode == 0, result.stderr
    count, loaded = result.stdout.strip().split(" ", 1)
    assert int(count) >= 50 and loaded == "[]", result.stdout


def _module_level_heavy_imports(path: Path) -> list[str]:
    """Heavy imports reachable at import time: anything not inside a def."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []

    def visit(node, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            nested = in_function or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if not in_function and isinstance(child, (ast.Import, ast.ImportFrom)):
                mods = (
                    [a.name for a in child.names]
                    if isinstance(child, ast.Import)
                    else [child.module or ""]
                )
                found.extend(m for m in mods if m.split(".")[0] in HEAVY)
            visit(child, nested)

    visit(tree, False)
    return found


def test_heavy_imports_live_only_inside_functions() -> None:
    offenders = {
        str(path.relative_to(PACKAGE_DIR)): hits
        for path in sorted(PACKAGE_DIR.rglob("*.py"))
        if (hits := _module_level_heavy_imports(path))
    }
    assert offenders == {}
    provider_src = Path(provider_module.__file__).read_text(encoding="utf-8")
    assert "import torch" in provider_src and "from transformers import" in provider_src
