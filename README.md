# Context selection audit

[![ci](https://github.com/EduardoTBuss/context-selection-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/EduardoTBuss/context-selection-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Code, preregistrations and per-question results for

> **Where Is Evidence Lost Under a Token Budget? A Preregistered Audit of Context Selection for Retrieval-Augmented Generation**
> Eduardo Timm Buss, Diogo Pereira Ribeiro, Marcelo Da Silva Dias, Juliano Strelow Buss, Helida Salles Santos, Renata Hax Sander Reiser. ICAART 2027 (to appear).

When a retrieval-augmented system must fit its context into a token budget, some of the
evidence is lost. The paper splits that loss in two: what the **budget** makes impossible
(allocation loss) and what the **selector** leaves out although it would fit (selection loss).

The trained selectors were fitted on HotpotQA only and applied to MuSiQue unchanged:

| Gold-paragraph recall at 512 tokens | HotpotQA (n = 3,689) | MuSiQue (n = 2,367) |
|---|---:|---:|
| BM25 top-k | 0.808 | 0.496 |
| Logistic selector, 10 training questions (mean of 5 seeds) | 0.863 | 0.578 |
| Frozen cross-encoder reranker | 0.858 | 0.594 |
| Reranker + gradient boosting | 0.910 | 0.647 |
| Oracle ceiling (not a method) | 0.999 | 0.942 |

The metric is paragraph recall. No LLM reader is run, so these are not answer-quality results.

## Main findings

- **At 512 tokens, most of the lost evidence is lost by the selector, not by the budget.** On
  MuSiQue the budget rules out only 0.058 of the recall (oracle ceiling 0.942), but BM25 top-k
  leaves out a further 0.446.
- **Ten labelled questions are enough to beat top-k.** A logistic selector trained on them gains
  on BM25 in both datasets. A frozen reranker closes only part of the gap, and reranker + gradient
  boosting closes more; none reaches the ceiling.
- **A hand-written fuzzy controller adds nothing.** Of its 20 rules, 16 can never fire because two
  inputs are constant, and on HotpotQA it trails top-k slightly at 256 to 1024 tokens.

![Lost recall split into allocation and selection loss](figures/fig0_loss_decomposition.png)

*Each bar is the recall of the selector; yellow is what it left out although it would fit
(selection loss); grey is what no selector could fit (allocation loss).*

![Recall against context budget for every selector](figures/fig1_recall_vs_budget.png)

## Check the paper

About a minute on a laptop. No GPU, no dataset download, no model.

```bash
pip install -e ".[reproduce]"
python reproduce/verify.py               # unpack raw results, check the recorded SHA-256 values
python reproduce/check_paper_numbers.py  # recompute the paper's numbers from per-question data
python reproduce/analyze_item6.py        # rebuild the Item 6 analysis
python reproduce/make_figures.py         # redraw the figures
```

`check_paper_numbers.py` does not use the project's analysis code. It starts from the recall of
each question and recomputes the means, the bootstrap bounds and the loss decomposition, then
compares them with the values printed in the paper. Item 3 is the exception: its script saved
only aggregated outputs, so those numbers are read rather than recomputed.

## Where each result comes from

"Items" are the numbered entries of the preregistration.

| Paper | Preregistration | Experiment | Results |
|---|---|---|---|
| Item 2: fuzzy vs. top-k tie | `docs/preregistro/item2_*` | `scripts/replicate_tie.py` | `artifacts/replication/` (`*_full`) |
| Item 3: rule census, ablation, ties | `docs/preregistro/item3_*` | `scripts/run_ablation.py` | `artifacts/ablation/` |
| Item 6: rule-count and feature-set controls | `docs/preregistro/item6_*` | `scripts/run_confound_grid.py` | `artifacts/confound/` |
| Item 11: label efficiency | `docs/preregistro/item11_*`, `docs/reviews/stats_item11_*` | `scripts/run_data_efficiency.py` | `artifacts/data_efficiency/` |
| Item 12: cross-encoder reranker | `docs/preregistro/item12_*`, `docs/reviews/stats_item12_*` | `scripts/run_item12_reranker.py` | `artifacts/reranker/` |
| Item 13: transfer to MuSiQue | `docs/preregistro/item13_*`, `docs/reviews/stats_item13_*` | `scripts/run_item13_transfer.py` | `artifacts/musique_transfer/` |

Item 7 was preregistered and never run. It is included so that the record is complete.

## Preregistration: what can and cannot be verified

- The documents are the originals, unedited, in Brazilian Portuguese.
  [`docs/preregistration_index.json`](docs/preregistration_index.json) lists the SHA-256 of each
  one with the commit and date at which it was frozen.
- For Items 11, 12 and 13, the run manifest recorded the hash of the preregistration when the
  run started. `verify.py` confirms that these hashes match the files published here.
- One Item 11 addendum (`stats_item11_adendo_execucao_pre_analise_2026-09-20.md`) is later than the
  run. It closes the interval, refutation and stability procedures before any effect was computed.
- The dates come from the private development repository, which is not published. They are
  **internal timestamps**: no third party registered them.
- The Item 6 analysis was completed after peer review, under the frozen plan. Choices made after
  registration are listed in [`artifacts/confound/analysis/REPORT.md`](artifacts/confound/analysis/REPORT.md),
  and the interrupted run is documented in
  [`artifacts/confound/PROVENANCE_MIXED.md`](artifacts/confound/PROVENANCE_MIXED.md).

## Run the experiments again

The scripts read the datasets and models from the local Hugging Face cache and are offline by
default. Set the two variables below to `0` for the first run, so that they can download.

```bash
pip install -e ".[experiments]"
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
python scripts/build_feature_cache.py --out runs/cache
python scripts/run_data_efficiency.py --cache runs/cache/hotpotqa_feature_cache.csv --out runs/data_efficiency
```

Each script documents its inputs with `--help`. Always pass a new `--out` folder: some scripts
overwrite the published results otherwise, and several require a clean git tree. This full path
was not re-tested from an empty cache for this release.

- Dataset text is not redistributed. The feature caches contain it, so only their manifests are
  here. HotpotQA and MuSiQue keep their own licenses.
- The library code is the final version. Some modules were refactored after the Item 12 run; the
  manifests record the hashes of the code that ran. Refitting the supervised selectors with the
  code published here reproduced all 103,292 stored HotpotQA rows (`scripts/verify_transfer_refit.py`).
- `scripts/analyze_*.py` produced the published `analysis/` folders. Their
  provenance checks expect the private history or the local feature cache, so they may refuse to
  run here. Use `reproduce/` instead.
- One analysis module unrelated to the paper (`analysis/feasibility.py`) was removed from this
  release. It is still listed in the code hashes of the manifests.
- `src/fuzzy_context/llm/` is an answer-generation harness that the paper does not use.
- Manifests are published byte for byte, so they still show paths from the original machine.

## Layout

```
reproduce/      check hashes, recompute the paper's numbers, redraw figures
src/            the fuzzy_context library: selectors, features, models, experiment runners
scripts/        command-line entry points for each experiment
artifacts/      manifests, per-question results (.csv.xz) and analyses
docs/           preregistrations and statistical plans (Portuguese)
tests/          test suite: pip install -e ".[test]" && pytest
```

## AI assistance

Claude and Codex models wrote the code and tests and drafted the preregistration documents and
analysis plans. The paper's acknowledgements give the full statement.

## Citation and license

Citation data is in [`CITATION.cff`](CITATION.cff). Code is released under the [MIT License](LICENSE).
