"""Recompute the numbers of the paper from the per-question results.

    python reproduce/verify.py                # once: unpack and check hashes
    python reproduce/check_paper_numbers.py

Every value is recomputed from the raw per-question files, without the project's own
analysis code, and compared with the value printed in the paper. Point estimates must agree
at the printed precision. Bounds come from a fresh bootstrap (different seed), so they are
compared with a tolerance of 0.0015. Exits non-zero if anything disagrees.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ART = Path(__file__).resolve().parents[1] / "artifacts"
BUDGETS = (256, 512, 1024, 2048)
REPLICATES = 10_000
BOUND_TOLERANCE = 0.0015
rng = np.random.default_rng(974)
failures = 0


def report(label: str, got: float, paper: float, digits: int = 3, tolerance: float | None = None):
    global failures
    limit = tolerance if tolerance is not None else 0.5 * 10**-digits + 1e-9
    ok = abs(got - paper) <= limit
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {label:<62} paper {paper:+.4f}  recomputed {got:+.4f}")


def report_true(label: str, ok: bool):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {label}")


def wide(frame: pd.DataFrame, arm: str = "arm") -> dict[int, pd.DataFrame]:
    """budget -> (questions x arms) recall; repeated seeds are averaged per question.

    Refuses duplicated rows and arms that do not cover the same questions at every budget.
    """
    keys = [c for c in ("budget_tokens", "question_id", arm, "seed") if c in frame]
    if frame.duplicated(keys).any():
        raise ValueError("duplicated per-question rows")
    if frame.groupby([arm, "budget_tokens"]).question_id.nunique().nunique() != 1:
        raise ValueError("arms cover different numbers of questions")
    table = frame.groupby(["budget_tokens", "question_id", arm]).gold_recall.mean().unstack(arm)
    if table.isna().any().any():
        raise ValueError("arms cover different questions")
    return {b: table.loc[b] for b in BUDGETS}


def bootstrap_means(diff: np.ndarray) -> np.ndarray:
    """Bootstrap the mean over questions; ties let us resample counts instead of rows."""
    values, counts = np.unique(np.round(diff, 12), return_counts=True)
    draws = rng.multinomial(len(diff), counts / len(diff), size=REPLICATES)
    return draws @ values / len(diff)


def basic_bound(diff: pd.Series, confidence: float, side: str) -> float:
    means = bootstrap_means(diff.to_numpy())
    q = confidence if side == "lower" else 1 - confidence
    return 2 * diff.mean() - np.quantile(means, q)


def bound(label, diff, confidence, side, paper):
    report(label, basic_bound(diff, confidence, side), paper, tolerance=BOUND_TOLERANCE)


# --- Item 2 ---------------------------------------------------------------------------
print("\nItem 2: fuzzy vs top-k on HotpotQA (n=7,405)")
tie = pd.read_csv(ART / "replication/tie_per_question_full.csv").rename(
    columns={"budget": "budget_tokens"})
tie = wide(tie, "selector")
report_true("7,405 questions", len(tie[256]) == 7405)
for b, mean, lo, hi in ((256, -.015, -.019, -.011), (512, -.011, -.015, -.007),
                        (1024, -.006, -.010, -.002), (2048, .000, None, None)):  # no interval printed at 2048
    diff = tie[b].fuzzy_20rules - tie[b].topk_relevance
    report(f"fuzzy - top-k @{b}", diff.mean(), mean)
    low, high = np.quantile(bootstrap_means(diff.to_numpy()), [.025, .975])
    report_true(f"  interval inside +-0.02 and {'includes' if b == 2048 else 'excludes'} 0 @{b}",
                -.02 < low and high < .02 and (low <= 0 <= high) == (b == 2048))
    if lo is not None:
        report(f"  95% interval, lower @{b}", low, lo, tolerance=BOUND_TOLERANCE)
        report(f"  95% interval, upper @{b}", high, hi, tolerance=BOUND_TOLERANCE)

# --- Item 3 (aggregated outputs of the ablation run) ------------------------------------
print("\nItem 3: scorer audit on the 1,000-question prefix")
census = json.loads((ART / "ablation/rule_activation_census.json").read_text("utf-8"))
live = {b: {r for r, n in census[str(b)]["firings_by_rule"].items() if n} for b in BUDGETS}
report_true("live rules are R02, R05, R08, R15 at every budget (16/20 dead)",
            all(rules == {"R02", "R05", "R08", "R15"} for rules in live.values())
            and all(len(census[str(b)]["firings_by_rule"]) == 20 for b in BUDGETS))
abl = pd.read_csv(ART / "ablation/feature_ablation.csv").set_index(["budget", "ablated_feature"])
for b, r, share in ((256, .288, .882), (512, .438, .916)):
    report(f"recall without relevance @{b}", abl.loc[(b, "relevance"), "gold_recall_mean"], r)
    report(f"changed selections without relevance @{b}",
           abl.loc[(b, "relevance"), "fraction_changed"], share)
report_true("reliability, recency and token cost change no selection",
            all(abl.loc[(b, f), "fraction_changed"] == 0 for b in BUDGETS
                for f in ("reliability", "recency", "token_cost")))
ties = json.loads((ART / "ablation/score_saturation.json").read_text("utf-8"))
report("exact top ties", ties["512"]["fraction_with_exact_tie_at_top"], .362)

# --- Items 11 and 12 --------------------------------------------------------------------
curve = pd.read_csv(ART / "data_efficiency/curve.csv",
                    usecols=["arm", "n", "seed", "budget_tokens", "question_id", "gold_recall"])
keep = {("logistic_n", 10): "logistic_n10", ("logistic_n", 1488): "logistic_full",
        ("gbm_n", 1488): "gbm_full", ("logistic_n", 0): "floor"}
curve["name"] = curve.arm.where(curve.n.isna())
for (arm, n), name in keep.items():
    curve.loc[(curve.arm == arm) & (curve.n == n), "name"] = name
hot = wide(curve.dropna(subset="name"), "name")
rer = wide(pd.read_csv(ART / "reranker/curve.csv"))
for b in BUDGETS:
    for arm in ("topk_relevance", "oracle_ceiling"):
        report_true(f"Items 11 and 12 agree per question on {arm} @{b}",
                    np.allclose(hot[b][arm], rer[b][arm].reindex(hot[b].index)))
    hot[b] = hot[b].join(rer[b][["reranker_topk", "reranker_plus_supervised"]])

report_true("3,689 test questions, five seeds of the 10-question logistic selector",
            len(hot[512]) == 3689 and curve[curve.name == "logistic_n10"].seed.nunique() == 5)

print("\nItem 11: label efficiency (HotpotQA test, n=3,689)")
h = hot[512]
report("11-P1 floor - top-k @512", (h.floor - h.topk_relevance).mean(), -.340)
report("11-P1 fuzzy - top-k @512", (h.fuzzy_20rules - h.topk_relevance).mean(), -.011)
report("11-P2 logistic (n=10) - top-k @512", (h.logistic_n10 - h.topk_relevance).mean(), .055)
report("11-P3 GBM - top-k @512", (h.gbm_full - h.topk_relevance).mean(), .085)
bound("  lower bound (99.17%)", h.gbm_full - h.topk_relevance, 1 - .05 / 6, "lower", .074)
report("11-P4 ceiling - GBM @512", (h.oracle_ceiling - h.gbm_full).mean(), .106)
bound("  lower bound (95%)", h.oracle_ceiling - h.gbm_full, .95, "lower", .1006)
# The verdict is borderline and depends on resampling noise in the fourth decimal, so it is
# checked with the registered draw: one shared index matrix, seed 20260919, discrete quantile.
registered = np.random.default_rng(20260919)
gaps = np.column_stack([h.oracle_ceiling - h[a] for a in
                        ("topk_relevance", "fuzzy_20rules", "logistic_n10", "gbm_full")])
draws = np.vstack([gaps[registered.integers(0, len(gaps), size=(100, len(gaps)))].mean(axis=1)
                   for _ in range(REPLICATES // 100)])
lower = 2 * gaps.mean(axis=0) - np.quantile(draws, .95, axis=0, method="higher")
report_true("  all four arms stay above 0.10 under the registered draw", bool((lower > .10).all()))
report("  GBM lower bound under the registered draw", lower[3], .1006, 4)
report("11-P5 GBM - logistic, full @1024", (hot[1024].gbm_full - hot[1024].logistic_full).mean(), .006)

print("\nItem 12: frozen reranker (HotpotQA test)")
report("12-R1 reranker - top-k @512", (h.reranker_topk - h.topk_relevance).mean(), .051)
bound("  lower bound (98.33%)", h.reranker_topk - h.topk_relevance, 1 - .05 / 3, "lower", .040)
report("12-R2 ceiling - reranker @512", (h.oracle_ceiling - h.reranker_topk).mean(), .140)
bound("  upper bound (98.33%)", h.oracle_ceiling - h.reranker_topk, 1 - .05 / 3, "upper", .148)
gain = {b: hot[b].reranker_topk - hot[b].topk_relevance for b in BUDGETS}
report("12-R3 gain @256 minus gain @1024", (gain[256] - gain[1024]).mean(), .050)
for b, mean, lb in ((512, .051, .042), (1024, .030, .024)):
    diff = hot[b].reranker_plus_supervised - hot[b].reranker_topk
    report(f"12-R4 reranker+GBM - reranker @{b}", diff.mean(), mean)
    bound("  lower bound (99.17%)", diff, 1 - .025 / 3, "lower", lb)
report_true("12-R5 1,004 questions with a positive gap @512",
            int((h.oracle_ceiling - h.reranker_topk > 1e-9).sum()) == 1004)

# --- Item 13 ----------------------------------------------------------------------------
print("\nItem 13: transfer to MuSiQue (n=2,367)")
mus = wide(pd.read_csv(ART / "musique_transfer/curve.csv"))
m = mus[512]
report_true("2,367 questions", len(m) == 2367)
report_true("13-T1 no arm exceeds the ceiling on any question or budget",
            all((mus[b].drop(columns="oracle_ceiling").le(mus[b].oracle_ceiling + 1e-9, axis=0)).all().all()
                for b in BUDGETS))
report("13-T2 reranker - top-k @512", (m.reranker_topk - m.topk_relevance).mean(), .098)
bound("  lower bound (97.5%)", m.reranker_topk - m.topk_relevance, .975, "lower", .086)
report("13-T3 logistic (n=10) - top-k @512", (m.logistic_n10 - m.topk_relevance).mean(), .082)
bound("  lower bound (97.5%)", m.logistic_n10 - m.topk_relevance, .975, "lower", .073)
for b, mean, lb in ((512, .053, .039), (1024, .074, .060)):
    diff = mus[b].reranker_plus_supervised - mus[b].reranker_topk
    report(f"13-T4 reranker+GBM - reranker @{b}", diff.mean(), mean)
    bound("  lower bound (99.17%)", diff, 1 - .025 / 3, "lower", lb)
gap = m.oracle_ceiling - m.reranker_plus_supervised
report("13-T5 ceiling - reranker+GBM @512", gap.mean(), .295)
report("13-T5 share of questions with a positive gap", (gap > 1e-9).mean(), .640)
for b, mean in zip(BUDGETS, (-.006, -.009, .000, .017)):
    report(f"fuzzy - top-k @{b}", (mus[b].fuzzy_20rules - mus[b].topk_relevance).mean(), mean)

# --- Loss decomposition -----------------------------------------------------------------
print("\nLoss decomposition (C1)")
for name, data, values in (("HotpotQA", hot, ((256, .860), (512, .999))),
                           ("MuSiQue", mus, ((256, .695), (512, .942)))):
    for b, ceiling in values:
        report(f"{name} oracle ceiling @{b}", data[b].oracle_ceiling.mean(), ceiling)
for name, data, values in (
        ("HotpotQA", hot, (("topk_relevance", .808), ("logistic_n10", .863),
                           ("reranker_topk", .858), ("reranker_plus_supervised", .910))),
        ("MuSiQue", mus, (("topk_relevance", .496), ("logistic_n10", .578),
                          ("reranker_topk", .594), ("reranker_plus_supervised", .647)))):
    for arm, recall in values:
        report(f"{name} recall of {arm} @512", data[512][arm].mean(), recall)
ARMS = ("topk_relevance", "fuzzy_20rules", "logistic_n10", "gbm_full", "reranker_topk",
        "reranker_plus_supervised")
cells = []
for name, data in (("HotpotQA", hot), ("MuSiQue", mus)):
    for b in BUDGETS:
        means = data[b].mean()
        for arm in ARMS:
            cells.append((name, b, arm, means.oracle_ceiling - means[arm], 1 - means.oracle_ceiling))
large = [c for c in cells if c[1] >= 512]
report_true("selection loss exceeds allocation loss in all 36 cells from 512 tokens up",
            len(large) == 36 and all(c[3] > c[4] for c in large))
report_true("and is over 83% of lost recall in each",
            all(c[3] / (c[3] + c[4]) > .83 for c in large))
allocation = {(c[0], c[2]) for c in cells if c[1] == 256 and c[4] > c[3]}
report_true("allocation loss dominates in the 5 cells named in the paper at 256 tokens",
            allocation == {("HotpotQA", "reranker_plus_supervised"), ("MuSiQue", "logistic_n10"),
                           ("MuSiQue", "gbm_full"), ("MuSiQue", "reranker_topk"),
                           ("MuSiQue", "reranker_plus_supervised")})

# --- Item 6 -----------------------------------------------------------------------------
print("\nItem 6: confound controls (1,000-question prefix)")


def design(series):
    return json.loads((ART / f"confound/series_{series}_design.json").read_text("utf-8"))["cells"]


ref = wide(pd.read_csv(ART / "confound/reference_arms.csv"), "cell_id")
series_a = wide(pd.read_csv(ART / "confound/series_a_rule_count.csv"), "cell_id")
first, last = design("a")[0]["cell_id"], design("a")[-1]["cell_id"]
r15_groups = {present: [c["cell_id"] for c in design("a") if ("R15" in c["rule_ids"]) == present]
              for present in (False, True)}
report_true("102 rule bases", series_a[256].shape == (1000, 102))
for b, without, with_r15, top in ((256, .6370, .6385, .6470), (512, .7970, .7975, .8090),
                                  (1024, .9185, .9185, .9290), (2048, .9965, .9965, .9980)):
    report(f"9 rules, no R15 @{b}", series_a[b][first].mean(), without, 4)
    report(f"20 rules, with R15 @{b}", series_a[b][last].mean(), with_r15, 4)
    report(f"top-k @{b}", ref[b]["REF:topk_relevance"].mean(), top, 4)
    for present, group in r15_groups.items():
        report_true(f"{len(group)} rule bases {'with' if present else 'without'} R15 agree on every question @{b}",
                    series_a[b][group].nunique(axis=1).eq(1).all())
cells_b = [c for c in design("b") if c["size"] == 10]
series_b = pd.read_csv(ART / "confound/series_b_feature_set.csv",
                       usecols=["cell_id", "budget_tokens", "question_id", "gold_recall"])
series_b = wide(series_b[series_b.cell_id.isin([c["cell_id"] for c in cells_b])], "cell_id")
signs: dict[tuple, list[str]] = {}
for c in cells_b:
    signs.setdefault(tuple(sorted(c["explicit_polarity"].items())), []).append(c["cell_id"])
report_true("four sign choices, ten orders each",
            len(signs) == 4 and all(len(ids) == 10 for ids in signs.values()))
for b, low, high in ((256, -.0050, -.0005), (512, .0070, .0110), (1024, .0095, .0160),
                     (2048, .0005, .0020)):
    gains = [series_b[b][ids].mean().mean() - ref[b]["REF:topk_relevance"].mean()
             for ids in signs.values()]
    report(f"mean of ten features - top-k, lowest @{b}", min(gains), low, 4)
    report(f"mean of ten features - top-k, highest @{b}", max(gains), high, 4)

print(f"\n{failures} disagreement(s)")
sys.exit(1 if failures else 0)
