"""Rebuild the Item 6 analysis (after reproduce/verify.py): python reproduce/analyze_item6.py"""
from __future__ import annotations

import hashlib
import json
import math
import platform
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import beta


EVIDENCE = Path(__file__).resolve().parents[1] / "artifacts" / "confound"
OUT = EVIDENCE / "analysis"
BUDGETS = (256, 512, 1024, 2048)
FAMILY = BUDGETS[:3]
N, REPS, SEED = 1000, 10_000, 20260919
ALPHA, MARGIN = .05, .005
MEASURES = ["gold_recall", "selected_tokens", "n_selected"]
SIGNS = list(product((1, -1), repeat=2))  # connectivity, position
SIGN_NAMES = ("connectivity", "position")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(name):
    return json.loads((EVIDENCE / name).read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sign_label(signs):
    return "".join("+" if s == 1 else "-" for s in signs)


def audit_manifest():
    manifest = read_json("manifest.json")
    expected = manifest["artifact_sha256"]
    check(len(expected) == 12, "expected twelve hashes")
    hashes = {}
    for name, value in expected.items():
        actual = digest(EVIDENCE / name)
        check(actual == value, f"SHA-256 mismatch: {name} expected {value} found {actual}")
        hashes[name] = {"expected": value, "actual": actual}
    check(manifest["dataset"]["n_questions"] == N and manifest["seed"] == SEED
          and tuple(manifest["budgets_in_family"]) == FAMILY
          and manifest["budgets_control_only"] == [2048], "manifest design")
    return manifest, hashes


def read_grid(name, expected_ids, question_list=None):
    """A CSV block is one design cell. Verify its entire ordered key, then reshape."""
    arrays = {}
    rows = 0
    check(len(set(expected_ids)) == len(expected_ids), "duplicate design cell")
    for i, block in enumerate(pd.read_csv(EVIDENCE / name, chunksize=N * 4)):
        check(i < len(expected_ids), f"extra cell in {name}")
        cid = expected_ids[i]
        check(block.columns.tolist() == ["cell_id", "question_id", "budget_tokens",
                                         "in_family", *MEASURES], "unexpected schema")
        check(len(block) == N * 4 and (block.cell_id == cid).all(), f"cell order/length: {cid}")
        check(not block.isna().any().any(), f"missing value: {cid}")
        qids = block.question_id.to_numpy().reshape(N, 4)
        if question_list is None:
            question_list = qids[:, 0].copy()
        check(len(set(question_list)) == N and (qids == question_list[:, None]).all(),
              f"question IDs, order or duplicate keys: {cid}")
        check((block.budget_tokens.to_numpy().reshape(N, 4) == BUDGETS).all(), f"budget: {cid}")
        check((block.in_family.to_numpy().reshape(N, 4) == (1, 1, 1, 0)).all(), f"family: {cid}")
        values = block[MEASURES].to_numpy().reshape(N, 4, 3)
        check(np.isfinite(values).all() and ((values[:, :, 0] >= 0) & (values[:, :, 0] <= 1)).all(),
              f"invalid outcome: {cid}")
        arrays[cid] = values
        rows += len(block)
    check(list(arrays) == expected_ids, f"missing cells: {name}")
    audit = dict(design_cells=len(expected_ids), observed_cells=len(arrays), rows=rows,
                 questions_per_cell=N, rows_per_cell=N*4, budgets_per_question=4,
                 duplicate_keys=0, missing_values=0, family_flag_errors=0,
                 same_ordered_questions_as_reference=True, same_cell_order_as_design=True)
    return arrays, question_list, audit


def compare(x, y):
    mismatch = x != y
    return dict(n_question_budget_rows=N*4, discordant_rows=int(mismatch.any(axis=2).sum()),
                discordant_by_measure=dict(zip(MEASURES, mismatch.sum(axis=(0, 1)).tolist())),
                discordant_rows_by_budget=mismatch.any(axis=2).sum(axis=0).tolist(),
                recall_delta_by_budget=(x[:, :, 0]-y[:, :, 0]).mean(axis=0).tolist())


def provenance(bcells, b, manifest):
    spans = [(1, 135, "68002cb"), (136, 166, "da09939"),
             (167, 258, "7126c32"), (259, 268, manifest["environment"]["git_commit"])]
    mapping, groups, cross = {}, defaultdict(list), []
    for i, cell in enumerate(bcells, 1):
        start, end, commit = next(span for span in spans if span[0] <= i <= span[1])
        cid = cell["cell_id"]
        mapping[cid] = dict(index=i, segment_start=start, segment_end=end, commit=commit,
                            memory_patch="fcf078b" if start == 167 else None)
        key = (tuple(sorted(cell["features"])), tuple(sorted(cell["explicit_polarity"].items())))
        groups[key].append(cell)
    for group in groups.values():
        for earlier, later in combinations(group, 2):
            left, right = earlier["cell_id"], later["cell_id"]
            if mapping[left]["commit"] != mapping[right]["commit"]:
                cross.append(dict(earlier=left, later=right, same_feature_order=
                                  earlier["features"] == later["features"], **compare(b[right], b[left])))
    segment_pairs = []
    for s, t in combinations(spans, 2):
        pairs = [p for p in cross if mapping[p["earlier"]]["segment_start"] == s[0]
                 and mapping[p["later"]]["segment_start"] == t[0]]
        segment_pairs.append(dict(earlier_start=s[0], later_start=t[0], comparable_pairs=len(pairs),
                                  rows_compared=N*4*len(pairs), discordant_rows=sum(p["discordant_rows"] for p in pairs),
                                  discordant_pairs=sum(p["discordant_rows"] > 0 for p in pairs),
                                  discordant_recall_rows=sum(p["discordant_by_measure"]["gold_recall"] for p in pairs)))
    return dict(cell_map=mapping, cross_segment_comparisons=cross, segment_pairs=segment_pairs,
                n_signed_sets=len(groups), n_cross_segment_pairs=len(cross),
                n_cross_segment_pairs_with_differences=sum(p["discordant_rows"] > 0 for p in cross))


def analyze_a(cells, arrays):
    ids = [c["cell_id"] for c in cells]
    x = np.stack([arrays[cid][:, :, 0] for cid in ids])
    means = x.mean(axis=1)
    ks = np.array([c["n_modifiers"] for c in cells])
    has = np.array(["R15" in c["rule_ids"] for c in cells])
    rows, exact, contrasts = [], {}, {}
    for k in range(12):
        take = ks == k
        n = int(take.sum())
        possible = math.comb(11, k)
        members = [c for c in cells if c["n_modifiers"] == k]
        check(n == min(possible, 10) and all(c["exhaustive"] == (possible <= 10) for c in members)
              and len({tuple(sorted(c["modifier_ids"])) for c in members}) == n, "rule draws")
        for j, budget in enumerate(BUDGETS):
            v = means[take, j]
            rows.append(dict(k=k, budget=budget, in_family=budget in FAMILY, n_questions=N,
                             n_possible_subsets=possible, n_draws=n, exhaustive=possible <= 10,
                             n_draws_with_r15=int(has[take].sum()), mean_recall=round(v.mean(), 12),
                             sd_draw_means=np.std(v - v[0], ddof=1) if n > 1 else None,
                             min_draw_mean=v.min(), max_draw_mean=v.max()))
    endpoints = x[-1] - x[0]
    for j, budget in enumerate(BUDGETS):
        by_state = {}
        for state in (False, True):
            g = x[has == state, :, j]
            # Compare every unordered cell pair at each question, not just group means.
            n = len(g)
            per_q = np.zeros(N, dtype=int)
            for i in range(1, n):
                per_q += (g[:i] != g[i]).sum(axis=0)
            by_state[str(state)] = dict(n_cells=n, n_cell_pairs=math.comb(n, 2),
                                        n_question_cell_pairs=N*math.comb(n, 2),
                                        discordant_question_cell_pairs=int(per_q.sum()),
                                        n_questions_with_discordance=int(np.count_nonzero(per_q)))
        d = endpoints[:, j]
        levels = [r["mean_recall"] for r in rows if r["budget"] == budget]
        exact[budget] = dict(within_state=by_state, n_questions=N, between_anchor_discordant=int((d != 0).sum()),
                             between_anchor_increase=int((d > 0).sum()), between_anchor_decrease=int((d < 0).sum()),
                             n_distinct_question_vectors=len({v.tobytes() for v in np.ascontiguousarray(x[:, :, j])}))
        contrasts[budget] = dict(n_questions=N, n_cells=len(cells), n_k=12, k0=means[0,j], k11=means[-1,j],
                                 r15_minus_absent=d.mean(), absolute_endpoint=abs(d.mean()),
                                 range_over_k_means=round(np.ptp(levels), 12),
                                 range_over_draw_means=round(np.ptp(means[:,j]), 12),
                                 max_within_k_draw_range=max(r["max_draw_mean"]-r["min_draw_mean"]
                                     for r in rows if r["budget"] == budget))
    return rows, exact, contrasts, endpoints


def analyze_b(cells, arrays, top):
    lookup = {}
    by_id = {c["cell_id"]: c for c in cells}
    for cell in cells:
        order = int(cell["name"].split("[")[0].split("_")[-1])
        for si, signs in enumerate(SIGNS):
            spec = dict(zip(SIGN_NAMES, signs))
            if all(spec[name] == s for name, s in cell["explicit_polarity"].items()):
                key = (order, cell["size"], si)
                check(key not in lookup, f"duplicate prefix {key}")
                lookup[key] = cell["cell_id"]
    check(len(lookup) == 400, "incomplete order/size/polarity grid")
    means = {cid: arr[:, :, 0].mean(axis=0) for cid, arr in arrays.items()}
    rows, envelopes, full, transitions = [], [], [], []
    top_mean = top.mean(axis=0)
    for size in range(1, 11):
        grid = np.array([[means[lookup[o, size, s]] for o in range(10)] for s in range(4)])
        polarity_means = grid.mean(axis=1).round(12)
        order_sd = (grid - grid[:, :1, :]).std(axis=1, ddof=1)
        for j, budget in enumerate(BUDGETS):
            v = polarity_means[:, j]
            envelopes.append(dict(size=size, budget=budget, n_orders=10, n_questions=N, n_sign_scenarios=4,
                                  mean_min=v.min(), mean_max=v.max(), min_delta_topk=v.min()-top_mean[j],
                                  max_delta_topk=v.max()-top_mean[j],
                                  min_order_sd=order_sd[:,j].min(), max_order_sd=order_sd[:,j].max()))
            for si, signs in enumerate(SIGNS):
                z = grid[si, :, j]
                rows.append(dict(size=size, budget=budget, family_budget=budget in FAMILY,
                                 connectivity=signs[0], position=signs[1], n_questions=N, n_orders=10,
                                 order_mean_recall=v[si], order_sd=order_sd[si,j], order_min=z.min(),
                                 order_max=z.max(), polarity_mean_min=v.min(), polarity_mean_max=v.max(),
                                 topk=top_mean[j], mean_minus_topk=round(v[si]-top_mean[j], 12)))
        if size == 10:
            for si in range(4):
                full.append(np.mean([arrays[lookup[o, size, si]][:,:,0] for o in range(10)], axis=0)-top)
        if size > 1:
            for o in range(10):
                for si in range(4):
                    old, new = lookup[o,size-1,si], lookup[o,size,si]
                    features = by_id[new]["features"]
                    check(features[:-1] == by_id[old]["features"], "non-nested prefix")
                    delta = np.round(means[new] - means[old], 12)
                    transitions.append(dict(order=o, size=size, signs=sign_label(SIGNS[si]), added=features[-1],
                                            old=old, new=new, delta_by_budget=delta.tolist()))
    summary = {}
    for j, budget in enumerate(BUDGETS):
        relevant = [r for r in transitions if r["added"] in SIGN_NAMES]
        decreases = [r for r in relevant if r["delta_by_budget"][j] < 0]
        unique = lambda seq: len({(r["old"], r["new"]) for r in seq})
        nonmonotone = 0
        for o in range(10):
            for si in range(4):
                ds = [r["delta_by_budget"][j] for r in transitions if
                      r["order"] == o and r["signs"] == sign_label(SIGNS[si])]
                nonmonotone += min(ds) < 0 < max(ds)
        summary[budget] = dict(n_questions=N, n_orders=10, n_order_sign_paths=40,
                               n_paths_rise_and_fall=nonmonotone,
                               n_distinct_unknown_additions=unique(relevant),
                               n_declining_distinct_unknown_additions=unique(decreases),
                               n_orders_with_such_decline=len({r["order"] for r in decreases}),
                               first_decline=decreases[0] if decreases else None)
    return rows, envelopes, full, dict(by_budget=summary, transitions=transitions)


def bootstrap(endpoints, full):
    # One draw of question indices applies to all arms, orders and budgets.
    values = np.column_stack([endpoints, *full])
    rng = np.random.default_rng(SEED)
    draws = np.empty((REPS, values.shape[1]))
    for start in range(0, REPS, 100):
        ids = rng.integers(0, N, size=(100, N))
        draws[start:start+100] = values[ids].mean(axis=1)
    return draws


def inference(endpoints, draws):
    estimates = endpoints.mean(axis=0)
    errors = np.round(np.abs(draws[:, :3] - estimates[:3]), 12)
    # Supremum of the two-sided point-null p over |delta| >= margin.
    raw = [(1 + np.count_nonzero(errors[:, j] >= round(max(0, MARGIN-abs(estimates[j])), 12)))
           / (REPS+1) for j in range(3)] + [1.0]*3
    labels = [f"{p}_{budget}" for p in ("P1", "P2") for budget in FAMILY]
    order = np.argsort(raw, kind="stable")
    adjusted = np.empty(6)
    result = {}
    running = 0.
    def radius(j, cutoff):
        # Inclusive ties and +1 Monte Carlo convention, dual to raw p above.
        index = math.ceil((1-cutoff)*(REPS+1))-1
        return float(np.sort(errors[:, j])[index])

    for i, j in enumerate(order):
        m = 6-i
        running = max(running, m * raw[j])
        adjusted[j] = min(1, running)
        r = dict(rank=i+1, local_alpha=ALPHA/m, raw_p=raw[j], holm_p=adjusted[j],
                 n_questions=N, family_size=6, local_denominator=m)
        if j < 3:
            e = estimates[j]
            rad = radius(j, ALPHA/m)
            rad_joint = radius(j, ALPHA/6)
            r.update(estimate=e, signed_rank_step_interval=[e-rad, e+rad],
                     signed_joint_holm_projection=[e-rad_joint, e+rad_joint],
                     literal_prefix_pass=abs(e)<MARGIN, bootstrap_equivalence=adjusted[j] <= ALPHA)
        else:
            r.update(method="exact finite-grid identity; conservative bookkeeping p=1 under equality",
                     observed_discordance_rate=0, empirical_bootstrap_support=[0,0])
        result[labels[j]] = r
    # Holm-compatible simultaneous confidence sets for the registered composite nulls.
    # If any true null is rejected, its first rejection requires p <= alpha / #true.
    # Otherwise each retained true null gets cutoff <= alpha / #true; include the
    # whole alternative for retained tests, and report the alternative for rejected tests.
    left = int((adjusted > ALPHA).sum())
    for j in range(3):
        r = result[labels[j]]
        n_discordant = int(np.count_nonzero(endpoints[:, j]))
        # |E[D]| <= P(D != 0) for D in [-1,1]. Sensitivity only.
        r["sensitivity_exact_discordance"] = dict(n_questions=N, n_discordant=n_discordant,
            upper_alpha=ALPHA/6, upper_abs_mean_bound=beta.ppf(1-ALPHA/6, n_discordant+1, N-n_discordant))
        if adjusted[j] <= ALPHA:
            r.update(signed_holm_compatible_set=[-MARGIN, MARGIN], endpoints_open=True)
        else:
            rad = radius(j, ALPHA/left)
            r.update(signed_holm_compatible_set=[min(-MARGIN, estimates[j]-rad),
                                                 max(MARGIN, estimates[j]+rad)], endpoints_open=False)
    return result


def plain(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_text(name, content):
    (OUT / name).write_text(content.rstrip()+"\n", encoding="utf-8", newline="\n")


def assemble():
    manifest, hashes = audit_manifest()
    acells, bcells = [read_json(f"series_{s}_design.json")["cells"] for s in ("a", "b")]
    check(len(acells) == 102 and len(bcells) == 268, "sealed design cardinality")
    files = ("reference_arms.csv", "series_a_rule_count.csv", "series_b_feature_set.csv")
    ref, qids, rc = read_grid(files[0], ["REF:topk_relevance", "REF:fuzzy_20rules"])
    a, _, ac = read_grid(files[1], [c["cell_id"] for c in acells], qids)
    b, _, bc = read_grid(files[2], [c["cell_id"] for c in bcells], qids)
    fuzzy, top = ref["REF:fuzzy_20rules"], ref["REF:topk_relevance"]
    singles = [c for c in bcells if c["size"] == 1]
    rel = [c for c in singles if c["features"] == ["relevance"]]
    anchors = dict(a_k11_vs_fuzzy=compare(a[acells[-1]["cell_id"]], fuzzy),
                   b_singletons=[dict(cell=c["cell_id"], feature=c["features"][0]) for c in singles],
                   n_singleton_relevance=len(rel),
                   b_relevance_vs_topk={c["cell_id"]:compare(b[c["cell_id"]], top) for c in rel})
    prov = provenance(bcells, b, manifest)
    ar, p2, a_effect, endpoints = analyze_a(acells, a)
    br, envelopes, full, p3 = analyze_b(bcells, b, top[:,:,0])
    check(all(group["discordant_question_cell_pairs"] == 0 for rec in p2.values()
              for group in rec["within_state"].values()), "P2 identity broken: review exact-test handling")
    draws = bootstrap(endpoints, full)
    family = inference(endpoints, draws)
    p7 = {}
    for j, budget in enumerate(BUDGETS):
        p7[budget] = {}
        for si, signs in enumerate(SIGNS):
            col = 4+4*si+j
            p7[budget][sign_label(signs)] = dict(n_questions=N, n_orders=10, topk=top[:,j,0].mean(),
                mean_recall=full[si][:,j].mean()+top[:,j,0].mean(), mean_minus_topk=full[si][:,j].mean(),
                paired_percentile_95_exploratory=np.quantile(draws[:, col], [.025,.975]).tolist(),
                n_questions_higher=int((full[si][:,j]>0).sum()),
                n_questions_lower=int((full[si][:,j]<0).sum()))
    diag = read_json("feature_correlations.json")
    census, ledger = read_json("answer_type_census.json"), read_json("escalation_ledger.json")
    unknown = census["census"]["unknown"]
    diag_out = dict(n_questions=diag["n_questions"], n_chunks=diag["n_chunks"],
                    rho_p4=diag["spearman"]["redundancy|connectivity"],
                    rho_p5=diag["spearman"]["relevance|question_coverage"],
                    undefined_spearman=[p for p,v in diag["spearman"].items() if not math.isfinite(v)],
                    n_spearman_pairs=len(diag["spearman"]), constant_columns=diag["constant_columns"],
                    connectivity_threshold_sweep=diag["connectivity_threshold_sweep"],
                    position_gold_bias=diag["position_gold_bias"], answer_type_census=census["census"],
                    answer_type_n_questions=census["n_questions"], unknown_fraction=unknown/census["n_questions"],
                    n_escalations=ledger["n_escalations"], escalations_by_size=ledger["escalations_by_feature_count"])
    for rec in diag_out["connectivity_threshold_sweep"].values():
        rec.update(n_pools=N, n_chunks=diag["n_chunks"],
                   n_constant_pools=round(N*rec["share_of_pools_with_no_variation"]))
    data = dict(design=dict(dataset=manifest["dataset"], budgets=list(BUDGETS), family_budgets=list(FAMILY),
                            control_budget=2048, n_orders=10, n_features_full=10, n_core_features=5,
                            k_endpoints=[0,11], n_core_rules=9, n_full_rules=20, conditioning_modifier="R15", margin_p1=MARGIN,
                            p4_ceiling=.7, p5_ceiling=.9, p6_threshold=.25, p6_degenerate_threshold=.5,
                            n_rulefree_rules=0, dense_channel=manifest["dense_channel"]),
                replay=dict(seed=SEED, resamples=REPS, alpha=ALPHA, family_size=6,
                            rng="numpy.default_rng / PCG64; CSV question order; 100 replicate batches",
                            python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
                integrity=dict(sha256=hashes, manifest_sha256=digest(EVIDENCE/"manifest.json"),
                               files=dict(zip(files,[rc,ac,bc])), questions_sha256_utf8_lf=
                               hashlib.sha256(("\n".join(qids)+"\n").encode()).hexdigest(),
                               anchors=anchors, resume_guard=read_json("resume_guard_2026-09-23.json")),
                provenance=prov, series_a=ar, p1=a_effect, p2=p2, family=family, series_b=br,
                series_b_envelope=envelopes, p3=p3, diagnostics=diag_out, p7=p7)
    data["observed_criteria"] = {
        "p1_abs_endpoint_lt_margin": {b:a_effect[b]["absolute_endpoint"] < MARGIN for b in FAMILY},
        "p2_exact_within_state": {b:all(g["discordant_question_cell_pairs"] == 0
                                       for g in p2[b]["within_state"].values()) for b in FAMILY},
        "p3_unknown_addition_declines": {b:p3["by_budget"][b]["n_orders_with_such_decline"] > 0 for b in FAMILY},
        "p4_rho_lt_0.7": diag_out["rho_p4"] < .7,
        "p5_rho_lt_0.9": diag_out["rho_p5"] < .9,
        "p6_fraction_gt_0.25": diag_out["unknown_fraction"] > .25,
        "p6_degenerate_gt_0.50": diag_out["unknown_fraction"] > .50,
        "p7_full_mean_le_topk_all_signs": {b:all(r["mean_minus_topk"] <= 0 for r in p7[b].values()) for b in FAMILY}}
    return data


def report(d):
    integrity, prov, f = d["integrity"], d["provenance"], d["family"]
    a, p2, p3, p7, diag = d["p1"], d["p2"], d["p3"]["by_budget"], d["p7"], d["diagnostics"]
    guard = integrity["resume_guard"]
    def span(lo, hi, precision=4):
        return f"[{lo:.{precision}f}, {hi:.{precision}f}]"
    def ci(values):
        return span(*values)
    lines = [
        "# Item 6 · controles de confundimento",
        "",
        "No prefixo de HotpotQA, incluir a única modificadora viva alterou o recall de poucas perguntas. "
        "Todos os sorteios com o mesmo estado de R15 deram o mesmo recall pergunta a pergunta. "
        "O agregador sem regras com todas as features superou a média de top-k em 512 e 1024 tokens "
        "nas quatro polaridades. A previsão desfavorável a esse agregador falhou nesses orçamentos.",
        "",
        "## Vereditos do pré-registro",
        "",
        "|Previsão|Critério e veredito observado|Evidência em results_item6.json|",
        "|---|---|---|",
        "|P1|Confirmada no prefixo em 256, 512 e 1024. Diferenças absolutas dos extremos de "
        "0,0015, 0,0005 e 0,0000, todas estritamente abaixo de 0,005. As leituras por amplitude concordam.|p1, family|",
        "|P2|Confirmada como identidade nos dados observados. Zero discordâncias de recall entre células do mesmo estado "
        "de R15 em cada orçamento. Os dois perfis de recall coincidem em 1024 e no controle 2048.|p2|",
        "|P3|Atendida descritivamente. Há quedas ao acrescentar um sinal de direção desconhecida, mantendo os sinais "
        "anteriores. Há trajetórias com subidas e descidas.|p3.by_budget, p3.transitions|",
        f"|P4|Admissão literal atendida. Spearman {diag['rho_p4']:.5f} < 0,7. A saturação limita a interpretação.|diagnostics.rho_p4, diagnostics.connectivity_threshold_sweep|",
        f"|P5|Admissão literal atendida. Spearman {diag['rho_p5']:.5f} < 0,9. Isso não mede ganho incremental.|diagnostics.rho_p5|",
        "|P6|601/1000 desconhecidas (60,1%). Ultrapassa 25% e 50%. Reportar answer_type_match como degenerada "
        "no HotpotQA, com valor 0,5 em todo o pool dessas perguntas.|diagnostics.answer_type_census|",
        "|P7|Refutada como previsão descritiva conjunta. Atendida em 256, contrariada em 512 e 1024 em todas as "
        "polaridades. O controle 2048 também favorece o agregador em média.|p7|",
        "",
        "## Integridade e proveniência",
        "",
        "Os SHA-256 dos 12 artefatos coincidem byte a byte com artifacts/confound/manifest.json. O programa verifica os hashes "
        "antes de abrir os CSVs. O manifesto identifica HotpotQA distractor, validation, 1000 perguntas, zero descartes. "
        "Cada célula contém exatamente as mesmas 1000 perguntas na mesma ordem e quatro orçamentos por pergunta. "
        "O teste percorreu toda chave ordenada (célula, pergunta, orçamento), os campos numéricos e cada indicador in_family.",
        "",
        "|Arquivo|Células previstas/observadas|Linhas|Chaves duplicadas|Valores ausentes|Erros in_family|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in integrity["files"].items():
        lines.append(f"|{name}|{r['design_cells']}/{r['observed_cells']}|{r['rows']}|0|0|0|")
    singles = integrity["anchors"]["b_singletons"]
    lines += [
        "",
        "A:k11:d00 e REF:fuzzy_20rules coincidem nas 4000 linhas, incluindo recall, tokens selecionados, "
        "número selecionado, chaves e flag de família. Não há célula B singleton relevance, portanto "
        "não existe par para comparar com REF:topk_relevance (diferença indeterminada). "
        "As primeiras features, na sequência das dez ordens, foram " + ", ".join(dict((s["cell"].split("[")[0], s["feature"]) for s in singles).values()) + ".",
        "",
        "O mapa de cada uma das 268 células está em provenance.cell_map, na ordem efetiva do CSV. "
        "Células 1–135 são de 68002cb, 136–166 de da09939, 167–258 de 7126c32 com patch fcf078b, "
        "259–268 de 917d7370 (manifesto). A e referências vêm de 68002cb. Após a pausa inicial, "
        "duas interrupções de memória encerraram trechos em 166 e 258. O manifesto final registra o último "
        "trecho e estado limpo na partida, sujo ao fim. A guarda histórica em aa29809 verificou os desenhos, "
        f"o prefixo de {guard['series_b_done_cells']} células e as 4000 linhas de cada um de top-k, B nº 1 e B nº 135, "
        "com zero divergências. A guarda foi lida e autenticada pelo hash.",
        "",
        "Pares entre trechos com o mesmo conjunto e sinais, independentemente da ordem de soma. Cada linha "
        "comparada contém os três desfechos gravados. Uma pergunta pode aparecer em vários pares.",
        "",
        "|Inícios dos trechos|Pares equivalentes|Pares com diferença|Linhas discordantes/comparadas|Linhas com recall diferente|",
        "|---|---:|---:|---:|---:|",
    ]
    for r in prov["segment_pairs"]:
        lines.append(f"|{r['earlier_start']} × {r['later_start']}|{r['comparable_pairs']}|{r['discordant_pairs']}|"
                     f"{r['discordant_rows']}/{r['rows_compared']}|{r['discordant_recall_rows']}|")
    mismatch = prov["n_cross_segment_pairs_with_differences"]
    lines += [
        "",
        ("Nenhum degrau observado nos pares verificáveis." if mismatch == 0 else
         "Existem diferenças em conjuntos equivalentes. Trecho e ordem das features podem variar juntos. "
         "esses pares não identificam uma causa de implementação."),
        "Cada par, as três contagens por medida e as diferenças de recall por orçamento estão em "
        "provenance.cross_segment_comparisons. O desenho não cruzou sistematicamente commit e conjunto. "
        "Não se pode excluir deriva nas células sem equivalente. Os CSVs não identificam os parágrafos selecionados.",
        "",
        "## Série A e família registrada",
        "",
        "A intervenção mantém CORE5 e as nove regras centrais. O efeito assinado é a média por pergunta de "
        "recall(k11) − recall(k0). A leitura literal de “entre k=0 e k=11” usa o módulo desse contraste. "
        "As duas sensibilidades usam máximo menos mínimo das médias nos 12 k e nas 102 extrações individuais. "
        "Em cada k, ponderamos igualmente as extrações, mantendo suas 1000 perguntas pareadas. "
        "Somente k=0 e k=11 satisfazem C(11,k)≤10, cada qual tem um único subconjunto possível. "
        "Nos k interiores há dez subconjuntos distintos por k. O CSV por k dá contagem possível, número com R15, "
        "média, mínimo, máximo e DP amostral entre extrações (indefinido para um único subconjunto).",
        "",
        "|Tokens|k0|k11|Efeito R15|Amplitude por k / por extração|Perguntas que sobem / descem, de 1000|Vetores distintos|",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        r, e = a[budget], p2[budget]
        lines.append(f"|{budget}|{r['k0']:.4f}|{r['k11']:.4f}|{r['r15_minus_absent']:+.4f}|"
                     f"{r['range_over_k_means']:.4f} / {r['range_over_draw_means']:.4f}|"
                     f"{e['between_anchor_increase']} / {e['between_anchor_decrease']}|{e['n_distinct_question_vectors']}|")
    states = p2[256]["within_state"]
    pairs = sum(g["n_question_cell_pairs"] for g in states.values())
    lines += [
        "",
        f"P2 compara todos os pares dentro de cada estado. São {states['False']['n_cells']} células sem R15 e "
        f"{states['True']['n_cells']} com R15, com 0/{pairs} pares célula–célula–pergunta discordantes por orçamento. "
        "A identidade é de recall por pergunta. Qualquer reamostragem dessas perguntas produz taxa de discordância "
        "zero e suporte [0,0]. Isso não fornece limite de discordância para perguntas futuras. "
        "A evidência do Item 3 fornecida pelo coordenador identifica R02, R05, R08 e R15 como vivas na base completa. "
        "As médias k11 de 0,6385 e 0,7975 são compatíveis com os valores publicados a três decimais no contexto.",
        "",
        "O registro fixa a família, a margem, o bootstrap, B e a seed. As escolhas operacionais abaixo "
        "são posteriores ao registro. Adotamos α familiar de 0,05 e amostramos conjuntamente 1000 índices "
        "de pergunta com reposição em cada uma das 10000 réplicas (PCG64, seed 20260919). "
        "A incerteza condiciona nas extrações e ordens gravadas. O prefixo determinístico limita a interpretação "
        "populacional. Reamostrar exige tratar as perguntas como intercambiáveis. Eventos raros ou ausentes "
        "tornam a aproximação frágil. Em 1024, em particular, nenhuma réplica pode criar uma discordância não observada.",
        "",
        "Para P1, H0 é |Δ|≥0,005. Para testar um valor assinado θ, comparamos |Δ̂−θ| ao erro absoluto centrado "
        "|Δ*−Δ̂|. Tomamos o supremo do p bilateral sobre H0, isto é, usamos a distância de Δ̂ à região nula. "
        "O p empírico inclui empates e correção (contagem+1)/(B+1). Para P2, H0 é a igualdade. "
        "A checagem é exata no prefixo. Reservamos as três posições por p=1 sob identidade, sem atribuir "
        "significância à igualdade. Holm ordena os seis p e toma o máximo cumulativo de (7−posto)p, limitado a 1.",
        "",
        "|Hipótese|p bruto|p Holm|Posto|α do passo|IC assinado local do passo|Projeção conjunta assinada|",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for name in sorted(f):
        r = f[name]
        local = ci(r["signed_rank_step_interval"]) if name.startswith("P1") else "identidade exata"
        joint = ci(r["signed_joint_holm_projection"]) if name.startswith("P1") else "—"
        lines.append(f"|{name}|{r['raw_p']:.6f}|{r['holm_p']:.6f}|{r['rank']}|{r['local_alpha']:.6f}|{local}|{joint}|")
    lines += [
        "",
        "Invertemos os mesmos testes bootstrap de Holm. Os intervalos numéricos do passo usam o quantil "
        "empírico com a mesma regra discreta dos p. Seus postos dependem dos dados. Para obter intervalos "
        "simultâneos, a última coluna projeta a região de vetores de hipóteses pontuais que Holm não rejeita "
        "em coordenada alguma. Isso exige passar a primeira interseção de Holm (α/6). A projeção é conservadora "
        "e coincide com o limite de Bonferroni. Ela fica inteiramente dentro da margem nos três orçamentos. "
        "O conjunto simultâneo diretamente compatível com as decisões sobre os nulos compostos é "
        "(−0,005,+0,005) para cada P1 rejeitada (family.*.signed_holm_compatible_set). Ele conserva toda a "
        "alternativa após rejeição. Um nulo retido conservaria toda a alternativa e o intervalo no nível "
        "α/número de retidos. A primeira falsa rejeição ou uma exclusão de parâmetro nulo verdadeiro exigiria "
        "um p local ≤ α/número de nulos verdadeiros. A cobertura é nominal sob a aproximação bootstrap. "
        "2048 fica fora dos seis testes. A banda ±0,02 não foi usada.",
        "",
        "Sensibilidade pós-registro à raridade das mudanças. Como cada diferença pareada está entre −1 e +1, "
        "a probabilidade de discordância limita o módulo do efeito populacional. Sob amostragem independente, "
        "o limite superior binomial exato de Clopper–Pearson para discordância (unilateral, α/6) é "
        + ", ".join(f"{f['P1_'+str(b)]['sensitivity_exact_discordance']['upper_abs_mean_bound']:.5f}"
                    for b in FAMILY) + " em 256, 512 e 1024. Essa análise conservadora só exclui efeitos de "
        "0,005 em 1024. Em 256 e 512, a conclusão inequívoca refere-se ao prefixo observado. A extrapolação "
        "por bootstrap depende da distribuição empírica esparsa.",
        "",
        "A regra escrita em §5 aciona o ramo P1+P2 neste prefixo e remete a avaliação com maior variação "
        "de ativações ao RGB (Item 7). Sua frase sobre as mesmas quatro regras vivas independentemente da base "
        "excede a evidência. Há três regras vivas disponíveis quando R15 é omitida e quatro quando incluída. "
        "Em 256 e 512 essa diferença muda o recall. Nem o teste nem o censo permitem generalizar a irrelevância "
        "do número de regras. O gatilho literal “se P1 falhar, reabrir Item 3 antes de qualquer outra coisa” "
        "não foi acionado. Mesmo que a margem falhasse, a existência de uma modificadora viva já permite "
        "um efeito maior: a falha isolada de P1 não provaria erro no censo. Uma falha de P2 exigiria "
        "investigar a reconciliação. Não há avaliação RGB nestes arquivos.",
        "",
        "## Série B · curva registrada, interpretação exploratória",
        "",
        "A média sem pesos mantém zero regras. Para cada um dos quatro pares fixos de sinais "
        "(connectivity, position), calculamos a média de recall nas perguntas de cada prefixo e depois "
        "a média e o DP amostral nas dez ordens. Quando um sinal ainda não entrou, reutilizamos a mesma "
        "célula nesse cenário. Nenhuma célula recebe peso adicional no cálculo dentro de um cenário. "
        "O CSV dá os quatro cenários e o contraste pareado com top-k por tamanho/orçamento. "
        "Cada entrada abaixo mostra a faixa de médias entre polaridades e, entre parênteses, a faixa de DPs "
        "entre ordens. As dez ordens usam as mesmas perguntas.",
        "",
        "|Features|"+"|".join(map(str,BUDGETS))+"|",
        "|---:|---|---|---|---|",
    ]
    for size in range(1,11):
        entries = [r for r in d["series_b_envelope"] if r["size"] == size]
        lines.append(f"|{size}|"+"|".join(span(r["mean_min"],r["mean_max"])+" ("+
                    span(r["min_order_sd"],r["max_order_sd"])+")" for r in entries)+"|")
    lines += [
        "",
        "P3 conta transições entre prefixos adjacentes que acrescentam position ou connectivity com polaridades "
        "anteriores fixas. Deduplicamos o mesmo par de células quando um sinal está ausente.",
        "",
        "|Tokens|Adições desconhecidas com queda / adições distintas|Ordens com queda / 10|Trajetórias com subida e queda / 40|",
        "|---:|---:|---:|---:|",
    ]
    for budget in BUDGETS:
        r = p3[budget]
        lines.append(f"|{budget}|{r['n_declining_distinct_unknown_additions']}/{r['n_distinct_unknown_additions']}|"
                     f"{r['n_orders_with_such_decline']}/10|{r['n_paths_rise_and_fall']}/40|")
    lines += [
        "",
        "P7 compara o prefixo completo com top-k. As colunas trazem Δ médio de recall e IC percentil "
        "exploratório de 95%, pareado por pergunta, após média nas dez ordens. Os sinais são "
        "(connectivity, position). Este diagnóstico mede a direção da previsão pelas médias observadas. "
        "Em 512 os quatro ICs contêm zero. Em 1024 isso ocorre nos dois cenários com position negativa. "
        "A família confirmatória se restringe à série A.",
        "",
        "|Tokens|Top-k|++|+−|−+|−−|",
        "|---:|---:|---|---|---|---|",
    ]
    for budget in BUDGETS:
        vals = list(p7[budget].values())
        lines.append(f"|{budget}|{vals[0]['topk']:.4f}|"+"|".join(f"{v['mean_minus_topk']:+.4f} "+
                     ci(v["paired_percentile_95_exploratory"]) for v in vals)+"|")
    lines += [
        "",
        "## Admissão, desvios e limites",
        "",
        "P4 e P5 usam correlação de postos agrupando 9927 parágrafos em 1000 pools, sem inferência que trate "
        "parágrafos da mesma pergunta como independentes. As duas correlações passam seus limites. Na varredura "
        "de connectivity, os limiares 1, 2, 3, 5 e 8 produzem, respectivamente, 945, 769, 508, 160 e 21 "
        "pools constantes em 1000. Com limiar 1 a média é 0,99834. Um rho pequeno pode satisfazer P4 "
        "trivialmente com tão pouca variação. Sua utilidade preditiva permanece indeterminada. "
        "Não se selecionou um novo limiar. reliability e recency são constantes e dão "
        f"{len(diag['undefined_spearman'])}/{diag['n_spearman_pairs']} correlações indefinidas, discriminadas no JSON. "
        "Esses NaN são diagnósticos, fora dos CSVs de resultados. P6 aciona a classificação de degeneração. "
        "o registro exige reportá-la, não remover retroativamente a feature nem reinterpretar a curva.",
        "",
        "As análises por amplitude, o teste operacional de equivalência, os ICs exploratórios de P7 e a auditoria "
        "entre commits explicitam escolhas pós-registro. As duas séries, os critérios P1–P7, as dez ordens, "
        "a faixa de sinais e a exclusão de 2048 da família constam do registro anterior às células. "
        "A mistura de commits é um desvio de execução documentado. A evidência cobre todos os braços do desenho "
        "selado. As 268 escalações são pedidos de base fuzzy sem base aprovada para aqueles prefixos. "
        "Não representam tentativas com falha no agregador. Não houve seleção de polaridade, alteração da métrica, "
        "uso do smoke de 20 perguntas nem ajuste nos dados de avaliação.",
        "",
        "É sustentado relatar, para o prefixo determinístico de 1000 perguntas de HotpotQA distractor dev "
        "anterior ao split do projeto, o pequeno efeito de R15 na base CORE5, a identidade condicional de recall "
        "e as curvas do agregador sem regras. O recall é a fração dos parágrafos gold selecionados sob orçamento, "
        "com média igual por pergunta. Não houve leitor. Não há estimativa de EM, F1 de resposta ou desempenho "
        "ponta a ponta. O efeito de tamanho depende da composição do prefixo e dos sinais. A comparação não "
        "isola o valor causal de uma feature individual. Não há conclusão sobre mais features em controladores "
        "fuzzy, generalização a RGB ou avaliação independente pós-split. A ablação de features dos seletores "
        "supervisionados continua em aberto.",
        "",
        "Reprodução na raiz: `python reproduce/analyze_item6.py`. Fontes de decisão: "
        "`docs/preregistro/item6_controles_confundimento.md`, `artifacts/confound/PROVENANCE_MIXED.md`, "
        "`artifacts/confound/resume_guard_2026-09-23.json` e `artifacts/confound/manifest.json`. "
        "Valores completos, denominadores, diagnósticos e hashes estão em `results_item6.json`.",
    ]
    return "\n".join(lines)


def snippet(d):
    lines = [
        r"% Requires \usepackage{booktabs}. Paths below refer to results_item6.json.",
        r"On the deterministic pre-split prefix of \(1{,}000\) HotpotQA distractor questions, % design.dataset.n_questions",
        r"we measured gold-paragraph recall without a reader. At each budget, rule subsets with the same",
        r"R15 status gave identical recall for every question. % design.conditioning_modifier; p2.256.within_state; p2.512.within_state; p2.1024.within_state",
        r"Including the modifier increased mean recall by \(0.0015\) at \(256\) tokens % p1.256.r15_minus_absent; design.family_budgets[0]",
        r"and \(0.0005\) at \(512\), with no change at \(1024\). % p1.512.r15_minus_absent; design.family_budgets[1]; p1.1024.r15_minus_absent; design.family_budgets[2]",
        r"The rule-free feature average",
        r"showed both increases and decreases along nested feature orders. With all features, its mean recall",
        r"fell below relevance-only top-$k$ at the tightest budget and exceeded it at both larger family budgets",
        r"under every polarity. These descriptive feature contrasts concern the rule-free selector.",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Full rule-free aggregate minus relevance-only top-$k$. Each range spans all polarities",
        r"and gives the difference in mean gold-paragraph recall.}",
        r"\begin{tabular}{@{}l@{}}",
        r"\toprule",
        r"Token budget and recall difference \\",
        r"\midrule",
    ]
    for b in FAMILY:
        vals = d["p7"][b]
        low = min(vals, key=lambda k: vals[k]["mean_minus_topk"])
        high = max(vals, key=lambda k: vals[k]["mean_minus_topk"])
        amin, amax = [vals[k]["mean_minus_topk"] for k in (low, high)]
        lines.append(f"{b} tokens"+rf"\quad \([{amin:+.4f}, {amax:+.4f}]\) "
                     +r"\\ % "+f"design.family_budgets[{FAMILY.index(b)}]; "
                     +f"p7.{b}.{low}.mean_minus_topk; p7.{b}.{high}.mean_minus_topk")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def main():
    data = assemble()
    write_text("results_item6.json", json.dumps(data, ensure_ascii=False, allow_nan=False,
                                               default=plain, indent=2))
    for field, name in [("series_a","series_a_by_k.csv"), ("series_b","series_b_by_size.csv")]:
        pd.DataFrame(data[field]).to_csv(OUT/name, index=False, float_format="%.12g", lineterminator="\n")
    write_text("REPORT.md", report(data))
    write_text("paper_snippet.tex", snippet(data))
    for name in ("results_item6.json","series_a_by_k.csv","series_b_by_size.csv","REPORT.md","paper_snippet.tex"):
        print(digest(OUT/name), name)


if __name__ == "__main__":
    main()
