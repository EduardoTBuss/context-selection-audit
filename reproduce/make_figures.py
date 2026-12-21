"""Gera as figuras do paper 1 (ICAART 2027) a partir de artefatos verificados.

Regras de projeto (ver instrucoes da tarefa):
  - Somente descritivo: nenhum teste estatistico novo, nenhum p-valor calculado aqui.
  - Metrica: "gold-paragraph recall" (nunca "accuracy").
  - As saidas em docs/paper/icaart2027/figs/ sao sobrescritas de modo
    deterministico; nenhuma fonte de evidencias e modificada.
  - Anonimato: sem nomes de autor/caminho/repo nas figuras ou nos metadados do PDF.
  - Script deterministico: confere o SHA-256 de cada artefato de entrada contra a
    tabela abaixo e aborta se divergir.

Uso:
    python make_figures.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

# ---------------------------------------------------------------------------
# Caminhos e verificacao de integridade (SHA-256, 16 primeiros hex confirmados
# pelo enunciado da tarefa; o hash completo e calculado e checado aqui).
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts"
# O env 'main' resolve `fuzzy_context` para outro checkout: forca o codigo deste
# worktree antes de qualquer import de fuzzy_context.
sys.path.insert(0, str(REPO_ROOT / "src"))
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(exist_ok=True)

# sha256 completo de cada artefato, conferido nesta sessao com `sha256sum`.
EXPECTED_SHA256 = {
    "reranker/analysis/summary.json":
        "84e54f2ebb37d51679d29c5790e74023cfa7286a6750cefac7002aaf2aaf875a",
    "data_efficiency/oracle_ceiling.json":
        "e7a6eb38ff664bc5a33fc1abc0a3476d21b13511c63d79716ffdc7bc1ac001a8",
    "musique_transfer/analysis/summary.json":
        "7779e6dfcd203607cd5457687e5d0f0813351e86eea58487dfefebbea277747b",
    "ablation/rule_activation_census.json":
        "e68a75c17034b0040e2d99c3b915874b4f175228f72c7eeea9b76ac0c5c6de74",
    "musique_transfer/activation_census.json":
        "81aa9ac83da3765b7c232cd513d515f4b817a2ff14f4a074a48df15f01d6ef43",
    # Item 11: sha256 do CSV completo calculado e registrado nesta sessao
    # (`sha256sum table_resultado_completo.csv`); os 16 primeiros hex batem
    # com a tabela do enunciado (ee6aae4ca889903c).
    "data_efficiency/analysis/table_resultado_completo.csv":
        "ee6aae4ca889903c0ae8c66bda946997eb00c131a50f546e928402adf96771e0",
    "data_efficiency/analysis/summary.json":
        "3cf828557c7add69e0818eab4bcdc6215e3ca053f12f99f328108d819a85bda9",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_artifacts() -> dict[str, Path]:
    resolved = {}
    for rel, expected in EXPECTED_SHA256.items():
        path = ARTIFACTS / rel
        if not path.exists():
            raise FileNotFoundError(f"Artefato ausente: {path}")
        actual = sha256_of(path)
        if actual != expected:
            raise ValueError(
                f"SHA-256 divergente para {rel}\n"
                f"  esperado: {expected}\n"
                f"  obtido:   {actual}\n"
                "Abortando: figura NAO gerada a partir de artefato nao verificado."
            )
        resolved[rel] = path
    return resolved


ARTIFACT_PATHS = verify_artifacts()


def load_json(rel: str):
    with open(ARTIFACT_PATHS[rel], "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Estilo de publicacao: serif 8-9pt, paleta Okabe-Ito (segura para daltonismo),
# sem titulo embutido, PDF vetorial + PNG 300 dpi, metadados anonimos.
# ---------------------------------------------------------------------------

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}

ARM_STYLE = {
    # arm canonico -> (color, marker, label em ingles para a legenda).
    # Mesmo braco = mesma cor/marcador nos paineis (a)/(b) e nas Figs. 2-3.
    "topk_relevance": (OKABE_ITO["orange"], "o", "top-k (BM25)"),
    "fuzzy_20rules": (OKABE_ITO["bluish_green"], "D", "fuzzy (20 rules)"),
    "logistic_n10": (OKABE_ITO["reddish_purple"], "v", "logistic (n=10)"),
    "gbm_full": (OKABE_ITO["sky_blue"], "P", "GBM (full train)"),
    "reranker_topk": (OKABE_ITO["blue"], "s", "cross-encoder reranker"),
    "reranker_plus_supervised": (OKABE_ITO["vermillion"], "^", "reranker + GBM"),
    "oracle_ceiling": (OKABE_ITO["black"], "x", "oracle ceiling (not a method)"),
}

# Ordem canonica dos bracos, usada nos dois paineis da Fig. 1 (e na legenda)
# quando o braco esta disponivel na fonte correspondente.
ARMS_ORDER = [
    "topk_relevance", "fuzzy_20rules", "logistic_n10", "gbm_full",
    "reranker_topk", "reranker_plus_supervised", "oracle_ceiling",
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.6,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Larguras reais do template SCITEPRESS (medidas em main.log):
# \columnwidth = 213.414 pt = 2.955 in; 	extwidth = 449.591 pt = 6.221 in.
# As figuras sao geradas nessa largura, para entrarem em escala 1:1.
ONE_COL_IN = 2.955
TWO_COL_IN = 6.221

ANON_PDF_METADATA = {
    "Creator": "", "Producer": "", "Author": "", "Title": "", "Subject": "",
    "CreationDate": None, "ModDate": None,
}


def save_fig(fig: plt.Figure, stem: str, pad_inches: float = 0.02,
             exact_size: bool = False) -> tuple[Path, Path]:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    if exact_size:
        # Sem bbox_inches="tight": preserva EXATAMENTE o figsize (em polegadas)
        # definido na figura; a margem entre os eixos/legenda e a borda do
        # canvas ja e controlada por subplots_adjust/bbox_to_anchor.
        fig.savefig(pdf_path, format="pdf", metadata=ANON_PDF_METADATA)
        fig.savefig(png_path, format="png", dpi=300, metadata={"Software": ""})
    else:
        # bbox_inches="tight": garante que artistas fora da area dos eixos
        # (ex.: legenda unica compartilhada abaixo dos paineis) nao sejam
        # cortados. pad_inches pequeno (em vez do default 0.1) preserva a
        # largura/altura alvo em polegadas dentro de poucos centesimos.
        fig.savefig(pdf_path, format="pdf", metadata=ANON_PDF_METADATA,
                    bbox_inches="tight", pad_inches=pad_inches)
        fig.savefig(png_path, format="png", dpi=300, metadata={"Software": ""},
                    bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    return pdf_path, png_path


BUDGETS = [256, 512, 1024, 2048]
BUDGET_X = [1, 2, 3, 4]  # posicoes log2 uniformes p/ 256..2048


# ---------------------------------------------------------------------------
# Figura 1: gold-paragraph recall vs budget, HotpotQA (a) e MuSiQue (b).
# ---------------------------------------------------------------------------

def load_data_efficiency_rows():
    with open(ARTIFACT_PATHS["data_efficiency/analysis/table_resultado_completo.csv"],
              "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get_de_recall(rows, arm, n, budget):
    for row in rows:
        if row["arm"] == arm and row["budget_tokens"] == str(budget) and row["n"] == str(n):
            return float(row["mean_gold_recall"])
    raise KeyError(f"linha nao encontrada em table_resultado_completo.csv: arm={arm} n={n} budget={budget}")


def build_fig1():
    e7 = load_json("reranker/analysis/summary.json")
    e9 = load_json("musique_transfer/analysis/summary.json")
    de_rows = load_data_efficiency_rows()

    hotpot_groups = e7["descriptive"]["mean_recall_by_group"]
    musique_groups = e9["descriptive"]["mean_recall_by_group"]

    # Item 11 (table_resultado_completo.csv) e Item E7 (reranker/analysis/
    # summary.json) precisam concordar em topk_relevance e oracle_ceiling,
    # por orcamento, antes de misturar as duas fontes no painel (a). No CSV
    # esses dois bracos tem a coluna "n" vazia (nao dependem de n rotulado).
    checks = []
    max_abs_diff = 0.0
    for b in BUDGETS:
        for arm in ("topk_relevance", "oracle_ceiling"):
            e7_val = hotpot_groups[f"{arm}@{b}"]
            csv_val = get_de_recall(de_rows, arm, "", b)
            diff = abs(e7_val - csv_val)
            max_abs_diff = max(max_abs_diff, diff)
            checks.append({
                "arm": arm, "budget": b, "e7_summary_json": e7_val,
                "table_resultado_completo_csv": csv_val, "abs_diff": diff,
            })
    e6_e7_agree = max_abs_diff < 1e-9

    # mapeamento braco canonico -> (arm no csv, n no csv) para as 3 series
    # extras do painel (a), vindas do Item 11 (mesmo split test, n=3.689).
    hotpot_extra_source = {
        "fuzzy_20rules": ("fuzzy_20rules", ""),
        "logistic_n10": ("logistic_n", "10"),   # media das 5 seeds (11-15)
        "gbm_full": ("gbm_n", "1488"),           # n=1488 = treino completo
    }

    missing_budgets = {}
    if e6_e7_agree:
        hotpot_arms = list(ARMS_ORDER)
        for arm, (csv_arm, csv_n) in hotpot_extra_source.items():
            present = []
            for b in BUDGETS:
                try:
                    get_de_recall(de_rows, csv_arm, csv_n, b)
                    present.append(b)
                except KeyError:
                    pass
            if len(present) < len(BUDGETS):
                missing_budgets[arm] = [b for b in BUDGETS if b not in present]
    else:
        # Fontes nao batem: NAO misturar. Painel (a) fica como antes (so E7).
        hotpot_arms = ["topk_relevance", "reranker_topk", "reranker_plus_supervised", "oracle_ceiling"]

    musique_arms = list(ARMS_ORDER)

    def hotpot_series(arm):
        if f"{arm}@{BUDGETS[0]}" in hotpot_groups:
            return [hotpot_groups.get(f"{arm}@{b}") for b in BUDGETS]
        csv_arm, csv_n = hotpot_extra_source[arm]
        out = []
        for b in BUDGETS:
            try:
                out.append(get_de_recall(de_rows, csv_arm, csv_n, b))
            except KeyError:
                out.append(None)
        return out

    def musique_series(arm):
        return [musique_groups[f"{arm}@{b}"]["mean_recall"] for b in BUDGETS]

    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL_IN, 2.95), sharey=True)

    for ax, arms, series_fn, panel_label in (
        (axes[0], hotpot_arms, hotpot_series, "(a) HotpotQA (n=3,689)"),
        (axes[1], musique_arms, musique_series, "(b) MuSiQue (n=2,367)"),
    ):
        for arm in arms:
            color, marker, label = ARM_STYLE[arm]
            y_raw = series_fn(arm)
            x = [xv for xv, v in zip(BUDGET_X, y_raw) if v is not None]
            y = [v for v in y_raw if v is not None]
            linestyle = "--" if arm == "oracle_ceiling" else "-"
            zorder = 5 if arm == "oracle_ceiling" else 4
            ax.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                     label=label, zorder=zorder)
        ax.set_xticks(BUDGET_X)
        ax.set_xticklabels([str(b) for b in BUDGETS])
        ax.set_xlabel("Context budget (tokens)")
        ax.set_ylim(0.30, 1.03)
        ax.set_title(panel_label, fontsize=8.5)
        ax.grid(True, axis="y", linewidth=0.4, alpha=0.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel("Gold-paragraph recall")

    # legenda unica compartilhada, ordem canonica (ARMS_ORDER), 4 colunas
    handles_by_label = {}
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            handles_by_label.setdefault(li, hi)
    ordered_labels = [ARM_STYLE[arm][2] for arm in ARMS_ORDER if ARM_STYLE[arm][2] in handles_by_label]
    ordered_handles = [handles_by_label[l] for l in ordered_labels]
    fig.legend(ordered_handles, ordered_labels, loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, -0.02), frameon=False,
               fontsize=7.4, handlelength=1.5, columnspacing=0.8, handletextpad=0.4)

    fig.tight_layout(rect=(0, 0.16, 1, 1))

    result = {
        "hotpotqa": {arm: dict(zip(BUDGETS, hotpot_series(arm))) for arm in hotpot_arms},
        "musique": {arm: dict(zip(BUDGETS, musique_series(arm))) for arm in musique_arms},
        "e6_vs_e7_consistency_check": {
            "agree_within_1e-9": e6_e7_agree,
            "max_abs_diff": max_abs_diff,
            "details": checks,
        },
        "hotpot_missing_budgets_by_arm": missing_budgets,
    }
    return save_fig(fig, "fig1_recall_vs_budget"), result


# ---------------------------------------------------------------------------
# Figura 2: censo de ativacao das 20 regras (HotpotQA@512, MuSiQue@512
# produto, MuSiQue@512 minimo), fracao de eventos de pontuacao em que dispara.
# ---------------------------------------------------------------------------

def build_fig2():
    e2 = load_json("ablation/rule_activation_census.json")
    e11 = load_json("musique_transfer/activation_census.json")

    rules = [f"R{i:02d}" for i in range(1, 21)]

    hotpot_512 = e2["512"]
    hotpot_events = hotpot_512["scoring_events"]
    hotpot_frac = {r: hotpot_512["firings_by_rule"][r] / hotpot_events for r in rules}

    musique_prod_512 = e11["product"]["512"]
    musique_prod_events = musique_prod_512["events"]
    musique_prod_frac = {r: musique_prod_512["rule_firings"][r] / musique_prod_events for r in rules}

    musique_min_512 = e11["minimum"]["512"]
    musique_min_events = musique_min_512["events"]
    musique_min_frac = {r: musique_min_512["rule_firings"][r] / musique_min_events for r in rules}

    zero_rules = [r for r in rules if hotpot_frac[r] == 0 and musique_prod_frac[r] == 0
                  and musique_min_frac[r] == 0]

    fig, ax = plt.subplots(1, 1, figsize=(ONE_COL_IN, 4.6))

    y_pos = list(range(len(rules)))[::-1]  # R01 no topo
    bar_h = 0.26

    series = [
        ("HotpotQA@512", hotpot_frac, OKABE_ITO["orange"]),
        ("MuSiQue@512 (product)", musique_prod_frac, OKABE_ITO["blue"]),
        ("MuSiQue@512 (minimum)", musique_min_frac, OKABE_ITO["bluish_green"]),
    ]

    # sombreado de fundo para as regras com zero disparos nas tres series
    for r, y in zip(rules, y_pos):
        if r in zero_rules:
            ax.axhspan(y - 0.5, y + 0.5, color="0.90", zorder=0)

    for i, (label, frac_map, color) in enumerate(series):
        offsets = [y + (1 - i) * bar_h for y in y_pos]
        widths = [frac_map[r] for r in rules]
        ax.barh(offsets, widths, height=bar_h, color=color, label=label, zorder=3)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(rules)
    ax.set_xlabel("Fraction of scoring events firing")
    ax.set_xlim(0, 1.0)
    ax.grid(True, axis="x", linewidth=0.4, alpha=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.28), frameon=False, fontsize=6.3)
    ax.text(0.985, 0.14,
            f"shaded: {len(zero_rules)} rules with zero firings\nin all three series",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.0,
            color="0.35")

    fig.tight_layout()
    return save_fig(fig, "fig2_activation_census"), {
        "hotpotqa_512": hotpot_frac,
        "musique_512_product": musique_prod_frac,
        "musique_512_minimum": musique_min_frac,
        "zero_firing_rules": zero_rules,
        "n_zero_firing_rules": len(zero_rules),
        "hotpot_scoring_events_512": hotpot_events,
        "musique_events_512": musique_prod_events,
    }


# ---------------------------------------------------------------------------
# Figura 3: eficiencia de dado no HotpotQA @512 (logistic_n, gbm_n vs n).
# ---------------------------------------------------------------------------

def build_fig3():
    rows = load_data_efficiency_rows()

    def get_row(arm, n, budget):
        for row in rows:
            if row["arm"] == arm and row["budget_tokens"] == str(budget) and row["n"] == str(n):
                return row
        raise KeyError(f"linha nao encontrada: arm={arm} n={n} budget={budget}")

    n_values = [10, 25, 50, 100, 250, 500, 1000, 1488]

    def series(arm):
        means, lo, hi = [], [], []
        for n in n_values:
            r = get_row(arm, n, 512)
            means.append(float(r["mean_gold_recall"]))
            lo.append(float(r["seed_mean_min"]))
            hi.append(float(r["seed_mean_max"]))
        return means, lo, hi

    logistic_mean, logistic_lo, logistic_hi = series("logistic_n")
    gbm_mean, gbm_lo, gbm_hi = series("gbm_n")

    topk_row = get_row("topk_relevance", "", 512)
    topk_mean = float(topk_row["mean_gold_recall"])

    summary = load_json("data_efficiency/analysis/summary.json")
    n_star = summary["P2"]["n_star"]

    e5 = load_json("data_efficiency/oracle_ceiling.json")
    oracle_512 = e5["by_budget"]["512"]["mean_gold_recall"]

    fig, ax = plt.subplots(1, 1, figsize=(ONE_COL_IN + 0.28, 2.75))

    ax.fill_between(n_values, logistic_lo, logistic_hi,
                     color=OKABE_ITO["reddish_purple"], alpha=0.22, linewidth=0, zorder=2)
    ax.fill_between(n_values, gbm_lo, gbm_hi,
                     color=OKABE_ITO["sky_blue"], alpha=0.22, linewidth=0, zorder=2)

    ax.plot(n_values, logistic_mean, color=OKABE_ITO["reddish_purple"], marker="v",
            label="logistic ($n$ labeled)", zorder=4)
    ax.plot(n_values, gbm_mean, color=OKABE_ITO["sky_blue"], marker="P",
            label="GBM ($n$ labeled)", zorder=4)

    ax.axhline(topk_mean, color=OKABE_ITO["orange"], linestyle=":", linewidth=1.0,
               label="top-k relevance@512 (reference)", zorder=3)
    ax.axhline(oracle_512, color=OKABE_ITO["black"], linestyle="--", linewidth=1.0,
               label="oracle ceiling@512 (not a method)", zorder=3)

    ax.axvline(n_star, color="0.55", linestyle=(0, (1, 1.4)), linewidth=0.9, zorder=1)
    ax.annotate(rf"$n^*\leq{n_star}$", xy=(n_star, ax.get_ylim()[0]),
                xytext=(n_star * 1.1, 0.615), fontsize=6.6, color="0.30",
                ha="left", va="bottom")

    ax.set_xscale("log")
    ax.set_xticks(n_values)
    ax.get_xaxis().set_minor_locator(FixedLocator([]))
    ax.set_xticklabels([str(n) for n in n_values], rotation=45, ha="right")
    ax.set_xlabel("Labeled questions ($n$)")
    ax.set_ylabel("Gold-paragraph recall")
    ax.set_ylim(0.60, 1.02)
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=6.2)

    fig.tight_layout()
    return save_fig(fig, "fig3_data_efficiency"), {
        "n_values": n_values,
        "logistic_mean_recall": dict(zip(n_values, logistic_mean)),
        "logistic_min_max": {n: (lo, hi) for n, lo, hi in zip(n_values, logistic_lo, logistic_hi)},
        "gbm_mean_recall": dict(zip(n_values, gbm_mean)),
        "gbm_min_max": {n: (lo, hi) for n, lo, hi in zip(n_values, gbm_lo, gbm_hi)},
        "topk_relevance_512_reference": topk_mean,
        "oracle_ceiling_512_reference": oracle_512,
        "n_star": n_star,
        "dispersion_definition": "min-max across the 5 seeds (11-15); NOT a standard deviation or CI",
    }



# ---------------------------------------------------------------------------
# Figura 0: decomposicao da perda de recall do braco top-k (BM25) em
# "allocation loss" (1 - oracle: o gold nao cabe no orcamento) e "selection
# loss" (oracle - obtido: o gold cabe mas o selecionador nao o escolhe).
# Mostra a tese central do paper: o orcamento raramente e o gargalo.
#
# Layout: coluna unica (3.3 in de largura), paineis (a)/(b) empilhados.
# Os pares numericos de recall obtido ficam ABAIXO das barras, em preto,
# alinhados por orcamento. Nenhum numero e desenhado dentro das barras estreitas.
# ---------------------------------------------------------------------------

def build_fig0():
    e7 = load_json("reranker/analysis/summary.json")
    e9 = load_json("musique_transfer/analysis/summary.json")

    hg = e7["descriptive"]["mean_recall_by_group"]
    mg = e9["descriptive"]["mean_recall_by_group"]

    def hotpot_recall(arm, b):
        return hg[f"{arm}@{b}"]

    def musique_recall(arm, b):
        return mg[f"{arm}@{b}"]["mean_recall"]

    def decompose(recall_fn):
        out = {}
        for b in BUDGETS:
            topk = recall_fn("topk_relevance", b)
            best = recall_fn("reranker_plus_supervised", b)
            oracle = recall_fn("oracle_ceiling", b)
            out[b] = {
                "topk_relevance": topk,
                "reranker_plus_supervised": best,
                "oracle_ceiling": oracle,
                "topk_selection_loss": oracle - topk,
                "best_selection_loss": oracle - best,
                "allocation_loss": 1.0 - oracle,
            }
        return out

    hotpot = decompose(hotpot_recall)
    musique = decompose(musique_recall)

    color_topk = ARM_STYLE["topk_relevance"][0]
    color_best = ARM_STYLE["reranker_plus_supervised"][0]
    color_selection = OKABE_ITO["yellow"]
    color_allocation = "0.75"

    fig, axes = plt.subplots(2, 1, figsize=(ONE_COL_IN, 3.85))

    bar_w = 0.30
    group_x = list(range(len(BUDGETS)))

    def draw_panel(ax, decomposed, panel_label):
        for gi, b in enumerate(BUDGETS):
            d = decomposed[b]
            for offset, recall_key, sel_key, color in (
                (-0.5 * bar_w - 0.035, "topk_relevance",
                 "topk_selection_loss", color_topk),
                (0.5 * bar_w + 0.035, "reranker_plus_supervised",
                 "best_selection_loss", color_best),
            ):
                x = gi + offset
                recall = d[recall_key]
                selection = d[sel_key]
                allocation = d["allocation_loss"]
                bottoms = [0.0, recall, recall + selection]
                heights = [recall, selection, allocation]
                colors = [color, color_selection, color_allocation]
                hatches = [None, None, "///"]
                for bot, h, c, hatch in zip(bottoms, heights, colors, hatches):
                    ax.bar(x, h, width=bar_w, bottom=bot, color=c,
                           edgecolor="white", linewidth=0.3, zorder=3,
                           hatch=hatch)
        ax.set_ylim(0, 1.0)
        ax.set_xlim(-0.45, len(BUDGETS) - 0.55)
        ax.set_xticks(group_x)
        ax.set_xticklabels([
            f"{b}\n{decomposed[b]['topk_relevance']:.2f}/{decomposed[b]['reranker_plus_supervised']:.2f}"
            for b in BUDGETS
        ], fontsize=8.0)
        ax.tick_params(axis="x", pad=2)
        ax.set_title(panel_label, fontsize=8.0, loc="left")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    draw_panel(axes[0], hotpot, "(a) HotpotQA")
    draw_panel(axes[1], musique, "(b) MuSiQue")

    axes[1].set_xlabel("Context budget (tokens)")

    for ax in axes:
        ax.set_ylabel("Share of recall", fontsize=8.0)
        ax.set_yticks([0.0, 0.5, 1.0])

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=color_topk,
                       label="top-k recall"),
        plt.Rectangle((0, 0), 1, 1, color=color_best,
                       label="reranker+GBM recall"),
        plt.Rectangle((0, 0), 1, 1, color=color_selection,
                       label="selection loss"),
        plt.Rectangle((0, 0), 1, 1, color=color_allocation, hatch="///",
                       label="allocation loss"),
    ]
    fig.subplots_adjust(left=0.16, right=0.99, top=0.955, bottom=0.245, hspace=0.62)
    fig.legend(handles=legend_handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=8.0,
               handlelength=0.9, handleheight=1.0, columnspacing=0.55,
               labelspacing=0.25, handletextpad=0.4)

    return save_fig(fig, "fig0_loss_decomposition", exact_size=True), {
        "hotpotqa": hotpot,
        "musique": musique,
        "definition": {
            "selection_loss": "oracle_ceiling(b) - obtained_recall(b), same budget b",
            "allocation_loss": "1 - oracle_ceiling(b): gold does not fit even with perfect selection",
        },
        "label_rule": "obtained-recall pairs below each budget are top-k/reranker+GBM",
    }


# ---------------------------------------------------------------------------
# Figura 4: escada de ganhos (gap ladder) @512 tokens, HotpotQA (a) e
# MuSiQue (b). Substitui a tabela de contrastes (Tabela 2): todo valor
# impresso aqui e a media pareada usada nos testes confirmatorios daquela
# tabela.
# ---------------------------------------------------------------------------

LADDER_ARMS = [
    "topk_relevance", "logistic_n10", "reranker_topk",
    "reranker_plus_supervised", "oracle_ceiling",
]

LADDER_LABELS = {
    "topk_relevance": "top-k (BM25)",
    "logistic_n10": "logistic ($n$=10)",
    "reranker_topk": "reranker",
    "reranker_plus_supervised": "reranker+GBM",
    "oracle_ceiling": "oracle (reference)",
}


def build_fig4():
    e7 = load_json("reranker/analysis/summary.json")
    e9 = load_json("musique_transfer/analysis/summary.json")
    de_rows = load_data_efficiency_rows()

    hg = e7["descriptive"]["mean_recall_by_group"]
    mg = e9["descriptive"]["mean_recall_by_group"]

    b = 512
    hotpot_vals = {
        "topk_relevance": hg[f"topk_relevance@{b}"],
        "logistic_n10": get_de_recall(de_rows, "logistic_n", 10, b),
        "reranker_topk": hg[f"reranker_topk@{b}"],
        "reranker_plus_supervised": hg[f"reranker_plus_supervised@{b}"],
        "oracle_ceiling": hg[f"oracle_ceiling@{b}"],
    }
    musique_vals = {arm: mg[f"{arm}@{b}"]["mean_recall"] for arm in LADDER_ARMS}

    NOTE_FS = 7.0

    def contrasts(vals):
        # Os quatro contrastes pareados da antiga tab:transfer aparecem
        # diretamente abaixo das barras; os testes estao em tab:prereg.
        return {
            "reranker_topk_minus_topk_relevance": vals["reranker_topk"] - vals["topk_relevance"],
            "logistic_n10_minus_topk_relevance": vals["logistic_n10"] - vals["topk_relevance"],
            "reranker_plus_supervised_minus_reranker_topk": vals["reranker_plus_supervised"] - vals["reranker_topk"],
            "oracle_ceiling_minus_reranker_plus_supervised": vals["oracle_ceiling"] - vals["reranker_plus_supervised"],
        }

    hotpot_contrasts = contrasts(hotpot_vals)
    musique_contrasts = contrasts(musique_vals)

    # A barra e o contraste ficam em areas distintas. O arranjo anterior
    # punha quatro anotacoes sobre barras e valores, ilegivel a 3.3 in.
    fig = plt.figure(figsize=(ONE_COL_IN - 0.05, 5.25))
    gs = fig.add_gridspec(4, 1, height_ratios=[2.35, 0.95, 2.35, 0.95],
                          left=0.36, right=0.94, top=0.965, bottom=0.06,
                          hspace=0.20)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[2])]
    notes = [fig.add_subplot(gs[1]), fig.add_subplot(gs[3])]

    def draw_panel(ax, note, vals, c, panel_label, tags):
        y_pos = list(range(len(LADDER_ARMS)))[::-1]
        for arm, y in zip(LADDER_ARMS, y_pos):
            v = vals[arm]
            ax.barh(y, v, height=0.60, color=ARM_STYLE[arm][0], zorder=3)
            ax.text(v + 0.012, y, f"{v:.3f}", va="center", ha="left",
                    fontsize=8.0, color="black", zorder=4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([LADDER_LABELS[a] for a in LADDER_ARMS], fontsize=8.0)
        ax.set_xlim(0, 1.13)
        ax.set_xticks([0, 0.5, 1])
        ax.grid(True, axis="x", linewidth=0.4, alpha=0.4)
        ax.set_title(panel_label, fontsize=8.2, loc="left", pad=2)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        note.axis("off")
        lines = [
            f"reranker − top-k: +{c['reranker_topk_minus_topk_relevance']:.3f} ({tags['rr']})",
            f"logistic($n$=10) − top-k: +{c['logistic_n10_minus_topk_relevance']:.3f} ({tags['lg']})",
            f"reranker+GBM − reranker: +{c['reranker_plus_supervised_minus_reranker_topk']:.3f} ({tags['gb']})",
            f"oracle − reranker+GBM: {c['oracle_ceiling_minus_reranker_plus_supervised']:.3f} ({tags['or']})",
        ]
        for i, line in enumerate(lines):
            note.text(-0.62, 0.96 - i * 0.25, line, transform=note.transAxes,
                      ha="left", va="top", fontsize=NOTE_FS, color="0.20")

    # Margens e vereditos copiados de tab:prereg (floats_results.tex).
    hotpot_tags = {"rr": "R1, margin 0.10: not conf.",
                   "lg": "11-P2: confirmed",
                   "gb": "R4: ≤0.02 refuted",
                   "or": "descriptive"}
    musique_tags = {"rr": "T2, margin 0: confirmed",
                    "lg": "T3, margin 0: confirmed",
                    "gb": "T4: ≤0.02 refuted",
                    "or": "T5: no saturation, conf."}

    draw_panel(axes[0], notes[0], hotpot_vals, hotpot_contrasts,
               "(a) HotpotQA, 512 tokens", hotpot_tags)
    draw_panel(axes[1], notes[1], musique_vals, musique_contrasts,
               "(b) MuSiQue, 512 tokens", musique_tags)

    return save_fig(fig, "fig4_gap_ladder"), {
        "budget": b,
        "hotpotqa": {"values": hotpot_vals, "contrasts": hotpot_contrasts},
        "musique": {"values": musique_vals, "contrasts": musique_contrasts},
        "rounding": "contrasts rounded to 3 decimals for the on-figure labels; "
                    "tested gains are reported in tab:prereg; residual gaps are descriptive",
    }


# ---------------------------------------------------------------------------
# Figura 5: funcoes de pertinencia low/medium/high (reliability), com
# reliability e recency constantes em 0.5 (sem sinal de proveniencia/
# recencia no dataset) e a consequencia analitica (theorem_dead_rules.py):
# T(0, x) = 0 para qualquer t-norma, logo toda regra que testa low/high em
# reliability OU recency esta morta (16 das 20 regras centrais).
# ---------------------------------------------------------------------------

def build_fig5():
    import fuzzy_context
    assert Path(fuzzy_context.__file__).resolve().is_relative_to(REPO_ROOT), fuzzy_context.__file__
    print("fuzzy_context de:", fuzzy_context.__file__)
    from fuzzy_context.engine.fuzzy_rules import MEMBERSHIP_FUNCTIONS

    xs = [i / 400.0 for i in range(401)]
    curves = {term: [MEMBERSHIP_FUNCTIONS[term](x) for x in xs] for term in ("low", "medium", "high")}

    constant_value = 0.5
    mu_at_constant = {term: MEMBERSHIP_FUNCTIONS[term](constant_value) for term in ("low", "medium", "high")}

    term_style = {
        "low": (OKABE_ITO["blue"], "-"),
        "medium": (OKABE_ITO["bluish_green"], "-"),
        "high": (OKABE_ITO["vermillion"], "-"),
    }

    fig, ax = plt.subplots(1, 1, figsize=(ONE_COL_IN, 2.24))

    for term, (color, ls) in term_style.items():
        ax.plot(xs, curves[term], color=color, linestyle=ls, linewidth=1.2,
                label=f"{term}", zorder=3)

    ax.axvline(constant_value, color="0.25", linestyle=":", linewidth=1.0, zorder=2)
    # Dois pontos suficientes para mostrar o argumento em x=0.5; as igualdades
    # e a consequencia para as regras ficam na legenda LaTeX, fora do grafico.
    ax.plot([constant_value], [mu_at_constant["medium"]], marker="s",
            color=term_style["medium"][0], markersize=4.5, zorder=5)
    ax.plot([constant_value], [mu_at_constant["low"]], marker="o",
            color="0.15", markersize=4.5, zorder=5)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.06)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Reliability or recency (normalized)")
    ax.set_ylabel(r"Membership $\mu$")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3,
              frameon=False, fontsize=8.0, handlelength=1.5,
              columnspacing=0.8)

    fig.subplots_adjust(left=0.17, right=0.98, top=0.96, bottom=0.36)

    return save_fig(fig, "fig5_membership"), {
        "membership_function_params": {
            "low": "trapezoidal(a=0.0, b=0.0, c=0.25, d=0.45) -- fuzzy_rules.py:63",
            "medium": "triangular(a=0.25, b=0.50, c=0.75) -- fuzzy_rules.py:64",
            "high": "trapezoidal(a=0.55, b=0.75, c=1.0, d=1.0) -- fuzzy_rules.py:65",
        },
        "constant_value": constant_value,
        "constant_value_source": "src/fuzzy_context/analysis/theorem_dead_rules.py:38 "
                                  "and src/fuzzy_context/features/primitives.py:26,30",
        "mu_at_constant": mu_at_constant,
        "dead_rules_count": "16 of 20 (src/fuzzy_context/analysis/theorem_dead_rules.py:78-81): "
                             "rules testing low/high on reliability OR recency (both constant 0.5)",
    }


def main():
    (pdf0, png0), data0 = build_fig0()
    (pdf1, png1), data1 = build_fig1()
    (pdf2, png2), data2 = build_fig2()
    (pdf3, png3), data3 = build_fig3()
    (pdf4, png4), data4 = build_fig4()
    (pdf5, png5), data5 = build_fig5()

    print("Figuras geradas:")
    for p in (pdf0, png0, pdf1, png1, pdf2, png2, pdf3, png3, pdf4, png4, pdf5, png5):
        print(" -", p)

    print("\n--- Valores plotados (fig0) ---")
    print(json.dumps(data0, indent=2, ensure_ascii=False))
    print("\n--- Valores plotados (fig1) ---")
    print(json.dumps(data1, indent=2, ensure_ascii=False))
    print("\n--- Valores plotados (fig2) ---")
    print(json.dumps(data2, indent=2, ensure_ascii=False))
    print("\n--- Valores plotados (fig3) ---")
    print(json.dumps(data3, indent=2, ensure_ascii=False))
    print("\n--- Valores plotados (fig4) ---")
    print(json.dumps(data4, indent=2, ensure_ascii=False))
    print("\n--- Valores plotados (fig5) ---")
    print(json.dumps(data5, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
