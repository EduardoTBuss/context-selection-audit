# Proveniência MISTA do grid do Item 6 — declarada antes de retomar

| trecho | commit do código | quando |
|---|---|---|
| `reference_arms.csv`, série A (102/102), série B células 1–135 | `68002cb` | 2026-09-19 18:45–20:23 |
| série B células 136–166 | `da09939` | 2026-09-23 17:45–17:53 (morta pelo SO por falta de memória) |
| série B células 167–258 | `7126c32` (com o patch de memória `fcf078b`) | 2026-09-23 18:29–18:52 (morta de novo pelo SO) |
| série B células 259–268, diagnósticos e `manifest.json` | commit da 3ª retomada (o `environment` do manifesto) | 2026-09-23 |

O `manifest.json` final registra só o commit da retomada. Este arquivo é hasheado por ele.

## Deriva de código entre os dois commits (`git diff --stat 68002cb <retomada>` nos caminhos do grid)

`run_confound_grid.py` (exclui o tier `reranker`, feature 11, para preservar as ordens
semeadas), `experiments/runtime.py` (novo helper de hash), `features/extractors.py`
e `features/cross_encoder.py` (registro da feature 11), `data/cross_encoder_provider.py` (novo).
Nenhuma fórmula de feature 1–10, seletor, motor ou laço de admissão mudou.

## Guarda executada ANTES de retomar — PASS

Script `resume_guard_2026-09-23.py`, relatório `resume_guard_2026-09-23.json`, rodados
no HEAD `aa29809` com os mesmos parâmetros (`--limit 1000 --dense require`, seed 20260919,
10 sorteios):

- G1: `series_a_design.json` e `series_b_design.json` regenerados = gravados; as 135
  células feitas são o prefixo exato do desenho.
- G2: `REF:topk_relevance`, a célula B nº 1 (`B:randomized_00[:1]:n01:position+`) e a
  nº 135 (`B:randomized_04[:10]:n10:connectivity-position+`, 10 features, inclui o canal
  denso) recomputadas: 4.000/4.000 linhas idênticas em cada, 0 divergência.

Leitura: dentro do que foi testado, o código da retomada reproduz o da corrida original.
A mistura de commits é declarada, não um defeito escondido.

## Interrupção por memória — 2026-09-23 ~17:53

O processo foi morto pelo sistema (máquina de 7,7 GB) na série B. Conferido depois:
**166 células, todas com 4.000 linhas**, arquivo terminando em registro completo, nenhuma
célula rasgada. SHA-256 de `series_b_feature_set.csv` nesse estado: `cb395ae2d2fcea6c16302e883a8a45ba1fab9209e1a560ac5d0aa71b5729678b`.
Causa investigada pelo perf-profiler (cache de projeções sem evicção em `pools_for`); o patch
de memória e a checagem de célula rasgada entram ANTES da 2ª retomada, com comportamento
numérico idêntico preso por teste.

A partir deste ponto os CSVs brutos deixam de ser versionados (`.gitignore`); a versão parcial
de 135 células continua no histórico (commit `7b173e2`) e o SHA-256 dos finais vai no manifesto.

## 2ª interrupção por memória — 2026-09-23 ~18:52

Morta pelo sistema em **258/268**, todas as células com 4.000 linhas, arquivo terminando em registro
completo. SHA-256 de `series_b_feature_set.csv` nesse estado: `98accebd180dbb16f9486e02754a40513020dec91615203fa59cd52a4c1b708b`. O grid em si estava plano (patch);
a pressão veio do resto da máquina (servidor Pyright ~1,5 GB indexando as worktrees dos agentes).
