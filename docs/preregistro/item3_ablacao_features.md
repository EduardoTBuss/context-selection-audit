# Pré-registro — Item 3: por que o fuzzy empata (e perde) no HotpotQA

**Datado e congelado em 2026-09-19, ANTES de rodar qualquer ablação.**
Escrito por: sessão maestro-experimento (Claude Code).
As previsões abaixo são falsificáveis e algumas podem estar erradas. O objetivo é
MEDIR, não confirmar.

## 1. A hipótese herdada, que vai ser testada e não assumida

Seção 2 do `docs/handoff_2026-09-19.md`:

> no HotpotQA `reliability` e `recency` são constantes declaradas, então das 5
> entradas do controlador sobram 3 (`relevance`, `redundancy`, `token_cost`), e o
> fuzzy degenera para um top-k com passos extras.

**Esta sessão suspeita que essa hipótese esteja certa na conclusão e errada no
mecanismo.** A derivação abaixo foi feita antes de medir.

## 2. Derivação analítica (feita antes da medição, verificável em 30 s)

No HotpotQA `reliability = recency = 0,5` (constante declarada, §38.2). Nas funções
de pertinência de `engine/fuzzy_rules.py`:

- `low(0,5) = 0,0` (trapézio 0; 0; 0,25; 0,45 — e 0,5 > 0,45)
- `medium(0,5) = 1,0` (pico do triângulo 0,25; 0,50; 0,75)
- `high(0,5) = 0,0` (trapézio 0,55; 0,75; 1; 1 — e 0,5 < 0,55)

Como o t-norma produto (padrão) multiplica as pertinências, **toda regra que exija
`reliability` ou `recency` em `low` ou `high` tem força identicamente zero**.
Sobrevivem 4 das 20 regras:

| regra | consequente | antecedentes |
|---|---|---|
| R02 | 0,14 | relevance=low, reliability=medium |
| R05 | 0,50 | relevance=medium, reliability=medium |
| R08 | 0,70 | relevance=high, reliability=medium |
| R15 | 0,72 | relevance=high, reliability=medium, redundancy=low |

Consequência imediata: **nenhuma regra viva lê `token_cost`**, e `reliability`
entra em todas as quatro com pertinência constante 1,0, ou seja, não discrimina
nada. As entradas efetivas são **`relevance` e `redundancy` — duas, não três.**

Segunda consequência, mais séria: para `relevance ≥ 0,75` só R08 e R15 disparam, e

```
score = (0,70·1 + 0,72·μ_low(redundancy)) / (1 + μ_low(redundancy))
```

que varia apenas em **[0,70; 0,71]**. Ou seja, **todos os candidatos muito
relevantes recebem praticamente o mesmo score**, independentemente de quão
relevantes sejam. A ordenação dentro da faixa de topo passa a ser decidida por
`redundancy` numa banda de 0,01 e, em caso de empate exato, pela ordem canônica do
pool. Isto é um mecanismo plausível para o fuzzy ficar **pior** que o top-k
(item 2): ele perde a capacidade de discriminar entre os melhores candidatos.

## 3. Previsões falsificáveis

Medidas sobre pools reais do HotpotQA dev, orçamentos 256/512/1024/2048.

- **P1.** Exatamente **16 das 20 regras nunca disparam** (força > 0 em zero
  ocasiões de scoring). As que disparam são R02, R05, R08, R15.
- **P2.** Ablacionar `token_cost` (substituir por qualquer constante) muda
  **exatamente zero** seleções. Idem `recency`. Idem `reliability`.
- **P3.** Ablacionar `relevance` destrói o recall, levando-o ao nível de uma
  seleção guiada só por ordem/custo.
- **P4.** Ablacionar `redundancy` muda **poucas, mas não zero**, seleções — é a
  única feature além de `relevance` com qualquer efeito.
- **P5.** Entre candidatos com `relevance ≥ 0,75`, a amplitude do score fuzzy é
  ≤ 0,02, e uma fração grande das perguntas tem pelo menos dois candidatos com
  score idêntico a menos de 1e-9, resolvidos por desempate posicional.
- **P6.** A hipótese do handoff está **errada no mecanismo**: `token_cost` não é
  uma das entradas efetivas, é uma entrada morta.

Se P1 ou P2 falharem, a derivação da seção 2 está errada e tem de ser refeita.

## 4. O que este item NÃO conclui

- Não conclui que lógica fuzzy é inadequada para seleção de contexto. Conclui algo
  muito mais específico: **esta base de 20 regras, neste dataset, opera com 4
  regras e 2 entradas.** As 20 regras são proposta de implementação e nunca foram
  aprovadas pelo Juliano (§43).
- Não conclui nada sobre o RGB, onde `reliability` tem fonte real e as 16 regras
  mortas voltam a viver. A previsão simétrica — de que o mesmo motor se comporta
  de forma diferente no RGB — é o item 7 e não é testada aqui.
- Recall de gold não é acurácia de tarefa. Nenhuma chamada de LLM.

## 5. Artefatos exigidos

- `artifacts/ablation/rule_activation_census.json` — quantas vezes cada uma das 20
  regras disparou, por orçamento.
- `artifacts/ablation/feature_ablation.csv` — por feature ablacionada e orçamento:
  recall, nº de seleções alteradas, sobreposição com o seletor íntegro.
- `artifacts/ablation/score_saturation.json` — amplitude de score na faixa de alta
  relevância e frequência de empates exatos.
- `artifacts/ablation/manifest.json`
