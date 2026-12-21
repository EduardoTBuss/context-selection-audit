# Pré-registro — Item 11: a curva de eficiência de dado, usada como porta de decisão

**Datado e congelado em 2026-09-19, ANTES de treinar qualquer modelo.**
Escrito por: sessão maestro-experimento (Claude Code), a pedido do Eduardo.

Métrica: **recall de parágrafos gold**. Não é acurácia de tarefa. Nenhuma chamada
de LLM está envolvida.

---

## 1. Por que este experimento, e por que AGORA

A §38.3 já designa a curva de eficiência de dado como **o experimento mais
importante do P1**, e a §33.4 já fixou o enquadramento defensável: a contribuição
não é "selecionar contexto sob orçamento" (estado da arte maduro), é fazê-lo com
um controlador **interpretável**, que **degrada suavemente sob ruído** e que
**funciona com pouco dado rotulado**.

Este pré-registro não inventa experimento novo: **antecipa** o que já era
prioritário, e o usa como **porta de decisão** antes de investir semanas no RGB.

### O fato que torna a porta necessária

Medido nesta data sobre 500 perguntas reais do dev:

| orçamento | teto do oráculo | top-k | espaço perdido |
|---|---|---|---|
| 256 | 0,849 | 0,633 | **0,216** |
| 512 | 0,998 | 0,799 | **0,199** |
| 1024 | 1,000 | 0,927 | 0,073 |
| 2048 | 1,000 | 0,998 | 0,002 |

Em 512 tokens **os dois parágrafos gold quase sempre cabem** e o top-k perde 20
pontos. Ou seja: no HotpotQA o gargalo **não é alocação de orçamento — é
estimativa de relevância**. Um controlador sobre relevância + redundância + custo
não conserta uma relevância ruim.

A pergunta que decide o projeto é, então: **as 10 features carregam informação
suficiente para fechar esse gap, ou não?**

## 2. Desenho

- **Treino:** split `train` congelado (1.488 perguntas, `artifacts/splits/hotpotqa_splits.json`).
- **Avaliação:** split `test` congelado (3.689 perguntas). **Nunca o dev**, que já
  foi usado nos itens 2, 3 e 6.
- **Orçamentos:** 256, 512, 1024 na família de testes; 2048 fora, como controle
  de orçamento frouxo (recomendação aceita do parecer estatístico).
- **Features:** as 10 registradas, o mesmo vetor que o seletor lê em runtime.

### 2.1 Os braços

| braço | rótulos que consome | o que testa |
|---|---|---|
| `topk_relevance` | **0** | o baseline de 1 feature |
| `fuzzy_20rules` | **0** | o controlador desenhado à mão |
| `oracle_ceiling` | — | o teto, reportado como teto e nunca como método |
| `logistic_n` | **n** | regressão logística sobre as 10 features |
| `gbm_n` | **n** | gradient boosting raso sobre as 10 features |

`n` varre **0, 10, 25, 50, 100, 250, 500, 1000, 1488** perguntas de treino.
Cada `n < 1488` é amostrado **5 vezes com seeds declaradas**, e a curva reporta
média e dispersão sobre as amostras — um único sorteio de 25 perguntas não
sustenta um ponto de curva.

Os modelos supervisionados entram no **mesmo laço guloso** (`greedy_admit`) dos
outros seletores, trocando apenas a função de score. Sem isso a comparação
mediria o procedimento de admissão, não o scorer.

### 2.2 Por que regressão logística e GBM, e não algo melhor

A §30.1 já os exige como baselines obrigatórios. São escolhidos por serem
**baratos, padrão e sem ajuste fino**: hiperparâmetros ficam no default declarado
da biblioteca e **não são buscados**, porque uma busca de hiperparâmetro no braço
supervisionado e nenhuma no braço fuzzy tornaria a comparação desonesta.

## 3. Previsões falsificáveis

- **P1.** Com `n = 0` nada supera o top-k. (Já medido nos itens 2 e 6; entra como
  controle de sanidade — se falhar, há bug.)
- **P2.** Existe um `n*` finito a partir do qual a logística supera o top-k em
  512 tokens, com IC que exclui zero sob correção de multiplicidade. **Declaro
  que espero `n*` entre 100 e 500.**
- **P3.** 🔴 **A previsão que decide o projeto.** Com o treino inteiro (1.488), o
  melhor modelo supervisionado supera o top-k em **mais de 0,02** de recall em
  pelo menos um orçamento da família.
- **P4.** Nenhum braço chega a menos de 0,10 do teto do oráculo em 512 tokens.
  O gap é grande demais para as features atuais.
- **P5.** O GBM supera a logística em pelo menos um orçamento, indicando que a
  relação entre features e goldness **não é linear** — que é a condição para um
  modelo de regras (ANFIS) ter o que fazer. Se a logística empatar com o GBM, um
  modelo mais expressivo não tem o que capturar.

## 4. Regra de decisão, escrita ANTES

Esta é a parte que torna o item uma porta e não mais um gráfico.

- **Se P3 se confirmar** (supervisionado bate o top-k em >0,02): as features
  carregam sinal. O eixo interpretável tem alvo real, o P2/ANFIS ganha sentido,
  e o RGB passa a ser sobre *proveniência*, não sobre salvar o projeto.
- **Se P3 falhar**: as features são o gargalo, e **nenhuma máquina de regras
  resolve** — nem à mão, nem ANFIS. Nesse caso o P1 é reenquadrado como paper de
  **fronteira e diagnóstico**, e o investimento no RGB passa a ser uma decisão
  de escopo do Eduardo e do Juliano, não uma consequência automática.
- **Se P5 falhar** (logística = GBM): o argumento "precisamos de um modelo de
  regras não-linear" perde a base empírica, e isso tem de ser dito no P2.

⚠️ Nenhuma dessas leituras pode ser trocada depois de ver os números.

## 5. O que este pré-registro NÃO autoriza

- **Não autoriza busca de hiperparâmetro** em nenhum braço.
- **Não autoriza tocar no split `dev`** nem reusá-lo para seleção de modelo: o
  `train` é para treinar, o `test` é para medir uma vez.
- **Não autoriza reportar o oráculo como método.** Ele é teto.
- **Não autoriza concluir nada sobre acurácia de tarefa.** Recall de gold não é
  acurácia, e nenhum LLM é chamado aqui.
- **Não autoriza escrever base de regras nova** (§6.5).

## 6. Artefatos exigidos

- `artifacts/data_efficiency/curve.csv` — uma linha por (braço, n, seed, orçamento, pergunta)
- `artifacts/data_efficiency/summary.json` — `n*` por orçamento, IC por bootstrap agrupado por pergunta
- `artifacts/data_efficiency/oracle_ceiling.json`
- `artifacts/data_efficiency/manifest.json` — commit capturado **no início**, ambiente, seeds, SHA-256
