# Item 11 — decisões de implementação, congeladas ANTES de treinar

**Datado e commitado em 2026-09-19, ANTES de qualquer modelo ser ajustado.**
Anexo de `item11_curva_eficiencia_dado.md`. **Não substitui nem reescreve o
pré-registro**: preenche as lacunas operacionais que ele deixou em aberto, e as
congela pelo mesmo motivo — escolher qualquer uma delas depois de ver a curva
seria HARKing com outro nome.

Métrica: **recall de parágrafos gold**. Não é acurácia de tarefa. Nenhuma
chamada de LLM.

---

## D1. O braço `n = 0` é um PISO, não o top-k

O pré-registro varre `n = 0` nos braços supervisionados e a previsão P1 diz que
"com `n = 0` nada supera o top-k". Isso só é falsificável se o braço com zero
rótulos for **distinto** do top-k.

**Decisão:** com `n = 0` o scorer supervisionado não é ajustado e devolve
**score constante**. Sob `greedy_admit` o desempate cai em **ordem de pool**,
então o ponto `n = 0` da curva é o **piso de ordem de pool**: o que se obtém
admitindo o pool na ordem em que ele veio, até o orçamento. É reportado com esse
nome e nunca como "o modelo com zero dados".

## D2. A unidade de amostragem é a PERGUNTA, e as amostras são ANINHADAS

O rótulo é por parágrafo, mas o orçamento de supervisão do §44.3 se paga em
perguntas anotadas. Amostrar parágrafos soltos daria ao modelo meio pool
anotado e não corresponde a nenhum custo real de anotação.

**Decisão:** para cada seed, o split `train` (1.488 perguntas) é permutado uma
vez e os `n` primeiros formam a amostra. Logo a amostra de 25 **contém** a de
10 para a mesma seed. É uma curva de aprendizado sobre o mesmo fluxo de
anotação, e não nove sorteios independentes — reduz variância entre pontos
vizinhos sem tocar na comparação entre braços, que usa as mesmas amostras.

O vetor de treino é **um exemplo por parágrafo** das `n` perguntas sorteadas
(~10 por pergunta), com `y = 1` sse o parágrafo está em `gold_chunk_ids`. O
rótulo é lido do `QuestionRecord`, do lado do avaliador, e **nunca** entra em
`CandidateChunk`.

## D3. As seeds, declaradas por extenso

`SEEDS = (11, 12, 13, 14, 15)`. Cinco amostras por `n < 1488`. Em `n = 1488` a
amostra é o treino inteiro, logo **uma única célula** (não há o que sortear), e
a curva a reporta como ponto sem dispersão.

## D4. Hiperparâmetros: fixados aqui, nunca buscados

O pré-registro §2.2 proíbe busca. Fixo os valores agora, por escrito:

| braço | especificação congelada |
|---|---|
| `logistic_n` | `LogisticRegression(max_iter=1000, random_state=seed)`; todo o resto no default do scikit-learn |
| `gbm_n` | `HistGradientBoostingClassifier(max_depth=3, random_state=seed)`; todo o resto no default |

`max_iter=1000` não é ajuste de desempenho: o default de 100 não converge e
emitiria `ConvergenceWarning`, e um modelo não convergido mede o otimizador, não
as features. `max_depth=3` é a leitura literal de "gradient boosting **raso**"
do §2.1. Nenhum dos dois pode ser mexido depois de ver a curva — se algum
precisar mudar, a mudança é outro pré-registro, datado, e a corrida é refeita.

Features **não são escaladas**: as dez já vivem em [0, 1] por contrato do
`FeatureSpec`. O desbalanceamento (~2 gold em ~10 parágrafos) fica **como está**
(`class_weight=None`), porque `balanced` é uma escolha de tuning e o score só é
usado para **ordenar**, nunca com limiar.

## D5. O teto do oráculo é guloso-gold-primeiro, do mais BARATO ao mais caro

O oráculo entra no mesmo `greedy_admit` que os outros braços, com o score
montado **pelo avaliador** a partir de `record.gold_chunk_ids` — ele não passa
por `CandidateChunk`, e nenhum extrator o vê.

`score = 1 - 0.5 * (token_count / budget)` para gold, `0.0` para o resto. Duas
propriedades, e as duas importam:
1. todo gold vem antes de todo não-gold;
2. entre golds, o **mais barato primeiro** — que é a regra ótima para maximizar
   a *contagem* de itens admitidos sob um teto de tokens. Um oráculo que
   ordenasse gold em ordem de pool poderia gastar o orçamento no gold grande e
   bloquear o pequeno, e reportaria um teto **abaixo** do teto real.

Continua sendo teto, nunca método (§5 do pré-registro).

## D6. Todos os braços passam pelo MESMO laço, e o score é uma consulta

`selectors/_common.greedy_admit` é fonte única. O `topk` deste item **não** é
`BaselineTopKSelector`: é `greedy_admit` com `score = relevance`. Fica um teste
de equivalência preso aos dois, porque se eles divergirem o item 11 e os itens
2/3/6 deixam de ser comparáveis.

Os scores de `topk`, `logistic`, `gbm` e `oracle` **não dependem do que já foi
admitido**, então são pré-computados em lote por (chunk, orçamento) e o
`score_fn` vira uma consulta em dicionário. Isso é decisão de custo, não de
método: o laço continua sendo literalmente o mesmo código. O `fuzzy_20rules` é o
único cujo score é dinâmico (redundância efetiva contra o já selecionado) e
roda sem pré-cômputo.

## D7. `token_cost` é recalculado por orçamento

É a única das dez features com `budget_dependent=True`. O cache de features
guarda `token_count` e as nove features independentes de orçamento; `token_cost`
é recomputado **pelo registry** para cada orçamento. Não existe segunda fórmula.

## D8. O que esta corrida NÃO faz

- não toca no split `dev`;
- não roda o MuSiQue (é o item 12, corrida separada, sem retuning);
- não escreve base de regras nova (`rule_base_for` continua levantando
  `NotImplementedError`);
- não reporta acurácia de tarefa.

---

## Adendo — D9 e D10, acrescentadas em 2026-09-19 ao implementar

**Ainda ANTES de qualquer modelo ser ajustado e de qualquer número existir.** As
duas apareceram ao escrever o código, não ao olhar resultado, e ficam aqui pelo
mesmo motivo que D1–D8: decidi-las depois seria escolher o número.

### D9. Um modelo por (n, seed, ORÇAMENTO), não um modelo para todos

`token_cost` é a única feature dependente de orçamento (D7), então o vetor de
dez colunas que o seletor lê em 256 tokens **não é** o que ele lê em 1024.

Treinar um único modelo e usá-lo nos quatro orçamentos criaria um descasamento
treino/avaliação numa coluna de dez — pequeno, mas exatamente o tipo de detalhe
que um revisor pede e que não tem resposta boa. **Decisão:** cada célula ajusta
um modelo por orçamento, sobre o vetor daquele orçamento. Custa 4× mais ajustes
de modelos minúsculos, o que é irrelevante, e remove a pergunta.

Consequência que o relatório tem de dizer: `logistic_n` não é um modelo, são
quatro, um por orçamento — e a comparação entre orçamentos é entre pares
treino/avaliação casados, nunca entre transferências.

### D10. `n = 0` e `n = 1488` são célula ÚNICA, por razões opostas

`n = 0` é o piso de ordem de pool (D1): nenhum modelo é ajustado, então não há o
que uma seed mova. `n = 1488` é o treino inteiro (D3): não sobra de onde sortear.

Rodar cinco seeds em qualquer um dos dois produziria cinco células idênticas, e
reportá-las como cinco sorteios colocaria numa figura uma **dispersão de
exatamente zero** ao lado de dispersões reais. Os dois pontos são reportados sem
barra de dispersão, e o texto diz por quê.
