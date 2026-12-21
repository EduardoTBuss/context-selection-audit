# Pré-registro — Item 6: os dois controles de confundimento da §6.3

**Datado e congelado em 2026-09-19, ANTES de rodar qualquer célula do grid.**
Escrito por: sessão maestro-experimento (Claude Code), na sequência dos itens 1–5.
As previsões abaixo são falsificáveis e algumas provavelmente estão erradas. O
objetivo é MEDIR, não confirmar.

Métrica: **recall de parágrafos gold**. Isso **não é acurácia de tarefa** e nenhuma
frase deste documento autoriza falar em EM, F1 de resposta ou desempenho
ponta a ponta. Nenhuma chamada de LLM está envolvida.

---

## 1. O confundimento que este item existe para quebrar

Seção 6.3 do `docs/handoff_2026-09-19.md`:

> Acrescentar feature muda DUAS coisas: mais informação E mais regras. Sem
> controle não se atribui o efeito.

Se a curva de dimensionalidade subir quando se vai de 5 para 7 features, há duas
explicações e o desenho ingênuo não as separa:

- **H-info:** o seletor melhorou porque passou a ver mais sinal;
- **H-regras:** o seletor melhorou porque a base de regras ficou maior, e uma
  base maior teria melhorado mesmo lendo o mesmo sinal.

O grid precisa, então, de duas séries que variam **uma coisa de cada vez**.

## 2. 🔴 A parede, declarada antes de qualquer medição

Existe **exatamente uma** base de regras aprovada neste projeto: as 20 regras
centrais sobre o conjunto `{relevance, reliability, recency, redundancy,
token_cost}`. `rule_base_for()` levanta `NotImplementedError` para qualquer outro
conjunto, de propósito (§6.5), e **este pré-registro não autoriza contornar isso**.

Consequência direta, que muda o que o item 6 pode entregar:

> **Não existe braço fuzzy escrito à mão para 6, 7, 8, 9 ou 10 features, e este
> item não vai criar um.** A série (b) da §6.3 — "mesmo número de regras, variando
> o conjunto de features" — não pode ser rodada com um controlador fuzzy. Ela é
> rodada com um agregador SEM REGRAS, que mantém a complexidade da base de regras
> constante (em zero) enquanto a informação varia. É o que resta que é honesto.

Toda célula do grid que pedir um braço fuzzy sobre um conjunto sem base aprovada
é registrada num **livro de escalação** (`escalation_ledger`) com o conjunto, o
tamanho e o tamanho da grade completa que ele exigiria — em vez de quebrar a
corrida e em vez de fabricar regras. O livro de escalação é um **artefato de
resultado**, não um log de erro: ele é a evidência da fronteira da §6.1.

## 3. Desenho

Dataset: **HotpotQA distractor, dev**, `n = 1000` (o mesmo prefixo determinístico
dos itens 2 e 3, para que os resultados sejam comparáveis linha a linha).

Orçamentos: **256, 512, 1024**. O 2048 fica **fora da família de testes**, por
recomendação aceita do parecer estatístico (`docs/reviews/stats_item2_2026-09-19.md`,
§final: só 24 pares discordantes em 7405; gasta α sem informar). Ele continua
sendo computado e reportado como **controle de orçamento frouxo**, fora da família.

### 3.1 Série A — mesma informação, número de regras variando

- Conjunto de features: **fixo** em `CORE5`, os cinco sinais originais.
- Base de regras: as **9 regras centrais R01–R09** (que cobrem o plano completo
  `relevance × reliability` e garantem que a inferência é definida) **mais `k`
  modificadores sorteados** entre R10–R20, com `k = 0, 1, …, 11`.
- Sorteio: `R = 10` extrações independentes por `k`, com seed declarada
  `20260919`. Quando `C(11, k) ≤ 10`, usa-se o conjunto exaustivo em vez de
  sortear, e isso é marcado no manifesto.
- **Por que sortear e não usar R10, R11, … em ordem:** a ordem dos `rule_id` é a
  ordem em que um humano escreveu as regras. Usá-la seria o mesmo pecado que a
  §6.3 proíbe para features — o resultado teria sido escolhido, não medido.
- **Por que R01–R09 são obrigatórias:** não é conveniência, é cobertura. O motor
  levanta `RuntimeError` quando nenhuma regra dispara, e as 9 centrais são o que
  torna a inferência definida para qualquer vetor de entrada. Um subconjunto
  aleatório sem elas simplesmente não é um controlador.

Eixo medido: recall médio de parágrafos gold, por `k` e por orçamento, com média e
dispersão **sobre as 10 extrações**.

### 3.2 Série B — mesmo "número de regras", conjunto de features variando

- Complexidade da base de regras: **constante e igual a zero**. O braço é um
  agregador sem regras: média das features, cada uma com um **sinal declarado**
  (↑ = mais é melhor, ↓ = menos é melhor).
- Conjuntos de features: prefixos **aninhados** de ordens **aleatorizadas**
  (`randomized_orders`, `n_orders = 10`, seed `20260919`), tamanhos `1 … 10`.
  Prefixo aninhado importa: ir de 5 para 7 **acrescenta** duas features, não troca
  o conjunto.
- **Ordem de entrada:** aleatorizada, não critério declarado. A escolha entre as
  duas é **decisão do Eduardo** (§8.3) e ainda não foi tomada; aleatorizar é a
  opção que não precisa de decisão dele e não deixa uma ordem sortuda carregar o
  resultado. `declared_ranking_order` continua ligado no código para quando ele
  decidir, e a troca exige novo pré-registro datado.

#### 🔴 Sinais que este pré-registro NÃO sabe declarar

| feature | sinal | de onde vem |
|---|---|---|
| `relevance` | ↑ | definição de relevância |
| `dense_score` | ↑ | idem, outro canal |
| `question_coverage` | ↑ | cobrir mais da pergunta é melhor |
| `answer_type_match` | ↑ | conter o tipo pedido é melhor |
| `redundancy` | ↓ | §38.5, duplicar gasta orçamento sem informação |
| `token_cost` | ↓ | orçamento é a restrição |
| `reliability` | ↑ | confiança em proveniência |
| `recency` | ↑ | evidência fresca |
| **`position`** | **🔴 desconhecido** | "Lost in the Middle" prevê forma em U, não monotonia |
| **`connectivity`** | **🔴 desconhecido** | hub pode ser ponte multi-hop ou pode ser ruído genérico |

Para `position` e `connectivity` **declarar um sinal seria escolher o resultado**.
Então elas rodam com **as duas polaridades**, e o relatório traz a faixa entre as
duas, não um número. Se a faixa for larga, a conclusão é "esta feature não tem
direção definida neste dataset", que é um achado e não uma falha.

### 3.3 Braços de referência, em toda célula

- `topk_relevance` — o baseline de 1 feature dos itens 2 e 3.
- `fuzzy_20rules` — o controlador completo sobre `CORE5`, que é o ponto de
  ancoragem com os números já registrados.

## 4. Previsões falsificáveis

- **P1.** A série A é **plana** no HotpotQA: o recall médio varia menos de 0,005
  entre `k = 0` e `k = 11`, em todos os três orçamentos. Motivo derivado do item 3,
  não suposto: 16 das 20 regras têm força identicamente zero quando
  `reliability = recency = 0,5`, e das 11 modificadoras **apenas R15** está viva.
  Adicionar modificadoras mortas não pode mudar um score.
- **P2.** Mais forte e mais arriscada: o recall da série A é **exatamente igual**
  para todos os `k` que contenham ou não contenham R15 do mesmo jeito. Ou seja, a
  série A colapsa em **duas** curvas e não em doze. Se isso falhar, o censo de
  ativação do item 3 está errado.
- **P3.** A série B **não é monotônica** em número de features. Acrescentar uma
  feature de sinal desconhecido a uma média sem pesos deve **piorar** o recall em
  pelo menos um tamanho, em pelo menos uma das 10 ordens.
- **P4.** `connectivity` e `redundancy` têm correlação de Spearman **abaixo de
  0,7** nos pools reais. Esta é a previsão que a feature 9 precisa sobreviver: se
  falhar, a feature 9 é `redundancy` renomeada e tem de ser **removida do
  inventário**, não defendida.
- **P5.** `question_coverage` e `relevance` têm correlação de Spearman **abaixo de
  0,9**. Mesma lógica: se falhar, a feature 8 é BM25 renomeado.
- **P6.** A taxa de `answer_type` desconhecido no HotpotQA fica **acima de 25%**,
  porque o dataset é cheio de pergunta de comparação e de sim/não. Se ficar acima
  de 50%, a feature 10 é majoritariamente a constante 0,5 e cai na mesma
  degeneração que matou 16 regras no item 3 — e nesse caso ela tem de ser
  reportada como degenerada no HotpotQA, exatamente como `reliability` e `recency`.
- **P7.** O agregador sem regras da série B com o conjunto completo de 10 features
  **não supera** o `topk_relevance` em nenhum dos três orçamentos. Média sem peso
  sobre sinais de escalas diferentes é um agregador fraco de propósito; ele está
  ali para segurar a complexidade constante, não para vencer.

## 5. Regra de decisão, escrita antes

- **Série A.** Se P1 e P2 se confirmarem, a conclusão registrada é: *no HotpotQA,
  o número de regras não é uma variável — a base opera com as mesmas 4 regras
  vivas independentemente de quantas existam*, e o controle de confundimento da
  §6.3(a) **só pode ser rodado de verdade no RGB** (item 7). Se P1 falhar, o item 3
  tem um erro e ele tem de ser reaberto antes de qualquer outra coisa.
- **Série B.** A curva é reportada como curva, com a dispersão sobre as 10 ordens
  e a faixa das duas polaridades. **Nenhum ponto isolado é reportado como
  resultado.** Não há teste de hipótese aqui: a série B é descritiva e declarada
  como exploratória.
- **P4/P5/P6.** São critérios de **admissão de feature**, não de resultado. Uma
  feature que falhe o seu critério sai do inventário e o registro diz por quê.

Multiplicidade: a família de testes é apenas `{P1, P2}` × `{256, 512, 1024}`,
com Holm, e o intervalo de confiança reportado com **a mesma** correção do teste —
o defeito que o parecer estatístico apontou no pré-registro do item 2
(IC a 95% dentro de uma família de 4 tem taxa de erro familiar de ~19%) **não se
repete aqui**. Bootstrap agrupado por pergunta, `B = 10.000`, seed `20260919`.

⚠️ A **banda de equivalência de ±0,02** do item 2 **não é usada neste item**. O
parecer a considerou mal calibrada (fica acima do MDE) e trocá-la é decisão do
Eduardo (§8.3). Nenhuma conclusão deste item depende dela.

## 6. O que este pré-registro NÃO autoriza

- **Não autoriza escrever base de regras à mão para 6 ou mais features.** §6.5.
  O livro de escalação é a saída prevista, e a estratégia (clustering, partição
  esparsa, ANFIS) é decisão do Eduardo e do Juliano.
- **Não autoriza escolher a ordem de entrada por critério declarado.** Isso exige
  um ranking calculado **só no split de treino**, e o split congelado é o item 9.
- **Não autoriza nenhuma chamada de LLM**, nem tratar recall de gold como acurácia.
- **Não autoriza usar `dense_score` sem registrar o modelo.** Se a feature 7
  entrar no grid, o id do repositório e a revisão resolvida vão para o manifesto
  ao lado do commit e das seeds; se ela ficar de fora por falta do modelo, a
  **ausência** vai para o manifesto e a escada passa a ter 9 degraus, declarados.

## 7. Artefatos que este item tem de produzir

Toda afirmação numérica do registro final tem de apontar para um destes:

- `artifacts/confound/series_a_rule_count.csv` — uma linha por (k, extração, orçamento, pergunta)
- `artifacts/confound/series_b_feature_set.csv` — uma linha por (ordem, tamanho, polaridade, orçamento, pergunta)
- `artifacts/confound/feature_correlations.json` — Spearman par a par, para P4 e P5
- `artifacts/confound/answer_type_census.json` — para P6
- `artifacts/confound/escalation_ledger.json` — as células que escalaram, com o motivo
- `artifacts/confound/manifest.json` — commit, ambiente, seeds, hashes SHA-256, perguntas descartadas
