# Pré-registro — Item 12: o reranker cross-encoder, e o teste direto do movimento 1

**Datado e congelado em 2026-09-19, ANTES de rodar qualquer reranker.**
Escrito por: sessão maestro-experimento (Claude Code), a pedido do Eduardo.

Métrica: **recall de parágrafos gold**. Não é acurácia de tarefa. Nenhuma
chamada de LLM generativo está envolvida — o cross-encoder é um classificador de
par (pergunta, parágrafo), não um gerador.

---

## 1. Por que este item, e por que ele é três coisas ao mesmo tempo

O reranker é, simultaneamente:

1. a **feature 11** do inventário da §6.2 (o primeiro item do tier mais atacável);
2. o **baseline SOTA obrigatório** da §33.3 — sem ele o paper compara um
   controlador desenhado à mão contra BM25 e chama isso de estado da arte;
3. 🔴 o **teste direto do movimento 1** do arco do ICAART (§47.4).

O terceiro é o que importa. A §47.2 mediu que em 512 tokens **os dois parágrafos
gold quase sempre cabem** (teto do oráculo = 0,998) e o top-k entrega 0,799.
Disso a §47.2 concluiu: *no HotpotQA o gargalo não é alocação de orçamento — é
estimativa de relevância.* Essa conclusão é, hoje, uma **inferência**, não uma
medição: ninguém trocou a estimativa de relevância por uma melhor para ver o que
acontece.

Este item troca. Se o gargalo é mesmo a estimativa de relevância, um estimador
de relevância reconhecidamente melhor — no mesmo laço de admissão, no mesmo
orçamento, com a mesma métrica — tem de fechar a maior parte dos 20 pontos.

**A §47.4 declara que este item responde nos DOIS resultados possíveis**, e é por
isso que ele é o seguro contra o paper virar relatório negativo:

| resultado | o que o paper passa a afirmar |
|---|---|
| o reranker fecha o gap | o gargalo era **ordenação**, e um controlador multi-sinal sobre uma relevância ruim estava consertando a coisa errada |
| o reranker **não** fecha o gap | o limite é do **sinal disponível no pool**, e nenhum seletor — fuzzy, supervisionado ou SOTA — o transpõe sem informação nova |

## 2. O que este item NÃO é

🔴 **Não é uma feature nova para o controlador fuzzy.** A §6.5 é explícita: acima
de 5 features não se escreve base de regras à mão, `rule_base_for` levanta
`NotImplementedError` de propósito, e a estratégia é decisão do Eduardo e do
Juliano. **Este pré-registro não escreve regra nenhuma e não pede nenhuma.**

O cross-encoder entra como **canal de score de um seletor**, exatamente como o
`relevance` do `topk` e o `predict_proba` dos braços supervisionados do item 11
entram: uma função de score dentro de `selectors/_common.greedy_admit`. Ele fica
**registrado** como feature 11 no `FeatureRegistry` porque é assim que este
projeto declara um sinal, mas nenhuma corrida deste item usa um controlador de
regras sobre 11 entradas.

Também não é: busca de hiperparâmetro, fine-tuning do reranker, escolha de
modelo olhando o resultado, nem qualquer afirmação sobre acurácia de tarefa.

## 3. Desenho

- **Avaliação:** split `test` congelado (3.689 perguntas), o mesmo do item 11,
  lido do mesmo `artifacts/splits/hotpotqa_splits.json`. **Nunca o dev.**
- **Orçamentos:** 256, 512, 1024 na família; 2048 fora, como controle de
  orçamento frouxo. Idêntico ao item 11, de propósito: as duas curvas têm de ser
  sobreponíveis na mesma figura.
- **Laço de admissão:** `greedy_admit`, fonte única, trocando só a função de
  score — a mesma disciplina da D6 do item 11.
- **Cache:** o reranker roda **uma vez** por (pergunta, parágrafo) do `test` e o
  score vai para o cache de features, como o `dense_score` da feature 7 já faz
  via `extras`. Sem fallback silencioso: pergunta sem score de reranker é erro,
  não é um zero.

### 3.1 O modelo, fixado por revisão ANTES de rodar

| campo | valor |
|---|---|
| modelo | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| por quê | é o reranker de referência da literatura de IR neural, barato o bastante para 3.689 × ~10 pares em CPU, e **não foi treinado no HotpotQA** — o ganho, se houver, é transferência, não memorização do dataset |
| revisão | a ser **resolvida e fixada por SHA** no primeiro download, como o `all-MiniLM-L6-v2 @ 1110a243` da feature 7. `main` é ponteiro móvel e corrida sem revisão não se repete |
| decoding | nenhum. É classificação de par; saída é um logit por par |
| normalização | sigmoide do logit, para cair em [0, 1] como o `FeatureSpec` exige. A sigmoide é **monótona**, então não muda ordenação nenhuma — é adequação de contrato, não transformação de método |

⚠️ **Nenhum outro reranker é testado.** Varrer rerankers e reportar o melhor é
busca de hiperparâmetro com outro nome. Se este modelo for julgado a escolha
errada, a troca exige pré-registro novo e datado, e a corrida é refeita inteira.

### 3.2 Os braços

| braço | rótulos do HotpotQA que consome | o que testa |
|---|---|---|
| `topk_relevance` | 0 | o baseline lexical, já medido — entra como referência na mesma corrida |
| `reranker_topk` | **0** | o SOTA: admissão gulosa por score do cross-encoder |
| `oracle_ceiling` | — | o teto, nunca método |
| `reranker_plus_supervised` | 1.488 | o melhor modelo do item 11, **retreinado** com o score do reranker como 11ª coluna |

🔴 **Declaração de supervisão honesta.** O `reranker_topk` consome **zero**
rótulos do HotpotQA, mas o cross-encoder carrega supervisão massiva do MS MARCO.
Chamá-lo de "método sem rótulo" seria desonesto. O paper tem de dizer: **zero
supervisão no domínio, supervisão pesada fora do domínio** — e é precisamente
essa a comparação que interessa contra o fuzzy, que também não usa rótulo do
domínio e não tem supervisão nenhuma fora dele.

## 4. Previsões falsificáveis

Escritas antes de rodar. O gap a fechar em 512 tokens é **0,199** (0,998 − 0,799).

- **R1.** 🔴 **A previsão que testa o movimento 1.** O `reranker_topk` supera o
  `topk_relevance` em 512 tokens por **mais de 0,10** de recall. Declaro que
  espero o `reranker_topk` entre **0,92 e 0,97** em 512.
- **R2.** O gap residual do `reranker_topk` até o teto do oráculo em 512 fica
  **abaixo de 0,08**. (R1 e R2 não são a mesma previsão: R1 é sobre o ganho, R2
  é sobre o que sobra. As duas podem falhar independentemente.)
- **R3.** O ganho do reranker é **maior em orçamento apertado**: a diferença
  `reranker − topk` em 256 é maior que em 1024. Se o gargalo é ordenação, ele
  dói mais onde cabe menos coisa; se o ganho for plano nos orçamentos, a
  história de "ordenação" está incompleta.
- **R4.** O `reranker_plus_supervised` **não** supera o `reranker_topk` por mais
  de **0,02** em nenhum orçamento da família. Ou seja: uma vez que a relevância
  é boa, as outras dez features não acrescentam quase nada — que é a forma forte
  do movimento 2 do arco.
- **R5.** 🔴 **A previsão que contraria o próprio paper, e por isso vale.** O
  `reranker_topk` **não** alcança o teto do oráculo em 512 (fica abaixo de
  0,998 com significância). Se ele alcançar o teto, o achado é que o HotpotQA é
  trivialmente resolvido por um reranker pronto de prateleira, e **o valor do
  paper cai** — a auditoria continua válida, mas a pergunta "onde um seletor
  perde" tem a resposta chata "em lugar nenhum, use um reranker".

## 5. Regra de decisão, escrita ANTES

- **Se R1 se confirmar:** o movimento 1 do ICAART está medido e não apenas
  inferido. O paper afirma que **o orçamento não é o gargalo e a estimativa de
  relevância é**, com o contrafactual na mão. O fuzzy e os supervisionados
  passam a ser reportados como *o que se estava consertando no lugar errado*.
- **Se R1 falhar** (ganho ≤ 0,10): a conclusão da §47.2 não sobrevive ao teste
  direto, e **isso tem de ser dito, não escondido**. O paper passa a afirmar que
  o limite é do sinal disponível no pool, e a contribuição volta a ser o
  procedimento de auditoria mais a demonstração de que nem o SOTA transpõe o
  limite. A §47.4 já antecipou este ramo; ele **não** é um fracasso do item.
- **Se R4 falhar** (o supervisionado ainda ganha >0,02 sobre o reranker): existe
  informação nas outras features que a relevância não captura, e isso **reabre**
  o caso do controlador multi-sinal — inclusive para o P2/ANFIS. Seria o
  resultado mais favorável à linha do Juliano, e tem de ser reportado como tal.
- **Se R5 falhar:** reportar honestamente que o reranker satura o HotpotQA, e o
  segundo dataset (MuSiQue, item 13) passa de confirmação a **caminho crítico**.

⚠️ Nenhuma dessas leituras pode ser trocada depois de ver os números.

## 6. Artefatos exigidos

- `artifacts/reranker/reranker_scores.csv` — um score por (pergunta, parágrafo)
  do `test`, com a revisão do modelo no cabeçalho do manifesto
- `artifacts/reranker/curve.csv` — uma linha por (braço, orçamento, pergunta)
- `artifacts/reranker/manifest.json` — commit capturado **no início**, revisão
  do modelo resolvida por SHA, ambiente, SHA-256 de cada saída

## 7. O que este pré-registro NÃO autoriza

- não autoriza varrer rerankers e reportar o melhor;
- não autoriza fine-tuning do cross-encoder;
- não autoriza tocar no split `dev`;
- não autoriza escrever base de regras para 11 features (§6.5);
- não autoriza reportar o oráculo como método;
- não autoriza concluir nada sobre acurácia de tarefa.
