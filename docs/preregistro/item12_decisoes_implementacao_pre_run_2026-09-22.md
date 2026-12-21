# Decisões de implementação pré-corrida — Item 12

**Data:** 2026-09-22
**Estado dos dados:** nenhum score do cross-encoder e nenhum resultado R1–R5 foi
gerado ou inspecionado antes deste documento.
**Documento-base:** `docs/preregistro/item12_reranker_cross_encoder.md`.

Este adendo fecha somente lacunas executáveis do pré-registro. Ele não muda o
modelo, os braços, os splits, os orçamentos, as previsões ou as regras de decisão
científica. Em caso de conflito sobre os detalhes abaixo, este documento
prevalece; o restante do pré-registro continua normativo.

## I1. Modelo e inferência congelados

- repositório: `cross-encoder/ms-marco-MiniLM-L-6-v2`;
- revisão imutável:
  `233902d25c440f23af6f7d6e94d2946bac0bee0a`;
- execução exclusivamente a partir do snapshot local, com
  `local_files_only=True`, sem download, fine-tuning ou busca de modelo;
- `AutoTokenizer` + `AutoModelForSequenceClassification`, pesos
  `model.safetensors`, CPU, `float32`, `eval()` e `torch.inference_mode()`;
- pares na ordem `(question, paragraph)`;
- `max_length=512`, `truncation="longest_first"`, padding até o maior par do
  batch, `batch_size=32`;
- exatamente um logit por par; o sinal usado pelo seletor é
  `sigmoid(logit)`, calculado de forma numericamente estável e validado como
  finito em `[0,1]`.

O `config.json` do snapshot contém `_name_or_path` histórico apontando para
`L-12-v2`, embora declare `num_hidden_layers=6`. A identidade normativa é o
repositório + SHA acima. O manifesto também registra esse metadado upstream e
os hashes de `config.json` e `model.safetensors`, sem reinterpretá-lo como a
identidade do experimento.

Hashes locais pré-corrida:

- `config.json`:
  `380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc`;
- `model.safetensors`:
  `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae`.

## I2. Cobertura do cache de scores

O pré-registro exige um score por par do `test`, mas o braço
`reranker_plus_supervised` também precisa da 11ª coluna nas 1.488 perguntas de
`train`. Portanto `artifacts/reranker/reranker_scores.csv` conterá exatamente:

- `train`: 1.488 perguntas e 14.830 parágrafos, usados somente para ajuste;
- `test`: 3.689 perguntas e 36.716 parágrafos, usados somente para avaliação;
- `dev`: **zero** linhas; qualquer linha ou solicitação de `dev` é erro.

Colunas: `question_id`, `split`, `chunk_id`, `pool_index`, `logit` e
`cross_encoder_score`. A chave `(question_id, chunk_id)` deve ser bijetiva com
o cache-base nos dois splits: ausente, duplicata, extra, índice fora de ordem ou
score não finito invalida a corrida. O score é calculado uma única vez por par e
reutilizado em todos os braços e orçamentos.

A inclusão de `train` é uma necessidade mecânica do braço já pré-registrado; ela
não cria avaliação no treino. Nenhuma estatística R1–R5 usa perguntas de
`train`.

## I3. Feature 11 sem nova base de regras

A feature de inventário 11 chama-se `cross_encoder`. Ela é registrada no
`FeatureRegistry`, exige explicitamente `extras["cross_encoder_score"]`, não
depende do orçamento e falha sem fallback quando o extra falta.

O vetor histórico do Item 11 permanece com dez colunas e compatibilidade total.
O Item 12 define separadamente:

```text
ITEM12_FEATURE_NAMES = ITEM11_FEATURE_NAMES + ("cross_encoder",)
```

Nenhum controlador fuzzy consome esse vetor. `rule_base_for` continua recusando
mais de cinco features, nenhuma regra nova é escrita e `reranker_topk` passa o
score diretamente ao `greedy_admit` como canal de ordenação.

## I4. Resolução de “melhor modelo do Item 11”

Antes de qualquer score do reranker, a análise validada do Item 11 registrou o
GBM acima da logística nos quatro orçamentos e P5 confirmada existencialmente em
1024 tokens. Assim, a expressão pré-registrada “melhor modelo do Item 11” fica
operacionalmente congelada como:

- `HistGradientBoostingClassifier` do Item 11;
- `max_depth=3`, demais defaults D4, `random_state=11`;
- treino completo nas 1.488 perguntas de `train`;
- um ajuste separado por orçamento, porque `token_cost` é orçamento-dependente;
- onze colunas, sem seleção, scaling adicional, tuning ou uso de `dev`.

O braço continua a se chamar `reranker_plus_supervised`. A escolha do GBM usa
somente o resultado anterior do Item 11 previsto como critério no pré-registro;
nenhum número do Item 12 participa da escolha.

## I5. Braços, orçamento e fonte única

Os únicos braços são `topk_relevance`, `reranker_topk`, `oracle_ceiling` e
`reranker_plus_supervised`. Os únicos orçamentos são 256, 512 e 1024 na família,
mais 2048 como controle.

Todos os braços passam por `selectors/_common.greedy_admit`. Top-k reutiliza
`experiments.scoring.relevance_scores`; o teto reutiliza
`experiments.scoring.oracle_scores_for_pool`. Não se duplica fórmula de score,
tokenização, recall ou admissão.

## I6. Checkpoint, retomada e proveniência

A execução é dividida internamente em duas fases retomáveis, sem mudar os três
artefatos exigidos pelo pré-registro:

1. inferência `train+test` para `reranker_scores.csv`, com checkpoint por
   pergunta e reparo de grupo parcial/duplicado;
2. avaliação dos 16 grupos `(4 braços × 4 orçamentos)` para `curve.csv`, com
   checkpoint por grupo e reparo de grupo parcial/duplicado.

`manifest.json` é escrito antes da primeira inferência e registra estados
`running`, `completed`, `failed` ou `interrupted`. A retomada recusa divergência
de commit, dirty state rastreado, código, cache-base, manifesto do cache, split,
documentos normativos, modelo/revisão, hashes dos pesos, schema, batch ou matriz
experimental. A publicação final exige:

- 51.546 linhas de score em 5.177 perguntas (`train+test`);
- 59.024 linhas de curva em 16 grupos, cada um com 3.689 perguntas;
- hashes SHA-256 dos dois CSVs;
- identidades completas dos quatro braços e dos quatro ajustes GBM;
- zero `selected_tokens > budget` e nenhuma leitura de `dev`.

Os artefatos permanecem fora do Git. O runner, os testes, este adendo e o plano
estatístico devem estar commitados e a árvore rastreada limpa antes da primeira
inferência real.

## I7. Gate pré-corrida

É **NO-GO para dados reais** até que:

1. o plano estatístico executável de R1–R5 esteja datado e commitado;
2. testes sintéticos cubram provider offline, feature 11, cache, modelo de onze
   colunas, runner, checkpoint, hashes, split e ausência de fallback;
3. a suíte completa esteja verde;
4. uma revisão independente confirme conformidade com o pré-registro.
