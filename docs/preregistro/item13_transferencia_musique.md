# Pré-registro — Item 13: transferência zero-shot para o MuSiQue-Ans, sem retuning

> 🔒 **CONGELADO em 2026-09-23T17:56:58-03:00**, junto com o plano estatístico
> `docs/reviews/stats_item13_plano_pre_run_2026-09-23.md` (parte normativa deste
> pré-registro), ANTES de qualquer feature, score ou seleção ser calculada sobre
> uma pergunta do MuSiQue fora das 50 já vistas em 19/09. Qualquer mudança daqui
> em diante é adendo datado, nunca edição.

Decisões do Eduardo em 2026-09-23: braços, estratégia de congelamento dos modelos,
exclusão das 50 perguntas já vistas (tarde); TX1 descritiva, tabela completa do
`fuzzy_20rules` e piso de n = 1.800 (ao congelar).

## 1. Por que este item

Os itens 11 e 12 mediram tudo num único dataset. A exigência de rigor da §47.5
(1 a 3 datasets) e o risco de o achado ser propriedade do HotpotQA tornam
necessário um segundo dataset **sem nenhum ajuste nele**. O Item 12 confirmou R5
(o reranker não satura o HotpotQA), então pela §5 do pré-registro do Item 12 o
MuSiQue é **confirmação**, não caminho crítico. O que se pergunta aqui é quais
achados do HotpotQA sobrevivem à troca de dataset, com tudo congelado.

## 2. O que este item NÃO é

- Não é ajuste: **nenhum** parâmetro, limiar, seed, hiperparâmetro, regra ou
  feature é escolhido olhando o MuSiQue. O split `train` do MuSiQue **não é lido**.
- Não é acurácia de tarefa: a métrica é recall de parágrafos gold. Nenhum LLM é chamado.
- Não é busca de modelo: o reranker é o mesmo SHA do Item 12; os supervisionados
  são os mesmos do Item 11/12, re-ajustados de forma determinística no mesmo
  `train` do HotpotQA.
- Não escreve regra nova. `rule_base_for` continua levantando `NotImplementedError`.

## 3. Desenho

### 3.1 Dados, fixados por revisão

- Fonte: `dgslibisey/MuSiQue` @ `c8f4f8c9465fb69d31a8eae894c3fd509c4ca321`
  (snapshot local), arquivo `musique_ans_v1.0_dev.jsonl` (split HF `validation`,
  2.417 perguntas, 20 parágrafos por pergunta, 2–4 parágrafos de suporte).
- **Excluídas do conjunto confirmatório:** as 50 perguntas inspecionadas em
  2026-09-19 (`artifacts/musique/musique_features.csv`; as 50 primeiras do
  arquivo). A lista por ID vai num manifesto de avaliação congelado e hasheado.
- Conjunto avaliado: as 2.367 restantes, menos descartes por gold ausente do pool,
  que são contados e reportados, nunca silenciosos.
- Estratificação por número de hops (2/3/4): **exploratória**.

### 3.2 Features, idênticas às do HotpotQA

Mesmo registry, mesmas 10 features estáticas do Item 11 e a feature 11
(`cross_encoder`) do Item 12; mesmo tokenizador (`Qwen/Qwen2.5-0.5B-Instruct`),
mesmo modelo denso, mesmo cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a`),
mesmo orçamento de construção (2048), mesmos defaults (incl. `min_shared_terms`).
`reliability` e `recency` são a constante declarada 0,5 (`constant_on["musique"]`).

Mudanças de distribuição **declaradas, não corrigidas**: pool de 20 (vs 10), logo
`position = i/19` em vez de `i/9`; 2–4 gold (vs 2); parágrafos de outra fonte.

### 3.3 Braços (todos pelo mesmo `greedy_admit`)

| braço | rótulos | origem do ajuste |
|---|---|---|
| `topk_relevance` | 0 | — |
| `oracle_ceiling` | teto, não método | fórmula única `oracle_scores_for_pool` |
| `fuzzy_20rules` + censo de ativação | 0 | — |
| `reranker_topk` | 0 | cross-encoder, zero-shot puro |
| `logistic_n10` (seeds 11–15) | 10 perguntas do train HotpotQA | mesmos sorteios aninhados do Item 11 |
| `gbm_full` (n = 1.488) | train HotpotQA | Item 11, célula única (D10) |
| `reranker_plus_supervised` | train HotpotQA | Item 12, GBM de 11 colunas, seed 11 |

Orçamentos 256/512/1024/2048; **um modelo por orçamento** (D9).

### 3.4 Congelamento dos modelos

Os runners dos itens 11/12 não persistem modelos. O modelo de transferência é o
**re-ajuste determinístico** (mesmo cache HotpotQA, mesmo `train`, mesma seed,
mesma configuração). Aceitação: teste golden de que o re-ajuste reproduz, no
`test` do HotpotQA, as seleções gravadas em `artifacts/data_efficiency/curve.csv`
e `artifacts/reranker/curve.csv` para as células correspondentes. Sem isso a
corrida não parte.

## 4. Previsões falsificáveis

Texto do plano estatístico (`docs/reviews/stats_item13_plano_pre_run_2026-09-23.md` §12, com as correções do maestro). Margens, famílias, níveis, seeds (`20260923` A/B; `20260924` exploratórias), MDE e gates estão no plano, que é parte normativa deste pré-registro.

- **Gate G1 — dominância do oráculo (determinístico, não é hipótese
  científica).** `oracle_ceiling ≥` todo outro braço, ponto a ponto, em todo
  orçamento. Violação invalida a corrida. O tamanho do gap
  `oracle_ceiling − topk_relevance`@512 é reportado descritivamente (média,
  IC não corrigido), nunca como teste.
- **T2-R1 — o ganho do reranker zero-shot sobrevive à troca de domínio.**
  `reranker_topk − topk_relevance`@512, margem 0, confirmatória (família A).
- **T3 — o supervisionado de 10 rótulos sobrevive à troca de domínio.**
  `logistic_n10 (5 seeds promediadas por pergunta) − topk_relevance`@512,
  margem 0, confirmatória (família A).
- **T4 — orientada como o R4 do Item 12: o supervisionado (dez features +
  reranker) NÃO acrescenta ≥ 0,02 ao reranker sozinho.**
  `reranker_plus_supervised − reranker_topk` em {256,512,1024}, margem 0,02,
  confirmatória ternária (família B, IUT/Holm). **A réplica do padrão do
  HotpotQA (informação multi-sinal transfere) é T4 `refuted`.** `[corr. maestro]`
- **T5 — nenhum braço testado satura o teto empírico em 512.**
  `oracle_ceiling − reranker_plus_supervised`, regra determinística idêntica
  ao S4 do Item 12 (não bootstrap).
- **T6 — degeneração estrutural (verificação, gate de implementação).** O
  conjunto S de regras mortas, derivado analiticamente do teorema da §47.3, tem
  força zero em todo pool do MuSiQue sob produto e sob mínimo, e S coincide com
  as 16 mortas do HotpotQA. Falha em qualquer das duas para tudo. O estado das
  demais 4 regras no MuSiQue é descritivo. `[corr. maestro]`
- **Exploratórias, fora de família confirmatória (relatadas, não decidem
  nada):** interação com orçamento do reranker (`gain_256 − gain_1024`),
  recall do `fuzzy_20rules` vs. `topk_relevance` em todos os orçamentos, gap
  residual `oracle_ceiling − reranker_topk`@512 <0,08 (mesmo vetor de T5),
  comparação cruzada HotpotQA×MuSiQue do ganho do reranker (TX1, se mantida);
  recall do `gbm_full` (10 features, sem reranker) vs. `topk_relevance` e vs.
  `reranker_plus_supervised` em todos os orçamentos — descritivo, separa o que o
  supervisionado ganha com e sem o canal do reranker. `[corr. maestro]`

**Piso operacional:** se o n avaliado (após exclusões e descartes) ficar abaixo de **1.800**, a corrida para e o fato é reportado ANTES de qualquer análise. *(Aprovado pelo Eduardo, 2026-09-23.)*

**TX1 (HotpotQA×MuSiQue):** tabela comparativa descritiva, **sem p-valor**; a família
exploratória de TX1 do plano (§11) fica **sem teste**. **`fuzzy_20rules`:** tabela descritiva
completa nos quatro orçamentos. *(Aprovado pelo Eduardo, 2026-09-23.)*

## 5. Regra de decisão, escrita ANTES

- **T2-R1 e T3 confirmadas, T4 refutada (a informação multi-sinal transfere),
  T5 confirmada (nenhum braço satura):** os quatro achados centrais do arco
  do HotpotQA (item 12, movimentos 1 e 4 da §47.4) não são propriedade de um
  único dataset. O ICAART reporta 2 datasets com o mesmo padrão qualitativo.
- **T2-R1 ou T3 `not_confirmed`:** o ganho correspondente (ordenação por
  reranker ou supervisão barata) é específico do domínio de origem — não
  sobrevive à troca de dataset mesmo sem exigir uma magnitude mínima. Isto é
  um resultado forte contra a generalização daquele componente, e deve ser
  reportado como tal, não suavizado.
- **T4 `confirmed` (a informação multi-sinal NÃO transfere de forma
  material):** o ganho do GBM sobre o reranker sozinho, visto no HotpotQA
  (Item 12, R4 refutado), era específico do domínio de treino — especialização de domínio,
  não generalização. O argumento "há informação além da relevância pura" fica
  restrito ao domínio de origem.
- **T4 `indeterminate`:** nem confirmação universal nem refutação existencial
  decidiram — reportar como poder insuficiente ou efeito no limiar, nunca
  como "quase transferiu".
- **T5 `refuted` (algum braço satura o teto no MuSiQue):** resultado
  inesperado dado o desenho com mais distratores; reportar com destaque e
  investigar se é um artefato de gold ausente do pool antes de interpretar
  como "problema resolvido".
- **T6 falha:** há defeito de implementação (o teorema não admite exceção);
  **parar e acionar o debugger** antes de ler qualquer outro número — nenhuma
  leitura de T2-R1/T3/T4/T5 é válida até T6 passar.
- **TX1 (exploratória, se mantida) mostra ganho menor no MuSiQue:** discutir
  como hipótese de trabalho para pesquisa futura (mais distratores, mais
  gold, pool maior tornam a ordenação relativamente menos decisiva) — nunca
  como uma quarta confirmação com o mesmo peso de T2-R1/T3/T4, e nunca citada
  com um p-valor como se pertencesse à família com correção.

⚠️ Nenhuma leitura pode ser trocada depois de ver os números.

## 6. Artefatos exigidos

- `artifacts/musique_eval/manifest.json` — manifesto de avaliação (IDs incluídos,
  as 50 excluídas, revisão do dataset, SHA-256).
- `artifacts/cache/musique_feature_cache.csv` + manifesto (fora do Git; hash versionado).
- `artifacts/musique_transfer/{curve.csv, manifest.json, reranker_scores.csv}`.
- `artifacts/musique_transfer/analysis/{summary.json, hypothesis_tests.csv,
  validation_report.json, analysis_manifest.json}` — pipeline de análise
  congelado e commitado antes da corrida.

## 7. O que este pré-registro NÃO autoriza

- Ler o `train` do MuSiQue, ajustar qualquer coisa no MuSiQue, ou re-rodar a
  análise com outra configuração depois de ver o resultado.
- Trocar o reranker, acrescentar braços, ou promover a estratificação por hops a
  confirmatória.
- Citar qualquer número como acurácia de tarefa.
