# Plano estatístico pré-corrida — Item 13 (transferência zero-shot para o MuSiQue-Ans)

**Data:** 2026-09-23
**Estado dos dados:** nenhum score, feature ou seleção do MuSiQue além das 50
perguntas já inspecionadas em 19/09 foi lido para produzir este documento. Este
plano foi escrito antes de qualquer arquivo em `artifacts/musique/` (além do já
inspecionado) e antes de qualquer arquivo em `artifacts/musique_transfer/` ou
`artifacts/musique_eval/` existir.
**Documento normativo anterior:** `docs/preregistro/item13_transferencia_musique.md`
(rascunho, não congelado — este plano fecha §4 e §5 dele; ver §12 abaixo).
**Fontes lidas para ancorar margens e MDE (todas do HotpotQA, não do MuSiQue):**
`artifacts/reranker/analysis/summary.json`, `artifacts/reranker/analysis/hypothesis_tests.csv`,
`artifacts/data_efficiency/analysis/summary.json`, `artifacts/data_efficiency/analysis/hypothesis_tests.csv`,
`artifacts/data_efficiency/oracle_ceiling.json`, `artifacts/reranker/curve.csv`
(desvios-padrão de contrastes pareados, calculados agora, script reproduzido na §10).
`artifacts/data_efficiency/curve.csv` (110 MB) **não foi lido**, por instrução
explícita de economia de memória; onde um desvio-padrão dependeria dele
(logistic_n10 vs topk), ele foi **retro-calculado por inversão do limite de
confiança já publicado** em `hypothesis_tests.csv` (§10.2), não estimado às
cegas nem lido do bruto.

**Correções do maestro (2026-09-23, antes de qualquer dado do MuSiQue; marcadas
`[corr. maestro]` no texto):**
1. T6 reescrito: o teorema garante que as regras do conjunto S (derivado
   analiticamente) morrem; **não** garante que as outras 4 disparem no MuSiQue.
   Gate = S morto em todo pool + S igual ao conjunto medido no HotpotQA; o
   estado das regras fora de S é descritivo.
2. T4: rótulo alinhado à orientação herdada do R4 (confirmar = SEM ganho
   material). A réplica do padrão do HotpotQA é **T4 REFUTADA**.
3. Seeds inteiras: `20260923` (famílias A/B) e `20260924` (TX1/exploratórias);
   nenhuma colide com as em uso (20260919, 20260922).
4. Gate 13.7: carga do MuSiQue por caminho explícito do arquivo dev + SHA-256 +
   teste que recusa qualquer outro arquivo, em vez de auditoria de arquivos abertos.

🔴 **A métrica é recall de parágrafos gold, não acurácia de tarefa.** Nenhuma
chamada de LLM está envolvida em nenhum braço. Vale para todas as hipóteses
abaixo, sem exceção.

---

## 1. Por que este plano existe antes da corrida

O pré-registro (§4/§5, rascunho) lista seis previsões candidatas T1–T6 sem
margem, sem estimando formal e sem estrutura de multiplicidade — exatamente a
lacuna que os planos dos itens 11 e 12 já preencheram para seus respectivos
pré-registros. Este documento faz o mesmo aqui: fixa contraste, estimando,
margem, nível, método de inferência e regra de decisão **antes** de qualquer
número do MuSiQue existir, e devolve ao maestro um texto pronto para colar nas
§4/§5 do pré-registro (§12).

---

## 2. Unidade, alinhamento e bootstrap compartilhado

- Unidade inferencial: `question_id` do conjunto avaliado (as 2.367 perguntas
  do `validation` do MuSiQue-Ans menos as 50 já vistas, menos descartes por
  gold ausente do pool — o `n` real é fixado no manifesto e pode ser **menor**
  que 2.367; ver §9 sobre o que fazer se isso acontecer).
- Braços e orçamentos são medidas repetidas dentro da mesma pergunta.
- Antes de qualquer teste: validar igualdade exata dos conjuntos de
  `question_id` entre todos os braços e alinhar todos os vetores por
  `question_id` em ordem lexicográfica crescente (mesma disciplina do S1 do
  Item 12).
- `B = 10.000`; seed do gerador de bootstrap **`20260923`** (nova, declarada
  aqui pela primeira vez — segue a convenção de usar a data do plano, como nos
  itens 11 e 12; não é reaproveitada de nenhuma corrida anterior).
- Instanciar `np.random.default_rng(20260923)` **exatamente uma vez** e
  reutilizar a mesma matriz conceitual de índices `I` (perguntas reamostradas,
  não parágrafos, não seeds do `logistic_n10`) em todas as famílias
  confirmatórias — mesma disciplina do S1 do plano do Item 12, para permitir
  correlação legítima entre réplicas de contrastes que compartilham braços.
- Para cada contraste `s * (mu − delta) > 0`: `y_i = s*(x_i − delta)`,
  `Tobs = mean(y)`, `y0 = y − mean(y)`, `Tb_b = mean(y0[I[b]])`,
  `p = (1 + count(Tb_b >= Tobs)) / (B+1)`. Igualdade pertence à nula.
- Limites unilaterais básicos usam erros `e_b = theta_b* − theta`, quantil
  `higher` no limite inferior e `lower` no limite superior (mesma convenção
  S1/A3 dos itens 11–12).
- As 5 seeds do `logistic_n10` (11–15) são **promediadas por pergunta antes**
  do bootstrap, exatamente como a §4 do plano do Item 11 decidiu para as seeds
  aninhadas do `logistic_n`: a pergunta científica é sobre o *procedimento*
  "treinar com 10 rótulos e congelar", não sobre uma seed específica, e com
  apenas 5 réplicas um bootstrap aninhado sobre seeds teria suporte grosseiro
  demais (mesmo argumento do item11, §4, "alternativa descartada"). A
  dispersão entre as 5 seeds é reportada à parte, descritivamente, nunca como
  erro padrão.

---

## 3. Das seis candidatas do rascunho às hipóteses confirmatórias finais — decisões e justificativa

O rascunho lista T1–T6 sem estrutura executável. Cada uma recebe aqui um
destino explícito.

### 3.1 T1 ("o gap existe") — vira **gate determinístico + descritivo**, não confirmatória

T1, como escrita, não tem margem ("é grande") e testaria algo que já é quase
garantido por construção: `oracle_scores_for_pool` maximiza recall de gold sob
o orçamento, então `oracle_ceiling ≥ qualquer_braço` ponto a ponto é uma
propriedade da fórmula, não um efeito a descobrir — exatamente o mesmo motivo
pelo qual o S4 do plano do Item 12 tratou a fronteira "gap=0" como degenerada
para bootstrap regular. Testar formalmente "o gap é grande" exigiria uma
margem nova, e qualquer margem escolhida agora sem ver o MuSiQue seria
arbitrária e redundante com o que T2 (análogo de R1) e T5 (análogo de R5) já
medem com margem própria.

**Decisão:** T1 se decompõe em duas partes, nenhuma delas consumindo alfa de
família confirmatória:

1. **Gate determinístico** (entra no S5-símile da §11): `oracle_ceiling ≥`
   cada um dos outros seis braços, ponto a ponto, em todo orçamento. Qualquer
   violação invalida a corrida (mesmo gate já usado nos itens 11 e 12).
2. **Descritivo, não testado**: reportar `mean(oracle_ceiling − topk_relevance)`
   em 512, com IC bootstrap não corrigido, rotulado explicitamente
   "descritivo, não decide nada" — o mesmo tratamento dado ao
   `R1_range_diagnostic` do Item 12. Isso preserva a informação de contexto
   que a §47.2 quer mostrar (o teto está bem acima do top-k) sem fingir que é
   um teste falsificável.

### 3.2 T2 ("o reranker ajuda, mais no orçamento apertado") — desmembra em dois contrastes com destinos diferentes

O enunciado mistura duas afirmações distintas (existência do ganho; interação
com orçamento) — o mesmo problema que o Item 12 já havia resolvido separando
R1 de R3.

- **T2-parte-R1 → confirmatória, família A (§4).** `reranker_topk −
  topk_relevance` em 512. É o teste mais direto de generalização do movimento
  1 revisado (§6 da interpretação do Item 12) e a prioridade mais alta do
  Item 13 segundo a mesma interpretação.
- **T2-parte-R3 → exploratória (§8), não confirmatória.** A interação com
  orçamento (`gain_256 − gain_1024`) já foi confirmada no HotpotQA com folga
  grande (R3: estimativa +0,050, IC inferior 0,038) e não introduz uma
  pergunta nova de generalização entre domínios — ela reconfirma um padrão já
  visto, exatamente como a própria interpretação do Item 12 já registrou como
  prioridade menor (§6: "R2 e R3... não introduzem pergunta nova de
  generalização entre domínios"). Incluir T2-parte-R3 na família confirmatória
  gastaria alfa e poder num teste de menor valor marginal para a pergunta
  central do Item 13 ("os achados sobrevivem à troca de dataset"), sem
  justificar o custo. Ela é medida e reportada, apenas fora da família com
  correção.

### 3.3 T3 ("o supervisionado barato transfere", `logistic_n10`) — confirmatória, família A, margem 0, seeds promediadas

T3 é o análogo direto de P2 (Item 11) no ponto `n=10`, agora fora do domínio
de treino — e não um análogo de R1/R4/R5 do Item 12. É priorizada porque
testa uma alegação central do arco do projeto (§47.1: "a vantagem de baixo
rótulo só existe... e só tem valor se o `n*` da curva for grande" — aqui a
pergunta correspondente é "o ganho de `n=10` sobrevive fora do domínio de
treino, ou é memorização do HotpotQA?"). Ela entra na **mesma família A** que
T2-parte-R1 (§4), com margem 0 (existência, não magnitude — replica a forma
exata de P2, que também usou margem 0), e usa a agregação por-pergunta das 5
seeds descrita na §2.

### 3.4 T4 (orientada como R4: "o supervisionado NÃO acrescenta ≥ 0,02 ao reranker"; a réplica do padrão HotpotQA é T4 REFUTADA) — confirmatória, família B (IUT/Holm ternário), margem 0,02, três orçamentos `[corr. maestro]`

Prioridade alta (réplica de R4, §6 da interpretação do Item 12). Mantém a
mesma estrutura ternária do S3 do Item 12 (IUT para confirmação universal,
Holm `m=3` para refutação existencial, α=0,025 por ramo) e os três orçamentos
{256, 512, 1024} — não só 512 — porque no Item 12 a refutação de R4 dependeu
de 512 e 1024 juntos (256 não bastou sozinho), e replicar só em 512 esconderia
exatamente esse padrão de dependência do orçamento que já se mostrou
informativo.

### 3.5 T5 ("o teto não é alcançado") — determinística, mesma regra do S4 do Item 12, mas contra o braço mais forte

Prioridade alta (réplica de R5). **Desvio deliberado do R5 original:** o R5 do
Item 12 usava `oracle_ceiling − reranker_topk`; o rascunho do Item 13 já pede
`oracle_ceiling − reranker_plus_supervised` (o braço mais forte disponível).
Mantém-se essa escolha porque a pergunta interessante para o Item 13 não é "o
reranker sozinho satura" (já se sabe que não, no HotpotQA) mas "**algum**
método testado satura o teto no domínio novo?" — testar contra o braço mais
forte é o teste mais conservador (mais difícil de confirmar "não satura") e
por isso o mais informativo para a afirmação do arco geral. Regra idêntica ao
S4: `gap_i = oracle_ceiling_i − reranker_plus_supervised_i ≥ 0` por
construção; T5 é `refuted` (satura) somente se todo `gap_i = 0`; `confirmed`
(não satura) se ao menos um `gap_i > 0`; qualquer `gap_i < 0` invalida a
corrida (oráculo deixaria de ser teto). Nenhum bootstrap de média zero.
Reportar contagem e proporção de perguntas com gap positivo, e — só como
robustez descritiva — o teste binomial unilateral de `Pr(gap_i>0) > 0,5`,
nunca decidindo o veredito (mesma redação do S4).

### 3.6 T6 (censo de ativação, degeneração estrutural) — verificação determinística, gate de implementação, não teste estatístico

Com `reliability = recency = 0,5` (`constant_on["musique"]`), o teorema da
§47.3 é uma prova (não uma hipótese estatística): qualquer regra que peça
`reliability` ou `recency` em `low`/`high` tem força identicamente zero sob
qualquer t-norma, **independente do dataset**, porque a prova depende só do
valor constante da entrada, não da distribuição de perguntas. Logo o censo de
regras mortas do MuSiQue **tem que ser idêntico** ao do HotpotQA (as mesmas 16
de 20 regras, sob produto e sob mínimo). Isto não é testado com p-valor —é
verificado por igualdade de conjuntos.

**Regra `[corr. maestro]`:** o teorema garante a morte de um conjunto S, não a
vida das demais regras. Logo o gate tem três partes, e só as duas primeiras param
a corrida:

- **(a)** S é **derivado analiticamente** da base de regras + partição
  (regras que pedem `reliability` ou `recency` em `low`/`high`, com
  `μ_low(0,5) = μ_high(0,5) = 0`), não copiado de um censo;
- **(b)** toda regra de S tem força **zero em todo pool** do MuSiQue, sob
  produto e sob mínimo — qualquer disparo é defeito de implementação e **para
  a corrida inteira** antes de qualquer leitura de T2-R1/T3/T4/T5;
- **(c)** S é igual ao conjunto de 16 regras mortas medido no HotpotQA
  (checagem de consistência da derivação) — divergência também para tudo;
- **(d)** o estado das regras **fora** de S no MuSiQue (vivas ou mortas por
  distribuição de dados) é **descritivo**, reportado, nunca gate.

---

## 4. Família A — Holm `m=2`, α = 0,05, orçamento 512

| id | contraste | estimando | margem | H1 | confirma se |
|---|---|---|---|---|---|
| T2-R1 | `reranker_topk − topk_relevance` @512 | diferença média pareada por pergunta | 0 | `mean > 0` | `p_holm ≤ 0,05` |
| T3 | `logistic_n10 − topk_relevance` @512 (5 seeds promediadas por pergunta) | diferença média pareada por pergunta | 0 | `mean > 0` | `p_holm ≤ 0,05` |

Método: bootstrap pareado por pergunta descrito na §2, Holm canônico sobre os
2 p-valores brutos. Reportar limite inferior simultâneo de Bonferroni no nível
individual `1 − 0,05/2 = 0,975`. Não-rejeição é `not_confirmed`, nunca
"quase" e nunca confirmação da nula — mesma disciplina do S2 do Item 12.

**Por que margem 0 e não 0,10 (o valor de R1 original) — o dilema, por
escrito:** havia duas opções defensáveis.

- **(a) Replicar a magnitude:** reusar a margem 0,10 de R1 (Item 12), que
  testava se o reranker fecha uma fração *material* do gap.
- **(b) Replicar a direção (margem 0, escolhida):** testar apenas se o ganho
  sobrevive à troca de domínio, qualquer que seja sua magnitude.

**Escolha: (b).** A margem 0,10 já não foi alcançada no próprio HotpotQA (R1
`not_confirmed`, estimativa 0,051, limite inferior 0,040 — menos da metade da
margem). Reaplicar a mesma margem de 0,10 aqui empilharia duas afirmações
independentes num único teste — "o ganho é material no domínio de origem" **e**
"esse ganho material sobrevive à transferência" — quando a segunda pergunta
(a única nova neste item) já é conhecida de antemão como praticamente
impossível de confirmar, dado que nem a primeira se sustentou. Isso tornaria
T2-R1 quase não-falsificável na direção "confirma" por construção, um viés
oposto ao HARKing mas igualmente indesejável: um teste pré-registrado cuja
resposta previsível já está decidida pelos próprios dados de ancoragem não
tem valor informativo. Margem 0 testa exatamente a pergunta nova do Item 13 —
"o ganho de ordenação por reranker existe fora do domínio de treino do
GBM/logística e sem nenhum ajuste do próprio cross-encoder" — e a magnitude
observada (ponto estimado, IC) é reportada de toda forma, permitindo ao leitor
julgar se a fração do gap fechada é grande ou pequena, sem que essa segunda
avaliação decida o veredito formal. Mesma lógica para T3 (a margem 0 de P2 já
era a escolhida no Item 11 para o mesmo ponto `n=10`).

**Declaração explícita:** nenhuma destas margens foi escolhida vendo qualquer
número do MuSiQue. Margem 0 é a mais simples defensável e não foi ajustada
para produzir ou evitar significância — é a mesma margem já usada nos
análogos diretos (P2 do Item 11).

---

## 5. Família B — IUT/Holm ternário, α = 0,025 por ramo, m=3 (orçamentos), análoga a R4/S3 do Item 12

Para cada `b ∈ {256, 512, 1024}`: `q_b,i = reranker_plus_supervised_b,i −
reranker_topk_b,i`, margem = 0,02.

- **Confirmação universal (IUT, α=0,025, sem correção entre os 3
  orçamentos):** `H0_b: mean(q_b) ≥ 0,02` vs `<0,02`; limite superior
  unilateral de 97,5%. T4 é `confirmed` (informação multi-sinal **não**
  transfere de forma material) somente se os três limites superiores forem
  **estritamente menores** que 0,02.
- **Refutação existencial (Holm m=3, α=0,025):** `H0_b: mean(q_b) ≤ 0,02` vs
  `>0,02`, bootstrap centrado da §2, Holm sobre os 3 p-valores. T4 é `refuted`
  (a informação multi-sinal **transfere**) se ao menos um `p_holm ≤ 0,025`.
  Reportar limites inferiores simultâneos de Bonferroni no nível
  `1 − 0,025/3 = 0,99167`.
- Se nenhum ramo decide: `indeterminate`. Se ambos decidirem: abortar como
  erro interno (mesma regra do S3).

**Por que margem 0,02 é mantida idêntica à do Item 12 (não recalculada aqui):**
0,02 não foi escolhida no Item 12 olhando a magnitude observada de R4 (que
ficou entre 0,028 e 0,051, acima da margem) — foi fixada a priori como o
"limiar de contribuição material" em pontos de recall, herdado do mesmo número
usado em P3 (Item 11) desde 19/09. Trocar esse número agora, sem nenhuma nova
justificativa conceitual, seria dar a impressão de calibração post-hoc — na
direção oposta (poderia tanto facilitar quanto dificultar a confirmação,
dependendo de qual direção se escolhesse, e qualquer escolha motivada por
"o que pareceria melhor no MuSiQue" é proibida por definição, já que o MuSiQue
não foi visto). Manter 0,02 preserva a interpretabilidade de comparar a mesma
unidade de efeito através dos itens 11–12–13.

---

## 6. T5 — saturação exata do teto, regra determinística (não bootstrap)

Conforme §3.5: `gap_i = oracle_ceiling_i − reranker_plus_supervised_i` em 512.
`refuted` sse todo `gap_i = 0`; `confirmed` sse algum `gap_i > 0`; qualquer
`gap_i < 0` invalida a corrida. Reportar contagem/proporção de `gap_i > 0` e o
teste binomial de `Pr(gap_i>0) > 0,5` como robustez descritiva apenas — nunca
decide o veredito (mesma linguagem do S4 do Item 12).

## 7. T6 — censo de ativação, gate de implementação

Conforme §3.6 `[corr. maestro]`: (a) S derivado analiticamente; (b) S com força
zero em todo pool do MuSiQue sob produto e mínimo; (c) S = as 16 mortas do
HotpotQA. Falha em (b) ou (c) **para** a corrida antes de qualquer leitura de
T2-R1/T3/T4/T5. (d) Regras fora de S: descritivo. Registrar em `manifest.json`
como `activation_census_musique`, `theorem_dead_set`, `theorem_dead_set_zero_everywhere: bool`
e `theorem_dead_set_matches_hotpotqa: bool`.

---

## 8. O que fica fora de família — descritivo e exploratório, sem alfa de confirmação

| item | tratamento | motivo |
|---|---|---|
| T1 (magnitude do gap oráculo−topk @512) | descritivo, IC não corrigido | ver §3.1; redundante com T2-R1/T5 como teste formal |
| T2-parte-R3 (`gain_256 − gain_1024`, reranker) | exploratório, teste próprio α=0,05 sem correção, rotulado "exploratório" | ver §3.2; já confirmado com folga no HotpotQA, baixo valor marginal de generalização |
| análogo de R2 (`oracle_ceiling − reranker_topk` @512 < 0,08) | descritivo apenas, sem teste | mesmo vetor de T1/T5 (a interpretação do Item 12 já observa que R2 e R5 "usam o mesmo vetor, mas respondem perguntas diferentes"); testar formalmente aqui duplicaria alfa sobre informação já coberta pela dupla T1(descritivo)+T5(determinístico) sem acrescentar uma pergunta nova de transferência |
| `fuzzy_20rules` — recall vs. `topk_relevance`, todos os orçamentos | descritivo apenas (tabela + figura), sem teste de hipótese | o rascunho não lista comparação de recall do fuzzy como previsão (só o censo, T6); no HotpotQA o fuzzy perde para o top-k de forma já bem estabelecida (item 2/3/6), e o Item 13 não teria poder marginal informativo em testar de novo a mesma perda sem uma pergunta de transferência nova associada — mas **omitir completamente o número seria esconder informação**, por isso ele é reportado, só não decide nada |

Isso resolve o ponto levantado na tarefa: **há um braço (`fuzzy_20rules`) sem
hipótese confirmatória associada além do censo T6.** É um desenho intencional,
não um esquecimento do rascunho — mas precisa estar escrito, porque um braço
correndo sem nenhuma leitura científica planejada é exatamente o tipo de
lacuna que os planos anteriores (item 11 P1, item 12 R5) sempre tornaram
explícita em vez de deixar implícita.

---

## 9. MDE/poder aproximado, n ≈ 2.367 — proxy do HotpotQA, não do MuSiQue

Desvios-padrão de contrastes pareados **medidos agora sobre
`artifacts/reranker/curve.csv`** (HotpotQA, N=3.689) — usados como **proxy**
de ordem de grandeza, não como parâmetro do MuSiQue. O SD de `logistic_n10 −
topk_relevance` foi **retro-calculado por inversão** do limite de confiança já
publicado em `data_efficiency/analysis/hypothesis_tests.csv` (linha P2, n=10,
512): `SE = (estimate − lower_bound) / z_{0,99375} = (0,05506 − 0,04543) /
2,4977 ≈ 0,003853`; `SD = SE·√3689 ≈ 0,2340` — sem abrir `curve.csv` do Item 11.

| hipótese | orçamento | SD proxy (HotpotQA) | α efetivo | SE (n=2.367) | MDE (poder 80%) | margem | folga? |
|---|---|---|---|---|---|---|---|
| T2-R1 | 512 | 0,3026 | 0,025 (Holm m=2, pior caso) | 0,00622 | 0,0174 | 0 | qualquer efeito ≳0,017 é detectável |
| T3 | 512 | 0,2340 (retro-calc.) | 0,025 (Holm m=2, pior caso) | 0,00481 | 0,0135 | 0 | idem, ≳0,014 |
| T4 (ramo IUT) | 256 | 0,2379 | 0,025 | 0,00489 | 0,0137 | 0,02 | margem 46% acima do MDE |
| T4 (ramo IUT) | 512 | 0,2344 | 0,025 | 0,00482 | 0,0135 | 0,02 | margem 48% acima do MDE |
| T4 (ramo IUT) | 1024 | 0,1527 | 0,025 | 0,00314 | 0,0088 | 0,02 | margem 127% acima do MDE |
| T4 (ramo Holm-refute) | 256 | 0,2379 | 0,00833 (m=3, pior caso) | 0,00489 | 0,0158 | 0,02 | margem 27% acima do MDE |
| T4 (ramo Holm-refute) | 512 | 0,2344 | 0,00833 | 0,00482 | 0,0156 | 0,02 | margem 28% acima do MDE |
| T4 (ramo Holm-refute) | 1024 | 0,1527 | 0,00833 | 0,00314 | 0,0102 | 0,02 | margem 96% acima do MDE |
| T2-parte-R3 (exploratório) | 256 vs 1024 | 0,3381 | 0,05 | 0,00695 | 0,0173 | 0 | — |

Script reprodutível na §10. **Leitura:** com n≈2.367 e as correções desta
seção, o desenho resolve efeitos a partir de ~0,009–0,017 ponto de recall,
dependendo da célula. Para T4, a margem de 0,02 fica acima do MDE em todos os
seis pares (orçamento × ramo) — mesma folga estrutural que o Item 11
documentou para P3 (§7.1 daquele plano), não o problema oposto que o item 2
tinha em n=1000. Para T2-R1 e T3 (margem 0), qualquer efeito detectável já
confirma — o MDE só informa a menor magnitude que o desenho consegue
distinguir de zero.

**Isto é um proxy, não um cálculo de poder do MuSiQue.** A variância real do
MuSiQue pode ser maior (mais distratores por desenho, 2–4 gold em vez de 2,
pool de 20 em vez de 10) ou menor; o número final a citar no relatório é o SD
observado no próprio MuSiQue, reportado ao lado do resultado.

**O que fazer se descartes reduzirem `n`:** o manifesto de avaliação (§11)
conta perguntas descartadas por gold ausente do pool. Se o `n` final cair
abaixo de 2.367, recalcular esta tabela substituindo `N` pelo valor real
**antes** de interpretar qualquer p-valor, com o mesmo script da §10. Regra de
alerta: se o MDE recalculado de qualquer célula de T4 **ultrapassar** a margem
de 0,02, essa célula deve ser rotulada "poder insuficiente" no `summary.json`
e a não-confirmação daquela célula não pode ser lida como evidência contra a
transferência — apenas como inconclusiva. Nenhuma margem é reduzida para
compensar a perda de poder.

---

## 10. Script de dimensionamento (único código executado neste plano)

```python
# scratchpad/mde_item13.py
import math
import pandas as pd
import numpy as np
from scipy.stats import norm

def mde(sd, n, alpha, power=0.8):
    se = sd / math.sqrt(n)
    za, zb = norm.ppf(1 - alpha), norm.ppf(power)
    return se, (za + zb) * se

# 1) SDs medidos sobre o HotpotQA (proxy), a partir do curve.csv do Item 12
df = pd.read_csv("artifacts/reranker/curve.csv")
piv = df.pivot(index="question_id", columns=["arm", "budget_tokens"], values="gold_recall")

sd_r1 = {b: (piv[("reranker_topk", b)] - piv[("topk_relevance", b)]).std(ddof=1)
         for b in (256, 512, 1024)}
sd_r4 = {b: (piv[("reranker_plus_supervised", b)] - piv[("reranker_topk", b)]).std(ddof=1)
         for b in (256, 512, 1024)}
sd_r3 = (piv[("reranker_topk", 256)] - piv[("topk_relevance", 256)]
         - piv[("reranker_topk", 1024)] + piv[("topk_relevance", 1024)]).std(ddof=1)

# 2) SD do logistic_n10 vs topk, retro-calculado do IC ja publicado do Item 11
# (nao le curve.csv do Item 11, 110 MB, por instrucao explicita)
est, lb, conf, n_hotpot = 0.05505557061534291, 0.04543236649498507, 0.99375, 3689
z = norm.ppf(conf)
se_logn10 = (est - lb) / z
sd_logn10 = se_logn10 * math.sqrt(n_hotpot)

N_MUSIQUE = 2367  # recalcular com o n real do manifesto quando existir

print("Familia A (Holm m=2, alpha_efetivo=0.025):")
for label, sd in [("T2-R1 @512", sd_r1[512]), ("T3 logistic_n10 @512", sd_logn10)]:
    se, m = mde(sd, N_MUSIQUE, 0.05 / 2)
    print(f"  {label}: SD={sd:.4f} SE={se:.5f} MDE(80%)={m:.4f}")

print("Familia B (T4, ramo IUT alpha=0.025 / ramo Holm-refute m=3 alpha=0.025/3):")
for b in (256, 512, 1024):
    se_iut, m_iut = mde(sd_r4[b], N_MUSIQUE, 0.025)
    se_ref, m_ref = mde(sd_r4[b], N_MUSIQUE, 0.025 / 3)
    print(f"  budget={b}: SD={sd_r4[b]:.4f} MDE_IUT={m_iut:.4f} MDE_Holm-refute={m_ref:.4f}")

print("Exploratorio T2-parte-R3 (alpha=0.05, sem correcao):")
se, m = mde(sd_r3, N_MUSIQUE, 0.05)
print(f"  SD={sd_r3:.4f} MDE(80%)={m:.4f}")
```

Saída (`N=2367`, HotpotQA como proxy) já reproduzida na tabela da §9.
**Reexecutar substituindo `N_MUSIQUE` pelo `n` real e, opcionalmente, os `sd_*`
pelos SDs observados no próprio MuSiQue** assim que a corrida terminar — a
tabela da §9 é um limite de planejamento, não o número final a citar no paper.

---

## 11. Comparação cruzada HotpotQA×MuSiQue — família própria, rotulada exploratória

Incluída, não excluída, porque é uma pergunta de discussão genuinamente útil
para o paper ("o ganho do reranker é menor no domínio multi-hop com mais
distratores?") — mas com salvaguardas fortes contra qualquer leitura
confirmatória.

- **TX1 (única desta família):** `Δ_cross = gain_reranker_MuSiQue@512 −
  gain_reranker_HotpotQA@512`, onde `gain_reranker_d = reranker_topk −
  topk_relevance` no dataset `d`. HotpotQA e MuSiQue são amostras
  **independentes** (perguntas disjuntas, datasets diferentes) — não pareadas.
  Método: bootstrap independente de cada amostra (reamostrar `question_id` do
  MuSiQue com seus próprios índices; reamostrar `question_id` do HotpotQA,
  reaproveitando o `curve.csv` do Item 12, com seus próprios índices,
  **gerador de seed separado, `20260924`** `[corr. maestro]`, para não confundir com a
  matriz `I` da §2) e subtrair as duas distribuições bootstrap ponto a ponto
  para formar o IC de `Δ_cross`.
- α = 0,05, **sem correção** (m=1, teste único desta família) — mas
  **rotulado explicitamente "exploratório" em todo artefato e toda figura**,
  nunca reportado ao lado de T2-R1/T3/T4 como se pertencesse à mesma família
  confirmatória, e nunca usado para reabrir ou revisar o veredito de T2-R1.
- **Ressalva obrigatória no relatório:** os dois "ganhos" não medem
  exatamente a mesma quantidade — o pool tem 10 parágrafos no HotpotQA e 20 no
  MuSiQue, e o número de gold varia (2 fixo vs. 2–4). `Δ_cross` compara a
  mesma fórmula de contraste sob desenhos de pool diferentes, não um
  experimento controlado de "mesmo desenho, dataset diferente". Isso deve
  constar como limitação, não como nota de rodapé escondida.

Se o Eduardo preferir simplesmente omitir TX1 do pipeline de análise
congelado (em vez de rodá-la como exploratória), a alternativa é excluí-la
inteiramente e discutir a diferença qualitativamente no texto, comparando as
duas tabelas lado a lado sem teste formal — ambas as opções são defensáveis;
a decisão de incluir o teste ou só a tabela fica registrada como pendência
para o Eduardo (§13).

---

## 12. Texto proposto para §4 e §5 do pré-registro

*(Pronto para colar — substitui os esqueletos atuais de §4 e §5 de
`docs/preregistro/item13_transferencia_musique.md`.)*

### §4. Previsões falsificáveis (substituindo a lista de T1–T6)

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

### §5. Regra de decisão, escrita ANTES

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

---

## 13. Gates de validação da análise (estilo S5 do Item 12)

Antes de qualquer interpretação de T2-R1/T3/T4/T5/TX1:

1. Validar hashes, commit, código, revisão do dataset (`c8f4f8c9465fb69d31a8eae894c3fd509c4ca321`),
   modelo, cache-base, split e este plano + o pré-registro contra
   `artifacts/musique_eval/manifest.json` e `artifacts/musique_transfer/manifest.json`.
2. **Exclusão das 50 perguntas conferida por ID**, não por contagem: o
   manifesto lista os 50 `question_id` excluídos; validar que nenhum aparece
   em nenhum arquivo de avaliação, e que o conjunto avaliado é exatamente
   `{todas as validation} \ {50 excluídas} \ {descartes por gold ausente}`.
3. Contagem de descartes por gold ausente do pool reportada explicitamente
   (nunca silenciosa); `n` final documentado e usado em toda MDE recalculada.
4. `selected_tokens ≤ budget_tokens` em toda linha, todo braço.
5. `oracle_ceiling` nunca abaixo de nenhum outro braço, ponto a ponto (Gate
   G1, §12).
6. **Teste golden de re-ajuste:** o `logistic_n10` (5 seeds), o `gbm_full` e
   o `reranker_plus_supervised` re-treinados de forma determinística
   reproduzem exatamente as seleções gravadas nos `curve.csv` dos itens 11/12
   no `test` do HotpotQA, célula a célula, antes de aplicar qualquer modelo
   ao MuSiQue. Divergência para a corrida.
7. **Zero leitura do `train` do MuSiQue** `[corr. maestro]` — o pipeline carrega
   o MuSiQue por **caminho explícito** do arquivo `musique_ans_v1.0_dev.jsonl`
   do snapshot `c8f4f8c9…`, com SHA-256 do arquivo no manifesto; um teste
   unitário prova que o loader recusa qualquer outro arquivo ou split
   (inclusive `musique_ans_v1.0_train.jsonl`).
8. T6 `[corr. maestro]`: o conjunto S derivado do teorema tem força zero em todo
   pool (produto e mínimo) e coincide com as 16 mortas do HotpotQA, antes de
   qualquer outra leitura (§7). Regras fora de S: só descritivo.
9. Conjunto de `question_id` idêntico entre todos os 7 braços × 4 orçamentos.
10. `gold_recall` finito em `[0,1]` em toda linha.
11. Contagem de gold por pergunta (2–4) validada contra o dataset declarado,
    reportada como censo (mesma disciplina do `gold_chunks_census` do
    Item 11), sem presumir a distribuição declarada no pré-registro.

Falta, duplicação, célula truncada ou divergência de proveniência torna a
corrida `invalid`; não se completa silenciosamente e não se resume — mesma
regra do A7 (Item 11) e do S5 (Item 12).

Artefatos exigidos (já listados no rascunho do pré-registro, §6, reafirmados
aqui): `artifacts/musique_eval/manifest.json`,
`artifacts/cache/musique_feature_cache.csv` + manifesto,
`artifacts/musique_transfer/{curve.csv, manifest.json, reranker_scores.csv}`,
`artifacts/musique_transfer/analysis/{summary.json, hypothesis_tests.csv,
validation_report.json, analysis_manifest.json}`. O manifesto de análise
vincula os inputs do run, este plano, o pré-registro (datado e commitado
junto), o commit e o hash do pós-processador. A análise recusa output
existente não vazio e publica uma geração atomicamente.

---

## 14. Decisões que ficam para o Eduardo

**DECIDIDO pelo Eduardo ao congelar (2026-09-23T17:56:58-03:00):** TX1 reduzida a tabela descritiva sem
p-valor (a família da §11 não é testada; o seed `20260924` fica reservado a
exploratórias com bootstrap descritivo, se houver); `fuzzy_20rules` com tabela
descritiva completa; piso operacional n = 1.800.

**Recomendações do maestro `[corr. maestro]`** (o Eduardo decide):
- **TX1** → tabela comparativa **descritiva, sem p-valor**: os pools não são
  comparáveis (10 vs 20 parágrafos, 2 vs 2–4 gold), e um teste formal convida a
  ler como confirmação o que é discussão.
- **`fuzzy_20rules`** → tabela descritiva completa, todos os orçamentos.
- **Piso operacional de n → 1.800.** Abaixo disso, parar e reportar antes da
  análise. Conta: o pior MDE de T4 (ramo Holm-refute, 256) é 0,0158 em n=2.367;
  escalado por √(2.367/1.800) = 1,147 dá **0,0181 < 0,02**. O ponto de
  equilíbrio (MDE = 0,02) seria n ≈ 2.367·(0,0158/0,02)² ≈ 1.477; 1.800 deixa folga.

1. **Manter TX1 (comparação cruzada HotpotQA×MuSiQue) como teste exploratório
   formal, ou reduzi-la a uma tabela comparativa sem teste de hipótese?**
   Ambas as opções são estatisticamente defensáveis (§11); a diferença é só
   quanto de aparato formal o Item 13 carrega para uma pergunta que é
   discussão, não confirmação.
2. **Reportar o recall do `fuzzy_20rules` vs. `topk_relevance` como tabela
   descritiva completa (todos os orçamentos) ou só mencionar que ele corre e
   remeter ao censo T6?** Recomendação deste plano: tabela completa, mas é
   uma escolha de quanto peso dar a um braço sem previsão associada (§8).
3. *(removida `[corr. maestro]`: seeds fixadas em `20260923` e `20260924`, sem colisão.)*
4. **Se `n` final cair abaixo de ~1.800–2.000** (por exemplo, se descartes
   por gold ausente forem maiores que o esperado), o plano recomenda
   recalcular o MDE e marcar células de T4 como "poder insuficiente" quando
   apropriado (§9) — mas não há um piso de `n` abaixo do qual o Eduardo queira
   suspender a corrida e revisar o desenho antes de gastar o orçamento de
   inferência (LLM não é chamado aqui, mas o cache do cross-encoder e do
   modelo denso ainda tem custo). Isso fica como decisão de operação, não
   estatística.

---

## 15. Problemas de desenho encontrados no rascunho, e como este plano os resolve

- **T1 sem margem** → reclassificada como gate determinístico + descritivo
  (§3.1), evitando um teste que seria quase garantido por construção.
- **T2 misturava duas hipóteses (existência + interação com orçamento) num
  único bullet** → desmembrada em T2-R1 (confirmatória) e T2-parte-R3
  (exploratória) (§3.2).
- **T4 dizia "> margem" sem declarar o valor** → fixada em 0,02, com
  justificativa de manter o mesmo número do Item 12 em vez de recalibrar
  (§5).
- **Braço `fuzzy_20rules` sem nenhuma hipótese de recall associada além do
  censo** → não é um bug do rascunho (é intencional, dado que a perda do
  fuzzy para o top-k já está bem estabelecida no HotpotQA), mas precisava
  estar escrito para não parecer um esquecimento; tratado como descritivo
  (§8).
- **Nenhuma família nem correção de multiplicidade declarada** → duas
  famílias confirmatórias (A: Holm m=2; B: IUT/Holm ternário m=3 por ramo,
  três orçamentos) mais uma família exploratória separada (§4, §5, §11),
  seguindo a mesma disciplina "sem FWER global único para o item inteiro" que
  o Item 12 já havia estabelecido.
- **Nenhum MDE calculado antes da corrida** → §9–§10, com proxy declarado do
  HotpotQA, retro-cálculo do SD do `logistic_n10` sem abrir o `curve.csv` de
  110 MB, e regra explícita para o caso de `n` menor que o esperado.
