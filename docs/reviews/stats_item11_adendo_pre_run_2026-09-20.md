# Adendo pré-corrida — Item 11

**Data:** 2026-09-20  
**Estado dos dados:** o grid real ainda não foi executado; `artifacts/data_efficiency/curve.csv` não existe.  
**Motivo:** revisão independente encontrou ambiguidades executáveis no plano de 2026-09-19 antes de qualquer resultado científico.

Este adendo preserva integralmente o pré-registro e as decisões D1–D10. Ele
corrige somente a leitura estatística de P1, P2, P4, P5 e `n*`, além de declarar
a semântica do GBM com os defaults já congelados. Nas matérias abaixo, este
adendo prevalece sobre as seções 1.3, 1.5, 2, 3 e 6 de
`stats_item11_plano_2026-09-19.md`. O restante daquele plano continua válido,
inclusive Holm `m=6` e margem `0,02` para P3, bootstrap agrupado por pergunta,
agregação das seeds dentro da pergunta e a proibição de interpretar recall de
gold como acurácia de tarefa.

## A1. Semântica do GBM com defaults congelados

Mantém-se D4: `HistGradientBoostingClassifier(max_depth=3,
random_state=seed)`, com os demais parâmetros nos defaults do scikit-learn
1.7.0. Quando o número de parágrafos excede 10.000,
`early_stopping='auto'` ativa e reserva `validation_fraction=0.1` por
estratificação de parágrafo, sem agrupamento por `question_id`.

Isso não usa `dev` ou `test`, mas viola a independência por pergunta dentro da
validação de treino e cria uma descontinuidade operacional na curva. O braço
GBM será interpretado como o procedimento congelado completo; P5 não será
apresentada como identificação causal de não linearidade. O manifesto deve
registrar, por ajuste GBM, `n_training_paragraphs`,
`do_early_stopping_`, `n_iter_`, `validation_fraction`, versão do scikit-learn
e se o limiar de 10.000 amostras foi cruzado.

Alterar `early_stopping` ou introduzir validação agrupada mudaria D4 e exigiria
novo pré-registro datado antes da corrida; este adendo não autoriza isso.

## A2. P1 — controle de sanidade

P1 abrange somente `logistic_n` e `gbm_n` em `n=0`. A invariável determinística
é a igualdade ponto a ponto entre os dois braços, pois ambos representam o
mesmo piso de ordem de pool; qualquer divergência invalida a corrida.

A comparação com top-k será feita pela diferença média de recall no split
`test`. Vitórias do piso em perguntas individuais são permitidas e não
constituem bug. Se a média do piso exceder a média do top-k, P1 é refutada e a
implementação deve ser investigada, sem presumir automaticamente erro de
código. `fuzzy_20rules` não faz parte de P1.

## A3. P2 e P5 — estimando único

O estimando primário é a diferença média pareada de recall por pergunta. Para
`10 <= n < 1488`, as cinco seeds são primeiro promediadas dentro de cada
pergunta; `n=1488` mantém sua célula única.

Teste e intervalo serão obtidos do mesmo bootstrap agrupado por pergunta,
unilateral contra margem zero, com `B=10.000` e seed `20260919`. P2 usa Holm
`m=8`; P5 usa Holm `m=3`. O teste exato de sinais será apenas análise de
robustez, rotulada como estimando distinto — probabilidade de vitória entre
pares discordantes — e não determinará o veredito primário.

Para cada contraste, depois de agregar seeds dentro da pergunta, define-se
`Tobs = mean(d) - delta`, com `delta=0` em P2/P5 e `delta=0,02` em P3. A
fronteira da nula é imposta por `d0_i = d_i - mean(d) + delta`. Em cada réplica,
reamostram-se perguntas e calcula-se `Tb = mean(d0*) - delta`. O p-valor
unilateral é `(1 + sum(Tb >= Tobs)) / (B + 1)`, incluindo a correção de Monte
Carlo. Usa-se `default_rng(20260919)` e a mesma matriz de índices entre todas as
células da mesma família; depois aplica-se o Holm correspondente.

## A4. P3 — veredito Holm e limites simultâneos

Para cada uma das seis células de P3, forma-se a diferença pareada por pergunta
`d_i = recall(modelo_1488) - recall(topk)` e estima-se `Delta = mean(d_i)`.

- O veredito usa os seis p-valores bootstrap unilaterais contra a margem
  `delta=0,02`, corrigidos por Holm `m=6`. P3 confirma se ao menos um p ajustado
  for `<=0,05`.
- Os intervalos são limites inferiores simultâneos de Bonferroni, sem alfa
  dependente do rank: nível individual `1-0,05/6 = 99,1667%`.
- Para cada célula, com erros bootstrap `e_b = Delta_b* - Delta`, calcula-se
  `L_Bonf = Delta - quantile_0,9916667(e_b, method="higher")` e reporta-se
  `[L_Bonf, +infinito)`.

O texto distinguirá o veredito existencial por Holm dos limites simultâneos
conservadores por Bonferroni. Um veredito Holm significativo com limite
Bonferroni ainda cruzando `0,02` não é contradição: registra-se "P3 confirmada
por Holm; localização não sustentada pelo limite simultâneo conservador".

## A5. P4 — polaridade e veredito ternário

Define-se `gap_b = recall(oracle_ceiling) - recall(braço)` em 512 tokens. P4
afirma universalmente que `gap_b >= 0,10`.

- P4 é confirmada somente se, para todos os quatro braços, o limite inferior
  unilateral de 95% for maior que `0,10`; a conjunção usa IUT sem correção.
- P4 é refutada somente se ao menos um braço demonstrar `gap_b < 0,10` sob
  Holm `m=4`, pois a refutação é existencial.
- Nos demais casos, o veredito é `indeterminate`.

Falta de rejeição nunca será tratada como equivalência, confirmação ou
refutação.

## A6. Definição executável de `n*`

Para os oito valores positivos de `n`, calculam-se os p-valores primários de P2
e aplica-se Holm canônico, ordenando por p-valor. Depois, na ordem da grade,
`n*` é o menor `n` cujo teste e todos os valores maiores rejeitam.

- Se `n=1488` não rejeitar, `n*=none`.
- Se somente `n=1488` rejeitar, `n*=1488`.
- Em cada réplica bootstrap, recalculam-se os oito p-valores, o ordenamento
  Holm, os p-valores ajustados e a regra do sufixo completo.
- Os mesmos índices de perguntas são usados para todos os valores de `n` em
  cada réplica.

O resultado é uma distribuição categórica de estabilidade sobre a grade,
incluindo `none`, nunca um intervalo contínuo.

## A7. Gate estrutural anterior à inferência

Nenhuma hipótese será testada se o bruto não satisfizer simultaneamente:

- 308 grupos completos na execução padrão (`77` células × `4` orçamentos);
- 3.689 perguntas por grupo e 1.136.212 linhas no total;
- chave única `(arm, n, seed, budget_tokens, question_id)`;
- o mesmo conjunto de perguntas em todos os grupos;
- `logistic_n=0` idêntico a `gbm_n=0` por pergunta;
- recall finito em `[0,1]`, `selected_tokens <= budget_tokens` e oráculo nunca
  abaixo de um braço na mesma pergunta;
- manifesto inicial compatível com commit, cache, documentos normativos,
  matriz efetiva, ambiente e `gold_chunks_census`.

Falta, duplicação, célula truncada ou divergência de proveniência torna a
corrida `invalid`; não se completa silenciosamente e não se resume.

## Proveniência da correção

Revisão independente pré-corrida: `experiment-design-statistics-reviewer`, em
2026-09-20. Nenhum resultado do Item 11 foi inspecionado ou produzido durante
a revisão. Este arquivo é documentação de desenho experimental, não redação do
paper.
