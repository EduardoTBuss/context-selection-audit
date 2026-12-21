# Plano estatístico pré-corrida — Item 12

**Data:** 2026-09-22
**Estado dos dados:** nenhum score do cross-encoder, curva do Item 12 ou
resultado R1–R5 foi gerado ou inspecionado antes deste documento.
**Documentos normativos anteriores:**
`docs/preregistro/item12_reranker_cross_encoder.md` e
`docs/preregistro/item12_decisoes_implementacao_pre_run_2026-09-22.md`.

Este plano fecha a estatística executável antes da primeira inferência real. Ele
preserva braços, orçamentos, margens e leituras científicas do pré-registro. A
única correção conceitual é R5: como o oráculo domina ponto a ponto por
construção, a fronteira de média zero é degenerada e não admite bootstrap
regular. R5 recebe a regra determinística adequada, análoga ao controle P1 do
Item 11.

## S1. Unidade, alinhamento e bootstrap compartilhado

- unidade inferencial: `question_id` do split `test`, `N=3689`;
- braços e orçamentos são medidas repetidas dentro da mesma pergunta;
- validar igualdade exata dos conjuntos de IDs e alinhar todos os vetores por
  `question_id` em ordem lexicográfica crescente;
- `B=10000`, seed `20260922`;
- instanciar `np.random.default_rng(20260922)` exatamente uma vez e construir
  conceitualmente:

```python
I = rng.integers(0, 3689, size=(10000, 3689), endpoint=False)
```

A mesma matriz conceitual `I` é reutilizada em R1, R2, R3 e R4. Execução em
blocos é permitida somente se consumir a mesma sequência e produzir o mesmo
`I`. As perguntas, não parágrafos ou seeds, são reamostradas.

Para testar a alternativa `s * (mu - delta) > 0`, com `s` em `{+1,-1}` e vetor
de contraste `x`:

```text
y_i  = s * (x_i - delta)
Tobs = mean(y)
y0   = y - mean(y)
Tb_b = mean(y0[I[b]])
p    = (1 + count(Tb_b >= Tobs)) / (B + 1)
```

Usar comparação `>=`, incluir todas as `B` réplicas e nunca reinicializar o
RNG. Igualdade pertence à nula; decisões rejeitam com `p_ajustado <= alpha`.

Limites básicos unilaterais usam erros `e_b = theta_b* - theta`, quantil
`higher` no limite inferior e `lower` no limite superior.

## S2. Família principal R1–R3

R1, R2 e R3 formam uma família confirmatória com Holm canônico `m=3` e
`alpha=0.05`. O veredito vem dos p-valores Holm. Para localização, reportar
limites simultâneos conservadores de Bonferroni no nível individual
`1 - 0.05/3 = 0.9833333333333333`.

### R1 — ganho material em 512

```text
x_i     = recall(reranker_topk, 512)_i - recall(topk_relevance, 512)_i
s       = +1
delta   = 0.10
H0      = mean(x) <= 0.10
H1      = mean(x) > 0.10
```

R1 é `confirmed` somente se o p-valor Holm for `<=0.05`. Reportar média e
limite inferior Bonferroni. A faixa esperada de 0,92–0,97 é diagnóstico
descritivo pré-registrado, não uma segunda regra de decisão.

### R2 — gap residual menor que 0,08

```text
x_i     = recall(oracle_ceiling, 512)_i - recall(reranker_topk, 512)_i
s       = -1
delta   = 0.08
H0      = mean(x) >= 0.08
H1      = mean(x) < 0.08
```

R2 é `confirmed` somente se o p-valor Holm for `<=0.05`. Reportar média e
limite superior Bonferroni. Limite tocando `0.08` não confirma.

### R3 — ganho maior no orçamento apertado

```text
gain_b  = recall(reranker_topk, b) - recall(topk_relevance, b)
x_i     = gain_256,i - gain_1024,i
s       = +1
delta   = 0
H0      = mean(x) <= 0
H1      = mean(x) > 0
```

R3 é `confirmed` somente se o p-valor Holm for `<=0.05`. Reportar média e
limite inferior Bonferroni. Igualdade não confirma.

Para R1–R3, não rejeitar significa `not_confirmed`, nunca confirmação da nula,
equivalência ou efeito ausente. O ponto estimado no lado previsto sem rejeição
não recebe rótulo “quase”.

## S3. R4 — contribuição residual das dez features

Para cada `b` em `{256,512,1024}`:

```text
q_b,i = recall(reranker_plus_supervised, b)_i
        - recall(reranker_topk, b)_i
margin = 0.02
```

R4 usa veredito ternário e divide `alpha=0.05` igualmente entre os dois ramos
direcionais, controlando o erro combinado por união:

### Confirmação universal — IUT, alpha 0,025

Para cada orçamento, testar `H0_b: mean(q_b) >= 0.02` contra `<0.02` e calcular
o limite superior básico unilateral de 97,5%. R4 é `confirmed` somente se os
três limites forem **estritamente menores** que `0.02`. Por ser uma conjunção,
o IUT não recebe correção adicional entre os três componentes.

### Refutação existencial — Holm m=3, alpha 0,025

Para cada orçamento, testar `H0_b: mean(q_b) <= 0.02` contra `>0.02` com o
bootstrap centrado de S1 e aplicar Holm `m=3`. R4 é `refuted` se ao menos um
p-valor ajustado for `<=0.025`. Como localização, reportar limites inferiores
simultâneos de Bonferroni no nível individual
`1 - 0.025/3 = 0.9916666666666667`.

Se nenhum ramo decide, R4 é `indeterminate`. Se ambos decidirem, abortar como
erro interno. Limite igual a `0.02` não confirma nem refuta. Esta família é
separada de R1–R3; não alegar FWER global único para todo o experimento.

Há um único ajuste supervisionado por orçamento e seed fixa 11. Se uma versão
futura introduzir múltiplas seeds, elas devem ser agregadas dentro da pergunta
antes do bootstrap e não aumentam `N`.

## S4. R5 — saturação exata do teto

Em 512 tokens, por construção:

```text
gap_i = recall(oracle_ceiling)_i - recall(reranker_topk)_i >= 0
```

Logo `mean(gap)=0` equivale a `gap_i=0` para todas as perguntas, e um bootstrap
centrado na fronteira zero seria uma inferência degenerada. A regra correta é
determinística sobre o test congelado:

- R5 é `refuted` (“o reranker alcançou o teto empírico”) somente se todos os
  3.689 `gap_i` forem exatamente zero;
- R5 é `confirmed` (“não alcançou o teto empírico”) se ao menos um `gap_i` for
  estritamente positivo;
- qualquer `gap_i < 0` invalida a corrida, porque o oráculo deixaria de ser teto.

Reportar média do gap, contagem e proporção de perguntas com gap positivo. Como
robustez descritiva de estimando distinto, pode-se reportar o teste binomial
unilateral de `Pr(gap_i>0) > 0.5`, tratando zero como não sucesso; ele nunca
determina o veredito R5. Não reportar p-valor bootstrap de média zero, não
chamar falha de rejeição de “saturação” e não extrapolar a regra determinística
para garantia populacional.

R2 e R5 usam o mesmo vetor, mas respondem perguntas diferentes: R2 testa se o
gap médio é menor que `0.08`; R5 testa igualdade empírica exata ao teto.

## S5. Gates e artefatos estruturados

Antes de qualquer interpretação:

1. validar hashes, commit, código, modelo, revisão, pesos, cache-base, split e
   documentos normativos contra `manifest.json`;
2. validar 51.546 scores únicos em `train+test`, zero `dev`, finitos e em
   `[0,1]`;
3. validar 59.024 linhas de curva, 16 grupos × 3.689 IDs idênticos, métricas
   finitas, zero `selected_tokens > budget` e oráculo nunca abaixo de um braço;
4. confirmar top-k e oráculo ponto a ponto contra as mesmas fontes únicas do
   Item 11;
5. validar que nenhum label ou conjunto gold alcançou o provider, feature ou
   seletor.

O pós-processador produzirá somente artefatos estruturados sob
`artifacts/reranker/analysis/`:

- `analysis_manifest.json`;
- `validation_report.json`;
- `hypothesis_tests.csv`;
- `summary.json`.

O manifesto vincula os três inputs do run, este plano, o pré-registro, o adendo
de implementação, o commit e o hash do pós-processador. A análise recusa output
existente não vazio e publica uma geração atomicamente.

Nenhuma figura, tabela de paper ou redação narrativa é autorizada nesta fase.
