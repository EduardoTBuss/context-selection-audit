# Adendo de execução pré-análise — Item 11

**Data:** 2026-09-20
**Estado dos dados:** o bruto foi gerado e validado estruturalmente, mas nenhum
efeito, média por braço, p-valor ou veredito P1–P5 foi calculado ou inspecionado
antes deste arquivo.
**Motivo:** uma revisão independente do contrato executável encontrou três
operações ainda subespecificadas no adendo pré-corrida: intervalos de P2/P5,
refutação de P4 e a distribuição de estabilidade de `n*`.

Este arquivo não muda braços, dados, splits, seeds, margens ou famílias. Ele
fecha somente a implementação matemática dessas três operações. Nas matérias
abaixo, prevalece sobre qualquer formulação incompatível nos dois documentos
estatísticos anteriores.

## E1. Convenção bootstrap comum

Para uma família, usa-se uma única matriz de índices de perguntas com
`B=10.000` e `default_rng(20260919)`, compartilhada entre todas as células da
família. Seeds de treino são agregadas dentro da pergunta antes do contraste.

Antes de construir qualquer contraste, todos os vetores são alinhados pela
ordem lexicográfica crescente de `question_id`, após validar igualdade exata do
conjunto de IDs. Instancia-se `rng = np.random.default_rng(20260919)`
exatamente uma vez e define-se conceitualmente
`I = rng.integers(0, N, size=(B, N), endpoint=False)`. A mesma matriz `I` é
reutilizada em P2, P3, P4, P5 e E4; o RNG não é reinicializado por célula ou
família. Execução em blocos é permitida somente se consumir a mesma sequência
de números e produzir a mesma matriz conceitual `I`.

Para diferenças `d` e margem `delta`:

```
Tobs = mean(d) - delta
d0_i = d_i - mean(d) + delta
Tb   = mean(d0*) - delta
p    = (1 + count(Tb >= Tobs)) / (B + 1)
```

A comparação é `>=`; o p-valor nunca é zero. Holm usa a ordenação canônica por
p-valor, nunca por dose ou orçamento.

Para limites básicos, define-se o erro bootstrap `e_b = theta_b* - theta`.
Quantis usam o método `higher` no limite inferior e `lower` no limite superior.

## E2. Intervalos de P2 e P5

O veredito continua vindo dos p-valores de E1 com Holm `m=8` para P2 e `m=3`
para P5. Para não definir alfa a partir do rank Holm observado, os tamanhos de
efeito usam limites inferiores simultâneos conservadores de Bonferroni:

```
q_P2 = 1 - 0.05/8
q_P5 = 1 - 0.05/3
L    = theta - quantile_q(e, method="higher")
IC   = [L, +infinito)
```

O relatório distingue explicitamente o veredito Holm dos limites simultâneos
Bonferroni. Significância por Holm com limite Bonferroni cruzando zero é
permitida e deve ser descrita como localização não sustentada pelo limite
simultâneo conservador.

## E3. P4 — confirmação e refutação

Para cada braço em 512 tokens, `gap = recall(oracle) - recall(braco)`.

### Confirmação universal

Para cada braço:

```
L95 = mean(gap) - quantile_0.95(e_gap, method="higher")
```

P4 é `confirmed` somente se os quatro `L95` forem estritamente maiores que
`0,10`. É uma IUT; não há correção entre os quatro componentes.

### Refutação existencial

Para cada braço:

```
Tobs  = 0.10 - mean(gap)
gap0  = gap - mean(gap) + 0.10
Tb    = 0.10 - mean(gap0*)
p     = (1 + count(Tb >= Tobs)) / (B + 1)
```

Aplicar Holm `m=4`. P4 é `refuted` se ao menos um p ajustado for `<=0,05`.
Como localização conservadora, reportar também o limite superior simultâneo:

```
q = 0.05/4
U = mean(gap) - quantile_q(e_gap, method="lower")
IC = (-infinito, U]
```

Se nem a confirmação universal nem a refutação existencial ocorrerem, P4 é
`indeterminate`. Se ambas ocorrerem, o pós-processador deve abortar por erro
interno. Igualdade ou limite tocando `0,10` não conta como evidência estrita.

## E4. `n*` e estabilidade condicional sem bootstrap duplamente aninhado

O `n*` pontual usa os oito p-valores primários de P2, Holm canônico e a regra de
sufixo já congelada: é o menor `n` cujo teste e todos os `n` maiores rejeitam.
Se `1488` não rejeitar, `n*=none`.

Para a distribuição de estabilidade, não se executa bootstrap `B x B`.
Adota-se o procedimento condicional abaixo, congelado antes da análise:

1. Para cada `n`, pré-computar e ordenar uma vez o vetor nulo `Tb_n` de E1,
   usando a matriz compartilhada de 10.000 índices.
   Com `delta=0`, define-se explicitamente
   `Tb_n[b] = mean((d_n - mean(d_n))[I[b]])` e
   `Tobs_r,n = mean(d_n[I[r]])`. A contagem em `p_r,n` percorre todos os `B`
   elementos de `Tb_n`, inclusive o índice `r`, usando comparação `>=`.
2. Para cada réplica externa `r`, calcular `Tobs_r,n` como a média do contraste
   original reamostrado pelos índices de `r`, contra margem zero.
3. Calcular
   `p_r,n = (1 + count(Tb_n >= Tobs_r,n)) / (B + 1)` por busca no vetor nulo
   ordenado.
4. Dentro da réplica `r`, reaplicar Holm aos oito `p_r,n` e depois a regra de
   sufixo completa.
5. Contabilizar o resultado em
   `{none,10,25,50,100,250,500,1000,1488}`; as contagens somam `B`.

Esta saída será chamada **distribuição de estabilidade bootstrap condicional ao
vetor nulo empírico original**, nunca intervalo de confiança de `n*`. Os mesmos
índices são usados nos oito valores de `n` em cada réplica.

## E5. Saídas desta fase

Esta fase produz somente artefatos estruturados, não figuras nem texto do
paper:

- `analysis_manifest.json`;
- `validation_report.json`;
- `hypothesis_tests.csv`;
- `table_resultado_completo.csv`;
- `summary.json`;
- `n_star_distribution.csv`.

O manifesto de análise inclui hashes do bruto, do manifesto da corrida e dos
três documentos estatísticos. Qualquer falha no gate estrutural gera estado
`invalid` e proíbe vereditos.

## Proveniência

Fechamento proposto pelo `experiment-design-statistics-reviewer` e aceito pelo
maestro em 2026-09-20, antes de executar ou inspecionar a análise do Item 11.
O bruto foi preservado sem alteração.
