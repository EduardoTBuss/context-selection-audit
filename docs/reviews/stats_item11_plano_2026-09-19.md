# Plano de análise — Item 11 (curva de eficiência de dado), fixado ANTES da corrida

**Data:** 2026-09-19 · **Papel:** validador estatístico independente · **Estado dos
dados:** nenhum. Nenhum modelo foi treinado, nenhum CSV existe. Este documento
fixa como os números serão lidos quando existirem — se algo aqui obrigar a
reler a curva de um jeito diferente do que a intuição de quem a olhar primeiro
sugerir, é o plano que vale, não a intuição.

🔴 **A métrica é recall de parágrafos gold, não acurácia de tarefa.** Nenhuma
frase deste plano autoriza falar em EM, F1 de resposta ou desempenho ponta a
ponta. Nenhuma chamada de LLM está envolvida. Isto vale igualmente para
qualquer leitura de P1–P5: "supervisionado supera top-k" significa "retém mais
parágrafo gold", nunca "responde melhor".

Este plano não reescreve nem contesta o pré-registro
(`docs/preregistro/item11_curva_eficiencia_dado.md`) nem as decisões
`docs/preregistro/item11_decisoes_implementacao.md` (D1–D8). Ele preenche a
lacuna que os dois deixam em aberto: a estatística inferencial exata, porque
"IC que exclui zero sob correção de multiplicidade" (P2) e "supera em mais de
0,02 em pelo menos um orçamento" (P3) não são, por si só, receitas de código.
Este documento é o D9-estatístico: mesma lógica de congelamento, mesmo motivo.

Honra explicitamente a jurisprudência do parecer do item 2
(`docs/reviews/stats_item2_2026-09-19.md`): (a) recall de gold, não acurácia;
(b) estrutura discreta de `gold_chunks`; (c) teste de sinais exato como
primária, acompanhado de IC bootstrap **na mesma multiplicidade**; (d) a
multiplicidade fixada uma única vez, para teste e intervalo juntos — o defeito
apontado no item 2 não pode se repetir aqui.

---

## 0. Pré-condição estrutural — verificar, não presumir

O parecer do item 2 estabeleceu, sobre uma amostra de 1000 e de 7405 perguntas
do split `validation` do HotpotQA distractor, que `gold_chunks == 2` em
**100%** dos casos. `artifacts/splits/hotpotqa_splits_manifest.json` confirma
que `train` (1.488), `dev` (2.228) e `test` (3.689) são uma **partição da
mesma pool de 7.405** perguntas (`source.split: "validation"`). Isso é forte
evidência de que a propriedade se repete em `train` e `test` — mas é uma
inferência, não uma verificação, e o pré-registro do item 2 já ensinou a não
presumir estrutura sem checar.

**Decisão:** o pipeline do item 11 **tem de** computar e gravar, no início da
corrida, o censo de `gold_chunks` por pergunta para `train` e `test`
separadamente, em `artifacts/data_efficiency/manifest.json`, campo
`gold_chunks_census`. Se `gold_chunks == 2` não for 100% em algum dos dois
splits, **todo o desenho de teste abaixo (suporte discreto, teste de sinais
exato sobre o sinal) continua válido em sua lógica geral**, mas os números de
poder/MDE da §7 recalculam com o suporte real, e isso deve ser registrado como
desvio antes de interpretar qualquer p-valor. Esse censo é um `groupby` sobre
dado já em cache — custo desprezível, não precisa rodar nenhum modelo.

---

## 1. A multiplicidade — fixada uma vez, para teste e intervalo juntos

Seguindo a jurisprudência do item 6 (§5: "a família de testes é apenas
`{P1,P2}×{orçamentos}`"), a multiplicidade é escopada **por previsão**, não
uma família única do item inteiro. Quatro famílias, mais um controle de
sanidade fora de qualquer família:

| previsão | tipo de afirmação | família | tamanho m | correção |
|---|---|---|---|---|
| P1 | controle de sanidade | — | — | nenhuma (ver §1.5) |
| P2 | existencial (∃ n\*) | `n ∈ {10,25,50,100,250,500,1000,1488}` no orçamento 512 | **8** | Holm, procedimento fechado MED (§3) |
| P3 | existencial (∃ orçamento×modelo) | `{logistic_1488, gbm_1488} × {256,512,1024}` | **6** | Holm |
| P4 | universal (∀ braço) | `{topk, fuzzy, logistic_1488, gbm_1488}` em 512 | **4** | **nenhuma** — IUT (§6) |
| P5 | existencial (∃ orçamento) | `gbm_1488 vs logistic_1488` em `{256,512,1024}` | **3** | Holm |

O IC reportado como tamanho de efeito de cada família usa **o mesmo nível
corrigido** do teste daquela família — nunca um IC a 95% simples ao lado de um
teste corrigido. Isto é a correção direta do defeito do item 2.

### 1.1 Por que P3 é m=6 e não m=3 com "melhor modelo" pré-selecionado

A pergunta do enunciado ("a família é 6? ou o 'melhor modelo' já consome grau
de liberdade?") tem resposta única defensável: **m=6, testando os dois
modelos em todos os três orçamentos, sem pré-seleção**.

Escolher "o melhor dos dois" por orçamento e testar só esse (m=3) seria
inferência pós-seleção — o clássico *winner's curse*: escolher o modelo que
mais se destacou nos dados e depois testar exatamente esse modelo com os
mesmos dados infla o erro tipo I, porque o "vencedor" já foi escolhido por ter
o maior efeito amostral. A correção mínima honesta para uma seleção de 1-em-2
antes de testar seria multiplicar o m efetivo por 2 dentro de cada orçamento —
o que dá exatamente 6. **Portanto m=6 não é uma escolha arbitrária de rigor:
é o único tratamento que evita o grau de liberdade escondido apontado no
enunciado.**

P3 é confirmada se **pelo menos uma** das 6 comparações rejeitar, sob Holm, a
hipótese nula "diferença ≤ 0,02" (ver §1.2 sobre o teste ser de margem, não de
zero). Reportar qual (quais) das 6 rejeitaram é descritivo e não precisa de
correção adicional — a existência já foi decidida pelo Holm da família.

### 1.2 P3 é um teste de margem, não um teste contra zero — atenção ao enunciado

P3 diz "supera... **em mais de 0,02**", não "supera". Isto não é a mesma
hipótese que "a diferença é diferente de zero". A ferramenta do item 2 (teste
de sinais exato contra mediana zero) testa a hipótese errada aqui se aplicada
ingenuamente. Duas soluções corretas e eu escolho a segunda:

- (a) deslocar o sinal: aplicar o teste de sinais exato sobre
  `sign(diff_i - 0,02)` em vez de `sign(diff_i)`. Isto testa a **mediana** da
  diferença contra 0,02 — válido, exato, mas testa a mediana, e o efeito de
  interesse do projeto (§38.3, "fechar o gap") é sobre a **média** (recall
  agregado sobre o corpus), não sobre a pergunta típica.
- (b) **(escolhida)** usar o próprio IC bootstrap, no nível já corrigido pela
  família de 6 (Holm), como o teste: **P3 é confirmada em uma célula
  (modelo, orçamento) sse o limite inferior do IC bootstrap unilateral, no
  nível `1 − α_Holm` daquela célula, for maior que 0,02.** Isto unifica teste
  e intervalo no mesmo objeto — a mesma recomendação que fechou o defeito do
  item 2, aqui aplicada de origem, sem a assimetria nunca existir.

O nível de corte de cada célula segue o step-down de Holm: ordenam-se os 6
p-valores brutos (calculados por inversão do IC — o p bruto de uma célula é o
menor `α` tal que o IC unilateral de nível `1−α` ainda exclui 0,02, obtido por
busca binária sobre os percentis do vetor bootstrap) e aplica-se Holm
canônico. **Reportar o IC bootstrap de cada célula no nível corrigido dela
mesma**, não um nível único para as seis — Holm não corrige todas as células
para o mesmo `α`, e o parecer do item 2 já mostrou o custo de arredondar essa
diferença.

### 1.3 P2 (n\*) e P5 usam a mesma lógica CI-como-teste, mas contra margem zero

Para P2 e P5 a margem é 0 (existência de diferença, não de diferença mínima).
Aqui os dois objetos do item 2 continuam coexistindo, porque testam contra
zero e o teste de sinais exato tem sentido direto:

- **Primária:** teste de sinais exato (binomial) sobre o sinal da diferença
  pareada, Holm sobre a família correspondente (m=8 para P2, m=3 para P5).
- **Tamanho de efeito:** IC bootstrap percentil agrupado por pergunta (§4), no
  mesmo nível corrigido de cada célula (não um único `1 − 0,05/m` — usar o
  nível exato do step-down de Holm daquela célula, espelhando o item 6).

Guarda de contagem mínima (extensão direta do Defeito 1 do parecer do item 2):
**se o número de pares discordantes de uma célula for < 30, não reportar
nenhum dos dois — reportar apenas o IC exato de Clopper-Pearson sobre a
proporção de vitórias entre discordantes**, e marcar a célula como
"insuficiente" no `summary.json`. Isto é particularmente esperado em `n`
pequeno (10, 25): um modelo treinado com poucos exemplos pode produzir um
score quase constante, empatando com o piso de ordem de pool (D1) na maioria
das perguntas.

### 1.4 P4 não entra na tabela de Holm — é afirmação universal, tratada por IUT (ver §6)

### 1.5 P1 não é testado formalmente

P1 ("com n=0 nada supera o top-k") é rotulado no próprio pré-registro como
"controle de sanidade... se falhar, há bug". Não é uma previsão científica do
item 11 — é um teste de unidade sobre D1 (o piso de ordem de pool). Trato-o
como checagem determinística: para cada (orçamento, pergunta), verificar que
`recall(n=0) <= recall(topk)` ponto a ponto (não em média — o pré-registro diz
"nada supera", que é uma afirmação por pergunta, mais forte que uma afirmação
sobre a média). Qualquer violação é reportada como anomalia em
`manifest.json`, não como p-valor. Isto é coerente com o pré-registro: uma
falha aqui pausa a leitura de P2–P5 até o bug ser resolvido, não entra como
"achado".

---

## 2. Teste primário e effect size por previsão — resumo executável

| previsão | H0 | teste primário | effect size (mesma multiplicidade) |
|---|---|---|---|
| P2 | diff(logistic_n, topk) ≤ 0 em 512, para o `n` sob teste | sinais exato, Holm m=8, procedimento fechado MED (§3) | IC bootstrap percentil, nível `1−α_Holm(n)`, cluster por pergunta |
| P3 | diff(modelo_1488, topk) ≤ 0,02, no orçamento sob teste | limite inferior do IC bootstrap unilateral > 0,02, Holm m=6 | o próprio IC (ver §1.2) |
| P4 | gap(braço, oráculo) ≥ 0,10 em 512, por braço | TOST/IUT, α=0,05 por braço, sem correção (§6) | IC bootstrap unilateral superior do gap |
| P5 | diff(gbm_1488, logistic_1488) ≤ 0 no orçamento sob teste | sinais exato, Holm m=3 | IC bootstrap percentil, nível `1−α_Holm(orç.)`, cluster por pergunta |

Unidade de todos os effect sizes: **pontos de recall de gold** (escala 0–1),
nunca proporção relativa, nunca "% de melhora".

---

## 3. Estimar n\* com incerteza — procedimento de menor-dose-eficaz (closed testing)

`n*` é formalmente análogo ao problema de **Minimum Effective Dose** da
literatura de ensaios clínicos (Ruberg 1989; Bauer 1997; Tamhane & Logan
2002): uma sequência ordenada de doses (aqui, `n`), com hipótese de que o
efeito é monotônico ou ao menos "uma vez positivo, sempre positivo" a partir
de algum ponto — que é exatamente a leitura natural de "existe um n\* a partir
do qual a logística supera". Um n\* pontual sem esse aparato é um artefato de
"o primeiro n cujo p bruto passou de 0,05", que não controla erro algum.

### 3.1 Procedimento (fechado, step-down a partir do maior n)

1. Ordenar a grade `n ∈ (1488, 1000, 500, 250, 100, 50, 25, 10)`, do maior
   para o menor — **excluindo n=0**, que é o piso de D1 e pertence a P1, não a
   P2.
2. Testar primeiro `n=1488` (diff vs topk em 512, sinais exato). Se não
   rejeitar mesmo sem correção, **parar**: não existe `n*` na grade, e P2
   falha por vacuidade — reportar isso explicitamente, não omitir.
3. Se `n=1488` rejeita, avançar para `n=1000` testado no **fechamento**: a
   hipótese "n=1000 não tem efeito" só pode ser rejeitada se a interseção
   `{n=1000 sem efeito} ∩ {n=1488 sem efeito}` também for rejeitada — pelo
   procedimento fechado isto colapsa a um teste único por nível, com o alpha
   local dado pelo Holm step-down padrão sobre os 8 p-valores brutos ordenados
   do maior `n` para o menor.
4. **`n*` = o menor `n` da grade tal que este `n` e todo `n` maior (até 1488)
   rejeitam ao nível fechado.** A primeira falha de rejeição, subindo a partir
   do menor `n`, define o corte — isto é o que torna `n*` uma fronteira e não
   um ponto isolado que pode ser cercado por ruído de ambos os lados.
5. Se nenhum `n < 1488` rejeitar mas `n=1488` rejeitar, reportar `n* = 1488`
   (o efeito só aparece com o treino inteiro) — é um resultado válido e
   diferente de "P2 falha".

Isto é o procedimento fechado clássico de MCP-Mod / MED e controla o FWER
forte exatamente pela lógica de fechamento (Marcus, Peritz & Gabriel 1976),
sem depender do formalismo específico de dose-resposta — só usa a estrutura
de conjunto aninhado que D2 já impõe aos dados (a amostra de `n=25` contém a
de `n=10` **por seed**; o teste em si compara cada `n` contra o mesmo topk
fixo, então a "estrutura aninhada" relevante para o fechamento é a ordem da
grade de `n`, não a dependência entre seeds).

### 3.2 Incerteza sobre n\*: bootstrap por pergunta, mantendo o modelo fixo

`n*` tem incerteza de duas fontes distintas, e elas **não são a mesma coisa** e
não devem ser misturadas em um único número:

1. **Incerteza de amostragem do conjunto de teste** (3.689 perguntas são uma
   amostra do universo de perguntas possíveis) — é a fonte principal e a que
   se bootstrapa.
2. **Incerteza do treino** (qual das 5 seeds sorteou quais `n` perguntas de
   treino) — é uma fonte real, mas com **apenas 5 réplicas**, é pequena demais
   para bootstrap confiável (ver §1 do parecer do item 2 sobre BCa/bootstrap-t
   colapsando com 3 pares — o mesmo problema aparece aqui com 5 seeds, só que
   pior porque nem é um bootstrap sobre uma estatística assintótica, é um
   bootstrap sobre 5 unidades inteiras).

**Procedimento concreto:**

```python
def bootstrap_n_star(diffs_by_n, question_ids, n_boot=10_000, seed=20260919):
    """
    diffs_by_n: dict {n: array} — para cada n da grade (exceto 0),
        vetor de diferenças pareadas por pergunta, JÁ agregado sobre as
        5 seeds (média por pergunta das 5 diferenças seed-específicas,
        cada uma em {-1,-0.5,0,0.5,1} -> a média cai em múltiplos de 0.1).
        topk não tem seed, então a diferença por pergunta e por seed é
        recall_seed(pergunta) - recall_topk(pergunta), e o vetor final por
        n é a média dessas 5 diferenças, por pergunta.
    question_ids: array alinhado, usado para o cluster bootstrap
    """
    rng = np.random.default_rng(seed)
    n_grid_desc = [1488, 1000, 500, 250, 100, 50, 25, 10]
    n_questions = len(question_ids)
    boot_n_stars = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_questions, size=n_questions)  # cluster por pergunta
        # aplica o MESMO idx a todos os n (preserva a correlação entre pontos
        # da curva -- crucial, ver secao 5)
        rejections = {}
        for n in n_grid_desc:
            resampled = diffs_by_n[n][idx]
            # teste de sinais exato sobre a amostra reamostrada, alpha local
            # do Holm fechado calculado uma vez sobre os dados originais
            # (o boot reamostra o VALOR do teste, não o alpha, que fica fixo)
            rejections[n] = signed_rank_exact_reject(resampled, alpha_local[n])
        n_star = _first_break_from_bottom(rejections, n_grid_desc)
        boot_n_stars.append(n_star)
    return boot_n_stars  # relatar como distribuicao empirica sobre a grade discreta
```

**Como reportar:** não um IC contínuo (a grade é discreta e desigualmente
espaçada — um IC "[80, 320]" seria falsa precisão). Reportar a **distribuição
empírica de `n*` sobre os 9 valores possíveis da grade** (incluindo "nenhum" e
"1488 é o próprio n\*"), como tabela ou histograma categórico: por exemplo
"`n* = 250` em 61% das réplicas bootstrap, `n* = 100` em 22%, `n* = 500` em
9%, sem n\* detectável em 8%". Isso é honesto sobre a granularidade da grade e
não inventa uma escala contínua que os dados não têm.

A incerteza de treino (fonte 2) é reportada **separadamente e de forma
descritiva**: para o `n*` pontual observado (não bootstrapado), mostrar as 5
diferenças seed-específicas naquele `n` e orçamento, com mín/máx/amplitude —
nunca com um IC calculado sobre 5 pontos.

---

## 4. Bootstrap: agrupamento e entrada das seeds — concreto

**Unidade de reamostragem: a pergunta do split `test`** (3.689 unidades),
nunca o parágrafo, seguindo D2 (o custo de anotação e a unidade de rótulo do
item 11 são ambos por pergunta) e a prática já auditada como correta no
`replicate_tie.py` do item 2.

**Entrada das 5 seeds — decisão, com alternativa descartada e por quê:**

- **Escolhida: média por pergunta antes do bootstrap.** Para cada
  `(braço com n>0, n, orçamento, pergunta)`, calcular a média das 5 recalls
  seed-específicas **antes** de formar a diferença pareada contra o braço de
  referência. O bootstrap então reamostra perguntas sobre esse vetor já
  médio. Isto responde à pergunta do enunciado diretamente: **as seeds não
  entram no bootstrap como uma segunda camada de reamostragem** — elas
  entram como uma média fixa, e a variabilidade de treino (fonte 2 da §3.2)
  é reportada à parte, descritivamente.
- **Alternativa descartada: bootstrap aninhado (reamostrar seeds e perguntas
  juntas, ou um modelo misto com efeito aleatório de seed).** Rejeitada por
  dois motivos concretos: (i) com apenas 5 seeds, qualquer reamostragem sobre
  seeds tem no máximo `C(5+5-1,5) = 126` configurações distintas, um suporte
  grosseiro demais para um bootstrap de 10.000 réplicas ter sentido nessa
  dimensão — o mesmo problema, em miniatura, que o item 2 já documentou para
  3 pares discordantes; (ii) um modelo misto exigiria assumir uma forma
  distribucional para o efeito de seed (tipicamente normal), o que é uma
  suposição paramétrica que este projeto não precisa fazer e que a filosofia
  dos itens 2 e 6 (tudo não-paramétrico, tudo exato onde possível) não usa em
  nenhum outro lugar.

**Justificativa de que a média por pergunta não esconde nada:** a pergunta
"o modelo supervisionado supera o top-k" é sobre o **procedimento de
treinar-com-n-rótulos**, não sobre uma seed específica — a própria D3 declara
as 5 seeds como réplicas do mesmo procedimento, não como 5 hipóteses
distintas. Médiar antes é a leitura correta de "a curva reporta média e
dispersão sobre as amostras" (pré-registro, §2.1).

`B = 10.000`, seed do gerador de bootstrap `20260919` (mesma convenção do item
6), percentil por padrão; usar BCa apenas como checagem de robustez em células
com contagem de discordantes entre 30 e 100 (zona intermediária, análoga à
tabela de comparação do parecer do item 2 §2), nunca como primária.

---

## 5. O que o aninhamento (D2) faz com a dispersão entre seeds — e o que fazer a respeito

D2 é explícito: para uma mesma seed, a amostra de treino de `n=25` **contém**
a de `n=10`. Isso tem duas consequências estatísticas que o plano precisa
declarar, não descobrir depois de ver a curva:

1. **Os pontos da curva, para uma mesma seed, são estatisticamente
   dependentes entre si** (correlação positiva entre `n` vizinhos, porque
   ~40-90% dos dados de treino são compartilhados). Isso **não invalida**
   nenhum teste da §2, porque cada teste compara um `n` fixo contra o topk
   (que não tem seed) e usa perguntas de teste como unidade — a dependência
   entre `n` vizinhos afeta a **curva como objeto visual**, não os testes
   individuais.
2. **A dispersão entre as 5 seeds, em um `n` grande, é uma SUBESTIMATIVA da
   variância que 5 sorteios verdadeiramente independentes produziriam.**
   Como as 5 amostras de `n=1000` compartilham a mesma base de permutação por
   seed desde `n=10`, elas não são 5 sorteios independentes de 1000 perguntas
   do pool de 1488 — são 5 prefixos de 5 permutações completas. Isso reduz a
   variância seed-a-seed aparente principalmente em `n` grande (perto de
   1488, onde os prefixos se aproximam do treino inteiro e toda seed começa a
   convergir para o mesmo modelo), pouco em `n` pequeno.

**Regra a seguir:** a dispersão entre seeds nunca é usada como estimativa de
"o que aconteceria com mais sorteios independentes" — é reportada e rotulada
explicitamente como "dispersão entre 5 réplicas aninhadas do mesmo fluxo de
anotação" (linguagem do próprio D2), nunca como erro padrão em nenhum sentido
frequentista. A incerteza que sustenta teste e IC (§2, §4) vem inteiramente do
bootstrap sobre perguntas de teste, que é independente do aninhamento do
treino. **Isso deve constar como nota de rodapé em toda figura que mostrar as
5 seeds sobrepostas** (§8): "dispersão entre seeds aninhadas (D2); não
interpretar como erro padrão amostral."

---

## 6. P4 é equivalência/não-inferioridade disfarçada — TOST por braço, sem correção (IUT)

P4 diz "**nenhum** braço chega a menos de 0,10 do teto" — uma afirmação
universal (∀ braço), o oposto lógico de P2/P3/P5 (∃). Testar isso como "aceitar
a nula de que o gap é grande" (a armadilha clássica) inverteria o ônus da
prova: um experimento mal-desenhado ou pouco potente "confirmaria" P4 por
simples falta de poder — exatamente o erro que o parecer do item 2 já
diagnosticou (empate por falta de poder em n=1000, §7).

**Tratamento correto: teste de não-inferioridade unilateral (metade de um
TOST) por braço, com a margem de 0,10 pré-registrada.**

Para cada braço `b ∈ {topk, fuzzy_20rules, logistic_1488, gbm_1488}`, em 512
tokens:

- `gap_b = recall(oracle_ceiling) - recall(b)` (pareado por pergunta, mesmo
  bootstrap agrupado por pergunta da §4).
- `H0_b`: `gap_b >= 0,10` (o braço é inferior demais — a leitura ruim).
- `H1_b`: `gap_b < 0,10` (não-inferior — a leitura que P4 reivindica).
- Teste: **limite superior do IC bootstrap unilateral a 95% de `gap_b`**. Se
  esse limite superior for **< 0,10**, rejeita-se `H0_b` e o braço passa no
  critério de P4. Isto é algebricamente um TOST de um lado só (o lado que
  importa aqui é só "não pior que", não "não melhor que" — P4 não afirma nada
  sobre o braço ser bom demais).

**Por que os 4 testes NÃO recebem Holm:** P4 é uma conjunção (∀), e para
afirmações do tipo "TODOS os k componentes satisfazem a condição", a teoria de
**testes de interseção-união** (Berger, 1982; Berger & Hsu, 1996 — o mesmo
fundamento formal do TOST de equivalência) mostra que rodar cada teste
componente ao nível nominal `α` (aqui 0,05, **sem dividir por 4**) já controla
a taxa de erro tipo I da afirmação conjunta em `α`, não em `4α`. Isto é porque
"declarar P4 verdadeira quando é falsa" exige que **todos os 4** testes
individuais errem simultaneamente na mesma direção — um evento mais raro que
qualquer erro individual, ao contrário de uma afirmação existencial (∃), onde
mais testes = mais chances de um falso positivo, e por isso Holm é necessário
lá. Aplicar Holm aqui seria **superconservador**, não neutro: puniria P4 duas
vezes pela mesma razão errada. **P4 é confirmada apenas se os 4 testes de
não-inferioridade, cada um a α=0,05 sem correção, rejeitarem `H0_b`.** Se
qualquer um dos 4 falhar, P4 é refutada para aquele braço e a conclusão
registrada é "P4 não se sustentou para X em 512", não "P4 falhou totalmente" —
granularidade por braço é informação, não deve ser escondida atrás de um
veredito binário.

---

## 7. A banda de ±0,02 (usada em P3): recalibrada para este desenho — cálculo feito, não citado

O parecer do item 2 já apontou que a banda de ±0,02 do item 2 ficava **acima**
do MDE em n=7405 (~0,005–0,006) e **abaixo** do MDE em n=1000 (~0,015),
criando a situação incômoda de "efeito resolvido e ao mesmo tempo dentro da
banda de equivalência". O item 11 usa 0,02 num papel diferente: não como banda
de *equivalência*, mas como **margem de superioridade mínima relevante** em
P3 (§1.2). A pergunta pedida é se ela se sustenta com n=3.689 (o `test`, não
o `dev` do item 2).

### 7.1 MDE recalculado, com o suporte discreto correto

Usando a mesma aproximação do parecer do item 2 (a variância da diferença
pareada é dominada pela fração de pares discordantes; com `gold_chunks=2`,
diferenças não-nulas concentram-se em ±0,5, então
`Var(diff) ≈ p_discordância × 0,25`), calculado com `n_test = 3.689` e a
correção de Holm da família de P3 (m=6, pior caso Bonferroni — Holm real é
levemente menos conservador, então este número é um **limite superior**
honesto do MDE, no mesmo espírito do parecer do item 2):

| orçamento | taxa de discordância (proxy, item 2/dev) | MDE, α=0,05 sem correção | **MDE, α=0,0083 (Holm m=6, pior caso)** |
|---|---|---|---|
| 256 | ~10,2% | 0,0074 | **0,0091** |
| 512 | ~10,6% | 0,0075 | **0,0093** |
| 1024 | ~10,2% | 0,0074 | **0,0091** |
| 2048 (fora da família) | ~0,3% | 0,0013 | 0,0016 |

*(script: ver §9; a taxa de discordância é um **proxy** — vem da comparação
top-k vs. fuzzy do item 2 sobre o dev, não do item 11, que ainda não tem
dados. É usada aqui só para dimensionar a ordem de grandeza, exatamente como
o próprio pré-registro fez na tabela da §1 com 500 perguntas do dev antes de
existir qualquer corrida.)*

**Leitura:** com `n_test = 3.689` e a família de 6 comparações de P3, o
desenho resolve efeitos a partir de **~0,009–0,010 ponto de recall**. A banda
de 0,02 de P3 fica **confortavelmente acima do MDE** — o oposto do problema
que o item 2 documentou. Isso é uma boa notícia estrutural: se P3 se
confirmar (IC exclui 0,02), não é porque o desenho está "afiado demais" e
resolve um efeito menor que o que qualquer prática consideraria relevante — a
banda continua sendo maior que o menor efeito detectável, então uma rejeição
tem folga de verdade.

### 7.2 O que continua não resolvido, e tem de ser registrado ANTES da corrida

A calibração de *poder* está adequada. A calibração de *significado prático*
continua sem âncora — o mesmo defeito apontado no item 2: **não há, em
nenhum documento deste projeto, um argumento de quanto 0,02 ponto de recall
de gold custa em desfecho real (EM/F1 de resposta)**. O item 11 herda essa
lacuna sem resolvê-la, porque resolvê-la exigiria medir o desfecho real, que
está fora do escopo (§0, "nenhuma chamada de LLM"). **Isto não invalida P3
como previsão falsificável — ela é falsificável e o MDE mostra que é
resolúvel — mas invalida qualquer leitura de "0,02 é o limiar em que um
praticante trocaria de seletor".** Isso deve ser escrito no relatório final
como limitação conhecida, não descoberto na revisão do paper.

**Defeito de desenho a registrar (não uma mudança a fazer agora):** a mesma
banda de 0,02 aparece em dois papéis distintos no projeto — equivalência no
item 2, superioridade mínima em P3 do item 11 — sem que nenhum dos dois
pré-registros declare por que o mesmo número serve aos dois papéis. Isso é
uma coincidência de conveniência, não uma decisão justificada, e deveria ter
sido um número novo, derivado de novo. Como o pré-registro do item 11 é
intocável, a recomendação é **registrar esta observação no relatório final do
item 11**, não editar o documento.

---

## 8. Gráficos e tabelas para o ICAART

Toda figura em qualidade de publicação (fonte legível em coluna única IEEE,
sem título embutido — a legenda vai na caption do LaTeX —, paleta
colorblind-safe, exportação em PDF vetorial + PNG de conferência, mesma escala
de eixo Y entre painéis, boxplot/faixa de IC nunca barra+erro sozinha).

### 8.1 A figura que responde P3 de relance

**Figura 1 — curva de eficiência de dado, 3 painéis (256/512/1024), uma por
orçamento.** Eixo X: `n` em escala log (10 a 1488). Eixo Y: recall médio de
parágrafos gold. Por painel: linha para `logistic_n` e `gbm_n` (média sobre 5
seeds + faixa da dispersão entre seeds, rotulada conforme §5), duas linhas
horizontais tracejadas para `topk_relevance` e `fuzzy_20rules` (não dependem
de `n`), uma linha horizontal pontilhada para `oracle_ceiling` (rotulada TETO,
nunca "método"). Uma faixa sombreada horizontal de `topk + 0,02` marca o
limiar de P3 visualmente. Em `n=1488`, marcador destacado com o IC bootstrap
unilateral corrigido (§1.2) como barra de erro — **é o ponto que decide P3, e
a figura o torna imediatamente localizável.**
→ artefato: `artifacts/data_efficiency/fig_curva_eficiencia.pdf/.png`

### 8.2 Demais figuras/tabelas

- **Figura 2 — localização de n\*.** Um painel por orçamento (mas o
  pré-registro só declara P2 para 512 — os outros dois entram como
  exploratório, rotulados como tal): eixo X = grade discreta de `n`, eixo Y =
  indicador binário de rejeição fechada (§3.1), com a distribuição bootstrap
  de `n*` (§3.2) como histograma categórico anexo.
  → `artifacts/data_efficiency/fig_n_estrela.pdf/.png`
- **Figura 3 — gap ao teto (P4).** Gráfico de barras horizontais em 512
  tokens, uma barra por braço, mostrando `gap_b` com IC bootstrap unilateral
  superior (§6), e uma linha vertical em 0,10 marcando a margem de
  não-inferioridade.
  → `artifacts/data_efficiency/fig_gap_oraculo.pdf/.png`
- **Figura 4 — GBM vs. logística (P5).** Forest plot da diferença pareada
  `gbm_1488 - logistic_1488` nos 3 orçamentos, IC bootstrap no nível
  corrigido por Holm(m=3), linha vertical em 0.
  → `artifacts/data_efficiency/fig_gbm_vs_logistica.pdf/.png`
- **Tabela 1 — resultado completo.** Uma linha por `(braço, n, orçamento)`:
  recall médio, IC (nível corrigido pela família relevante daquela célula, ou
  "não corrigido / descritivo" quando a célula não pertence a nenhuma
  família — ex.: `n` intermediários que não são 1488 nem os pontos exigidos
  por P2), n de pares discordantes, sinalizado "insuficiente" quando <30
  (§1.3).
  → `artifacts/data_efficiency/table_resultado_completo.csv`
- **Tabela 2 — sumário das previsões.** Uma linha por P2/P3/P4/P5, com
  veredito (confirmada/refutada/indeterminada — nunca "quase"), estatística,
  p-valor corrigido, effect size com IC, e o artefato-fonte.
  → é o conteúdo estruturado de `artifacts/data_efficiency/summary.json`,
  renderizado em tabela para o paper.

---

## 9. Script de dimensionamento (o único código executado neste plano)

Único script rodado para produzir a §7 — leve, sem tocar em nenhum modelo:

```python
# scratchpad/mde_item11.py
import math
from scipy.stats import norm

def mde(discord_rate, n, alpha, power=0.8):
    var = discord_rate * 0.25  # Var(diff) ~= p_discordancia * 0.25, ver item2 SS7
    se = math.sqrt(var / n)
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return se, (z_a + z_b) * se

N_TEST = 3689
RATES_PROXY = {256: 0.1018, 512: 0.1064, 1024: 0.1020, 2048: 0.0033}  # item2/dev, proxy

for m, label in [(1, "sem correcao"), (6, "P3 (m=6)"), (3, "P5 (m=3)"), (8, "P2 (m=8, pior caso)")]:
    alpha_eff = 0.05 / m
    print(f"\n{label}: alpha_efetivo Bonferroni pior caso = {alpha_eff:.5f}")
    for budget, rate in RATES_PROXY.items():
        se, m_ = mde(rate, N_TEST, alpha_eff)
        print(f"  orcamento {budget}: SE={se:.5f} MDE(poder80%)={m_:.4f}")
```

Saída reproduzida na tabela da §7.1. **Reexecutar este mesmo script quando o
censo real de `gold_chunks` e a taxa real de discordância do item 11 (que só
existirá após a corrida) estiverem disponíveis**, substituindo `RATES_PROXY`
pelos valores observados — a tabela da §7.1 é um limite de planejamento, não
o número final a citar no paper. O número final a citar no paper é o MDE
recomputado sobre os dados reais do item 11, reportado ao lado do resultado,
não como substituto dele.

---

## 10. Checklist de artefatos exigidos, e o que cada um prova

| artefato | prova o quê |
|---|---|
| `artifacts/data_efficiency/curve.csv` | dado bruto, uma linha por (braço, n, seed, orçamento, pergunta) — já exigido pelo pré-registro |
| `artifacts/data_efficiency/summary.json` | vereditos de P2–P5, IC no nível corrigido de cada família, `n*` como distribuição categórica |
| `artifacts/data_efficiency/oracle_ceiling.json` | teto, nunca método |
| `artifacts/data_efficiency/manifest.json` | commit no início, seeds, SHA-256, **e agora**: `gold_chunks_census` (§0), taxa de discordância real por célula, células marcadas "insuficiente" (§1.3) |
| `scratchpad/mde_item11.py` + saída | o cálculo da §7, reprodutível, a ser rerodado com dados reais |

---

## 11. O que este plano exige do relatório final, se P3 falhar

Resultado negativo se arquiva como resultado. Se P3 for refutada (nenhuma das
6 células rejeita o limiar de 0,02), o relatório final registra: (i) a tabela
completa das 6 células com IC, mesmo todas contendo 0,02 ou abaixo; (ii) que o
MDE da §7.1 (~0,009–0,010) mostra que o desenho tinha poder para detectar um
efeito bem menor que 0,02 — então a falha de P3 **não** pode ser atribuída a
falta de poder, ao contrário do que aconteceu no item 2 em n=1000; (iii) a
leitura do próprio pré-registro (§4): "as features são o gargalo, e nenhuma
máquina de regras resolve". Este plano não recomenda nenhuma ação além de
registrar isso — a decisão de escopo é do Eduardo e do Juliano, como o
pré-registro já determina.
