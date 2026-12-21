# Pré-registro — Item 7: o RGB e a única `reliability` que não é oráculo

**Datado e congelado em 2026-09-19, ANTES de escrever uma linha do adaptador e
ANTES de qualquer medição.**
Escrito por: sessão maestro-experimento (Claude Code), sob autorização explícita
do Eduardo de "fazer o recomendado" nas pendências travadas.

Métrica: **recall de parágrafos gold**. Não é acurácia de tarefa. Nenhuma
afirmação deste documento autoriza falar em EM, F1 de resposta ou desempenho
ponta a ponta.

⚠️ **As decisões abaixo são recomendações de agente, tomadas por delegação, e
são reversíveis.** Cada uma traz o raciocínio explícito para que o Eduardo e o
Juliano possam derrubá-la. Uma delas (§6) eu **recuso tomar** e digo por quê.

---

## 1. Por que este item é o caminho crítico

O item 3 mediu que, no HotpotQA, **16 das 20 regras nunca disparam** porque
`reliability` e `recency` são constantes declaradas em 0,5, que cai no pico
exato de `medium` e fora de `low` e `high`. O controlador opera com **4 regras e
1 entrada efetiva**.

A previsão simétrica — **as 16 regras revivem onde `reliability` tem fonte
real** — nunca foi testada. O RGB é o único dataset do P1 onde ela pode ser
testada. **Se ela falhar, o problema não é o dataset: é a base de regras.**

## 2. 🔴 O problema que quase invalidou o item inteiro

Esquema real verificado em `chen700564/RGB`, branch `master`:

| arquivo | campos | tamanho |
|---|---|---|
| `en.json` | `positive`, `negative` | 10,8 MB |
| `en_int.json` | `positive` (lista de listas), `negative` | 5,1 MB |
| `en_fact.json` | `positive`, **`positive_wrong`**, `negative`, `fakeanswer` | 241 KB |

`positive` é a evidência correta — ou seja, **é o gold**. `positive_wrong` é o
contrafactual. `negative` é ruído.

> **Preencher `reliability` com essa anotação faz dela uma feature que prediz o
> gold perfeitamente.** O seletor leria o gabarito pela entrada, o recall iria a
> 1,0 e o número não significaria nada. É o oposto do que a §44.3 exige.

Isto não é um detalhe de implementação: é a diferença entre um experimento e um
artefato sem valor.

## 3. Decisão 1 — `reliability` no teste é PREDIÇÃO, nunca anotação

**Recomendado e adotado.** A anotação bruta do RGB vive **apenas do lado de
avaliação**, em `QuestionRecord`, exatamente como `gold_chunk_ids`. O
`CandidateChunk` não a recebe, e o `PoolContext` continua sem campo para ela.

O valor de `reliability` que o seletor lê vem de um **classificador calibrado
treinado somente no split de treino**, entregue por `extras` — o mesmo mecanismo
já construído e testado para o `dense_score` (feature 7), inclusive a regra de
**não existir fallback**: sem `extras["reliability"]` a feature levanta.

Por que isto é o certo e não um contorno:

- é o que o handoff §8.2 já exigia por escrito ("calibração só com treino");
- mantém a estrutura de isolamento que a auditoria cross-file aprovou;
- e torna o resultado **falsificável na direção certa**: se o classificador for
  ruim, `reliability` fica quase constante e as 16 regras continuam mortas — o
  que é um achado sobre a *viabilidade* da feature, não um truque.

🔴 **Consequência que tem de ser dita no paper:** o braço fuzzy passa a consumir
supervisão que o top-k não consome. A comparação deixa de ser "mesma informação,
regras diferentes". O **controle obrigatório** é comparar contra um baseline que
receba o mesmo `reliability` predito.

## 4. Decisão 2 — orçamento de supervisão: **500 perguntas de treino**

**Recomendado e adotado**, com o raciocínio na frente para poder ser derrubado:

- O RGB inteiro em inglês tem ~1.200 perguntas por arquivo. 500 é grande o
  bastante para um classificador binário de texto e **pequeno o bastante para
  ser um custo honesto de declarar** num paper.
- A §44.3 exige contar rótulos de calibração no orçamento de supervisão. 500 é
  um número redondo e defensável; 5.000 tornaria o braço fuzzy um método
  supervisionado disfarçado.
- Os splits congelados do item 9 já garantem que esses 500 **nunca** aparecem no
  teste, e o manifesto hasheado prova isso.

⚠️ Este número é **arbitrário dentro de uma faixa razoável**. Se o Eduardo
preferir 200 ou 1.000, troca-se — mas **antes de medir**, com novo registro
datado. Trocá-lo depois de ver o resultado seria HARKing.

## 5. Decisão 3 — `en_fact.json` é o experimento principal

**Recomendado e adotado**, apesar de ser o menor arquivo (241 KB contra 10,8 MB).

O critério não é tamanho, é **se o eixo existe**:

- `en_fact.json` é o **único** que tem `positive_wrong` — documento plausível,
  tópico certo, **conteúdo factualmente errado**. É exatamente o caso em que
  `relevance` alta e `reliability` baixa se separam, que é a célula que as
  regras R07, R16 e R17 existem para tratar e que **nunca disparou** no HotpotQA.
- `en.json` só opõe sinal a ruído. Ruído tende a ter relevância baixa, então
  `relevance` sozinha já o resolve — é o cenário onde o fuzzy degenera para
  top-k, que é precisamente o que o item 2 já mediu e o que não precisa ser
  remedido.

`en.json` entra como **condição secundária declarada**, para mostrar que o
efeito aparece onde o eixo existe e some onde não existe. Essa dupla é mais forte
que qualquer um dos dois sozinho.

## 6. ⛔ Decisão que eu NÃO tomo, mesmo autorizado: a licença

O repositório do RGB reporta **`NOASSERTION`** — sem licença declarada. Isso não
é uma questão técnica e eu não tenho como resolvê-la corretamente.

**O que eu faço, que é o caminho seguro e não precisa da sua decisão:**

- **nenhum byte do RGB é versionado.** Os dados ficam em `data/raw/`, que já está
  no `.gitignore`, e o repositório carrega apenas o **script que baixa** e o
  hash do que foi baixado;
- o paper **cita** Chen et al., AAAI 2024, que é uso normal e não redistribuição;
- os artefatos derivados versionados são **features e métricas agregadas**,
  nunca o texto dos documentos.

**O que continua com você:** se em algum momento o harness for publicado com
dados embutidos, ou se um revisor pedir o corpus junto, aí é decisão sua e do
Juliano — possivelmente escrevendo para os autores. **Registrado como risco em
aberto, não como resolvido.**

## 7. Previsões falsificáveis

Medidas sobre o split de **teste** congelado do RGB, orçamentos 256/512/1024.

- **P1.** Com `reliability` predita e variável, **mais de 4 das 20 regras
  disparam** no `en_fact`. Esta é a previsão simétrica do item 3 e é a razão de
  o item existir. **Se falhar, o problema é a base de regras, e o paper tem de
  dizer isso.**
- **P2.** A amplitude do score na faixa de alta relevância deixa de ser **0,0**
  (o valor medido no HotpotQA, onde todo candidato relevante recebia 0,71
  idêntico). Qualquer valor acima de 0,05 confirma.
- **P3.** No `en_fact`, o seletor fuzzy **supera** o top-k por relevância em pelo
  menos um orçamento, com IC que exclui zero sob a mesma correção de
  multiplicidade aplicada ao teste. É a primeira vez no projeto que se prevê
  vitória, e é arriscada de propósito.
- **P4.** No `en.json` (só ruído) **não há diferença** relevante entre fuzzy e
  top-k. Se houvesse, o efeito de P3 não seria de proveniência.
- **P5.** 🔴 **Anti-oráculo, a previsão que protege o experimento.** Um seletor
  que leia a `reliability` **verdadeira** (a anotação, não a predição) alcança
  recall próximo de 1,0. Isso é medido de propósito, **reportado como teto**, e
  é a prova de que a versão predita não está vazando: se a predita chegar perto
  do teto, há vazamento e o item é invalidado.
- **P6.** O classificador de `reliability` treinado em 500 perguntas atinge AUC
  acima de 0,65 no teste. Abaixo disso a feature é ruído e P1 não tem chance —
  e nesse caso o resultado honesto é "o eixo existe no dado mas não é aprendível
  com este orçamento de supervisão".

## 8. Regra de decisão, escrita antes

- **P5 é eliminatória e vem primeiro.** Se a `reliability` predita chegar a menos
  de 0,05 de recall do teto do oráculo, **suspeita-se de vazamento** e nada mais
  é reportado até a causa ser encontrada.
- **P1 e P2 são o resultado principal**, e são sobre o MECANISMO, não sobre
  vencer. Elas se sustentam mesmo que P3 falhe.
- **P3 falhar é resultado publicável**, e o texto já está escrito: *"o eixo de
  proveniência ativa a base de regras (P1, P2) mas não se converte em vantagem
  de recall (P3)"*. Resultado negativo também se arquiva.
- Multiplicidade: família `{P3}` × `{256, 512, 1024}`, Holm, e o **IC reportado
  com a mesma correção do teste** — o defeito que o parecer estatístico apontou
  no pré-registro do item 2 não se repete. Bootstrap agrupado por pergunta,
  B = 10.000, seed 20260919.

## 9. O que este pré-registro NÃO autoriza

- **Não autoriza `reliability` vinda da anotação em qualquer coisa que não seja
  o teto-oráculo de P5**, que é declarado como teto e nunca como método.
- **Não autoriza escrever base de regras nova.** As 20 regras continuam sendo as
  aprovadas, e `rule_base_for` continua levantando para qualquer outro conjunto.
  Se o RGB pedir regras diferentes, **isso é decisão do Eduardo e do Juliano**.
- **Não autoriza versionar dados do RGB** (§6).
- **Não autoriza chamada de LLM.** O item 7 é sobre recall de seleção.
