# Pré-registro — Item 2: replicação do empate fuzzy vs. top-k com n ≥ 1000

**Datado e congelado em 2026-09-19, ANTES de qualquer execução com n > 50.**
Escrito por: sessão maestro-experimento (Claude Code), a pedido de Eduardo.
Nada abaixo pode ser reescrito depois de olhar o resultado. Para mudar: riscar e datar.

## 1. O que já se observou (e que NÃO conta como confirmação)

Seção 2 do `docs/handoff_2026-09-19.md`, n = 50 perguntas do dev do HotpotQA,
recall médio de parágrafos gold:

| Orçamento | top-k | fuzzy 20 regras | diferença |
|---|---|---|---|
| 256 | 0,650 | 0,660 | +0,010 |
| 512 | 0,780 | 0,780 | 0,000 |
| 1024 | 0,920 | 0,960 | +0,040 |
| 2048 | 0,980 | 0,980 | 0,000 |

n = 50 é pequeno demais para distinguir empate de efeito pequeno. Este
pré-registro existe para que o resultado com n ≥ 1000 seja **medido**, não escolhido.

## 2. Hipótese

**H0 (a que se espera não rejeitar):** no HotpotQA, a diferença pareada de recall
de gold entre o seletor fuzzy de 20 regras e o baseline top-k por relevância é
nula nos orçamentos que apertam (256, 512, 1024).

**Racional declarado:** no HotpotQA `reliability` e `recency` são constantes
declaradas (§38.2), restando 3 das 5 entradas do controlador. A previsão é que o
fuzzy degenere para um top-k com passos extras. **Isto é previsão, não achado** —
o item 3 vai testá-la por ablação, e ela pode ser falsa.

## 3. Desenho

- **Dataset:** HotpotQA distractor, split `validation`, granularidade parágrafo.
- **n:** ≥ 1000 perguntas, tomadas em ordem determinística do split (sem seleção).
- **Orçamentos:** 256, 512, 1024 (apertam) e 2048 (controle de orçamento frouxo,
  só 10% das perguntas o excedem em n=50).
- **Métrica primária:** recall de parágrafos gold, por pergunta.
  🔴 **Recall de gold NÃO é acurácia de tarefa.** Um seletor pode guardar toda a
  evidência e o modelo ainda errar. Nada aqui pode ser reportado como acurácia.
- **Unidade de análise:** a pergunta. Comparação **pareada** (mesma pergunta, mesmo
  pool, mesmo orçamento, dois seletores), nunca médias independentes (§39.3).
- **Estatística:** bootstrap **agrupado por pergunta** (reamostragem de perguntas
  inteiras com reposição), B = 10.000, seed fixa, IC de 95% percentil **sobre a
  diferença pareada**. Mais Wilcoxon signed-rank pareado, com correção de Holm
  sobre a família dos 4 orçamentos.
- **Tamanho de efeito:** a diferença pareada média de recall, em pontos de recall,
  com IC — esta é a grandeza primária. O `dz` de Cohen sobre as diferenças pareadas
  entra como secundário, e não substitui a diferença bruta.

## 4. Regra de decisão, fixada antes de ver o resultado

Por orçamento:

- **O empate sobrevive** se o IC 95% da diferença pareada **contiver 0** E estiver
  inteiramente dentro da banda de equivalência prática de **±0,02 pontos de recall**.
- **O empate NÃO sobrevive** se o IC 95% **excluir 0**.
- **Indeterminado** se o IC contiver 0 mas transbordar a banda de ±0,02 — n
  insuficiente para decidir, e é isso que se reporta, não "empatou".

⚠️ A banda de ±0,02 é **decisão desta sessão**, não do Eduardo nem do Juliano;
foi escolhida antes de ver os dados e está registrada aqui para ser auditável e
contestável. Se o Eduardo preferir outra banda, ela tem de ser trocada **antes**
de olhar o resultado, e a troca datada.

## 5. O que este item NÃO decide

- Não decide se o fuzzy serve. O HotpotQA é a condição em que 2 dos 5 sinais não
  existem; a §6 do handoff já moveu o experimento principal para o eixo de
  dimensionalidade, e o RGB é quem traz `reliability` real.
- Não identifica efeito especificamente fuzzy. Top-k usa 1 feature e o fuzzy usa
  5 (das quais 2 constantes): a comparação não separa "fuzzy" de "mais features"
  (§44.3). Esse controle é o item 6.
- Não produz nenhum resultado end-to-end: nenhuma chamada de LLM está envolvida.

## 6. Artefatos exigidos

Toda afirmação numérica do relatório tem de apontar para um destes arquivos:

- `artifacts/replication/tie_per_question.csv` — dados brutos, uma linha por
  (pergunta × orçamento × seletor), preservados para o item 3 e para o stats-analyst.
- `artifacts/replication/tie_summary.json` — agregados, IC, Wilcoxon, Holm.
- `artifacts/replication/manifest.json` — commit, comando, ambiente, tokenizador,
  n consumido, n descartado e por quê.
