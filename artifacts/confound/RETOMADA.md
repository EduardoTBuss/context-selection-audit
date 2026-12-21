# Grid do item 6 — corrida PARCIAL, interrompida de propósito

**Estado em 2026-09-19 20:25.** Interrompida pelo Eduardo para liberar CPU e
memória para a sessão do item 11. **Não é falha.**

| série | estado |
|---|---|
| `reference_arms.csv` | ✅ completa (topk + fuzzy_20rules) |
| `series_a_rule_count.csv` | ✅ **completa, 102/102 células** |
| `series_b_feature_set.csv` | 🟡 **parcial, 135/268 células** |

## Retomar

O checkpoint é por célula e foi verificado íntegro (540.000 linhas legíveis).
O mesmo comando retoma na célula 136 e **não regera nenhuma das 135**:

```
python scripts/run_confound_grid.py --limit 1000 --dense require --out artifacts/confound
```

Faltam ~133 células a ~19 s cada ≈ **45 min**.

## 🔴 Não existe manifesto ainda

`manifest.json`, `feature_correlations.json`, `answer_type_census.json` e
`escalation_ledger.json` são escritos **no fim** da corrida. Enquanto não
existirem, **nenhum número desta pasta deve ser citado como resultado** — não há
hash, não há proveniência, não há diagnóstico de feature.

## O que JÁ pode ser citado

A **série A** está completa e é auto-suficiente: ela roda só sobre `CORE5`, e o
resultado dela (variar a base de 9 para 20 regras dá dois valores de recall em
256/512 e um só em 1024/2048) não depende de nada da série B. Os braços de
referência também. Ainda assim, **falta o manifesto**, então ao citar a série A
registre que a proveniência vem do commit desta corrida e regenere o manifesto
quando a série B fechar.
