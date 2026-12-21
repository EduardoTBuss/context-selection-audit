# Item 6 · controles de confundimento

No prefixo de HotpotQA, incluir a única modificadora viva alterou o recall de poucas perguntas. Todos os sorteios com o mesmo estado de R15 deram o mesmo recall pergunta a pergunta. O agregador sem regras com todas as features superou a média de top-k em 512 e 1024 tokens nas quatro polaridades. A previsão desfavorável a esse agregador falhou nesses orçamentos.

## Vereditos do pré-registro

|Previsão|Critério e veredito observado|Evidência em results_item6.json|
|---|---|---|
|P1|Confirmada no prefixo em 256, 512 e 1024. Diferenças absolutas dos extremos de 0,0015, 0,0005 e 0,0000, todas estritamente abaixo de 0,005. As leituras por amplitude concordam.|p1, family|
|P2|Confirmada como identidade nos dados observados. Zero discordâncias de recall entre células do mesmo estado de R15 em cada orçamento. Os dois perfis de recall coincidem em 1024 e no controle 2048.|p2|
|P3|Atendida descritivamente. Há quedas ao acrescentar um sinal de direção desconhecida, mantendo os sinais anteriores. Há trajetórias com subidas e descidas.|p3.by_budget, p3.transitions|
|P4|Admissão literal atendida. Spearman 0.02849 < 0,7. A saturação limita a interpretação.|diagnostics.rho_p4, diagnostics.connectivity_threshold_sweep|
|P5|Admissão literal atendida. Spearman 0.54199 < 0,9. Isso não mede ganho incremental.|diagnostics.rho_p5|
|P6|601/1000 desconhecidas (60,1%). Ultrapassa 25% e 50%. Reportar answer_type_match como degenerada no HotpotQA, com valor 0,5 em todo o pool dessas perguntas.|diagnostics.answer_type_census|
|P7|Refutada como previsão descritiva conjunta. Atendida em 256, contrariada em 512 e 1024 em todas as polaridades. O controle 2048 também favorece o agregador em média.|p7|

## Integridade e proveniência

Os SHA-256 dos 12 artefatos coincidem byte a byte com artifacts/confound/manifest.json. O programa verifica os hashes antes de abrir os CSVs. O manifesto identifica HotpotQA distractor, validation, 1000 perguntas, zero descartes. Cada célula contém exatamente as mesmas 1000 perguntas na mesma ordem e quatro orçamentos por pergunta. O teste percorreu toda chave ordenada (célula, pergunta, orçamento), os campos numéricos e cada indicador in_family.

|Arquivo|Células previstas/observadas|Linhas|Chaves duplicadas|Valores ausentes|Erros in_family|
|---|---:|---:|---:|---:|---:|
|reference_arms.csv|2/2|8000|0|0|0|
|series_a_rule_count.csv|102/102|408000|0|0|0|
|series_b_feature_set.csv|268/268|1072000|0|0|0|

A:k11:d00 e REF:fuzzy_20rules coincidem nas 4000 linhas, incluindo recall, tokens selecionados, número selecionado, chaves e flag de família. Não há célula B singleton relevance, portanto não existe par para comparar com REF:topk_relevance (diferença indeterminada). As primeiras features, na sequência das dez ordens, foram position, recency, answer_type_match, recency, question_coverage, token_cost, recency, question_coverage, answer_type_match, redundancy.

O mapa de cada uma das 268 células está em provenance.cell_map, na ordem efetiva do CSV. Células 1–135 são de 68002cb, 136–166 de da09939, 167–258 de 7126c32 com patch fcf078b, 259–268 de 917d7370 (manifesto). A e referências vêm de 68002cb. Após a pausa inicial, duas interrupções de memória encerraram trechos em 166 e 258. O manifesto final registra o último trecho e estado limpo na partida, sujo ao fim. A guarda histórica em aa29809 verificou os desenhos, o prefixo de 135 células e as 4000 linhas de cada um de top-k, B nº 1 e B nº 135, com zero divergências. A guarda foi lida e autenticada pelo hash.

Pares entre trechos com o mesmo conjunto e sinais, independentemente da ordem de soma. Cada linha comparada contém os três desfechos gravados. Uma pergunta pode aparecer em vários pares.

|Inícios dos trechos|Pares equivalentes|Pares com diferença|Linhas discordantes/comparadas|Linhas com recall diferente|
|---|---:|---:|---:|---:|
|1 × 136|27|0|0/108000|0|
|1 × 167|69|0|0/276000|0|
|1 × 259|19|0|0/76000|0|
|136 × 167|15|0|0/60000|0|
|136 × 259|5|0|0/20000|0|
|167 × 259|12|0|0/48000|0|

Nenhum degrau observado nos pares verificáveis.
Cada par, as três contagens por medida e as diferenças de recall por orçamento estão em provenance.cross_segment_comparisons. O desenho não cruzou sistematicamente commit e conjunto. Não se pode excluir deriva nas células sem equivalente. Os CSVs não identificam os parágrafos selecionados.

## Série A e família registrada

A intervenção mantém CORE5 e as nove regras centrais. O efeito assinado é a média por pergunta de recall(k11) − recall(k0). A leitura literal de “entre k=0 e k=11” usa o módulo desse contraste. As duas sensibilidades usam máximo menos mínimo das médias nos 12 k e nas 102 extrações individuais. Em cada k, ponderamos igualmente as extrações, mantendo suas 1000 perguntas pareadas. Somente k=0 e k=11 satisfazem C(11,k)≤10, cada qual tem um único subconjunto possível. Nos k interiores há dez subconjuntos distintos por k. O CSV por k dá contagem possível, número com R15, média, mínimo, máximo e DP amostral entre extrações (indefinido para um único subconjunto).

|Tokens|k0|k11|Efeito R15|Amplitude por k / por extração|Perguntas que sobem / descem, de 1000|Vetores distintos|
|---:|---:|---:|---:|---:|---:|---:|
|256|0.6370|0.6385|+0.0015|0.0015 / 0.0015|3 / 0|2|
|512|0.7970|0.7975|+0.0005|0.0005 / 0.0005|1 / 0|2|
|1024|0.9185|0.9185|+0.0000|0.0000 / 0.0000|0 / 0|1|
|2048|0.9965|0.9965|+0.0000|0.0000 / 0.0000|0 / 0|1|

P2 compara todos os pares dentro de cada estado. São 49 células sem R15 e 53 com R15, com 0/2554000 pares célula–célula–pergunta discordantes por orçamento. A identidade é de recall por pergunta. Qualquer reamostragem dessas perguntas produz taxa de discordância zero e suporte [0,0]. Isso não fornece limite de discordância para perguntas futuras. A evidência do Item 3 fornecida pelo coordenador identifica R02, R05, R08 e R15 como vivas na base completa. As médias k11 de 0,6385 e 0,7975 são compatíveis com os valores publicados a três decimais no contexto.

O registro fixa a família, a margem, o bootstrap, B e a seed. As escolhas operacionais abaixo são posteriores ao registro. Adotamos α familiar de 0,05 e amostramos conjuntamente 1000 índices de pergunta com reposição em cada uma das 10000 réplicas (PCG64, seed 20260919). A incerteza condiciona nas extrações e ordens gravadas. O prefixo determinístico limita a interpretação populacional. Reamostrar exige tratar as perguntas como intercambiáveis. Eventos raros ou ausentes tornam a aproximação frágil. Em 1024, em particular, nenhuma réplica pode criar uma discordância não observada.

Para P1, H0 é |Δ|≥0,005. Para testar um valor assinado θ, comparamos |Δ̂−θ| ao erro absoluto centrado |Δ*−Δ̂|. Tomamos o supremo do p bilateral sobre H0, isto é, usamos a distância de Δ̂ à região nula. O p empírico inclui empates e correção (contagem+1)/(B+1). Para P2, H0 é a igualdade. A checagem é exata no prefixo. Reservamos as três posições por p=1 sob identidade, sem atribuir significância à igualdade. Holm ordena os seis p e toma o máximo cumulativo de (7−posto)p, limitado a 1.

|Hipótese|p bruto|p Holm|Posto|α do passo|IC assinado local do passo|Projeção conjunta assinada|
|---|---:|---:|---:|---:|---|---|
|P1_1024|0.000100|0.000600|2|0.010000|[0.0000, 0.0000]|[0.0000, 0.0000]|
|P1_256|0.001600|0.006399|3|0.012500|[-0.0010, 0.0040]|[-0.0010, 0.0040]|
|P1_512|0.000100|0.000600|1|0.008333|[-0.0010, 0.0020]|[-0.0010, 0.0020]|
|P2_1024|1.000000|1.000000|6|0.050000|identidade exata|—|
|P2_256|1.000000|1.000000|4|0.016667|identidade exata|—|
|P2_512|1.000000|1.000000|5|0.025000|identidade exata|—|

Invertemos os mesmos testes bootstrap de Holm. Os intervalos numéricos do passo usam o quantil empírico com a mesma regra discreta dos p. Seus postos dependem dos dados. Para obter intervalos simultâneos, a última coluna projeta a região de vetores de hipóteses pontuais que Holm não rejeita em coordenada alguma. Isso exige passar a primeira interseção de Holm (α/6). A projeção é conservadora e coincide com o limite de Bonferroni. Ela fica inteiramente dentro da margem nos três orçamentos. O conjunto simultâneo diretamente compatível com as decisões sobre os nulos compostos é (−0,005,+0,005) para cada P1 rejeitada (family.*.signed_holm_compatible_set). Ele conserva toda a alternativa após rejeição. Um nulo retido conservaria toda a alternativa e o intervalo no nível α/número de retidos. A primeira falsa rejeição ou uma exclusão de parâmetro nulo verdadeiro exigiria um p local ≤ α/número de nulos verdadeiros. A cobertura é nominal sob a aproximação bootstrap. 2048 fica fora dos seis testes. A banda ±0,02 não foi usada.

Sensibilidade pós-registro à raridade das mudanças. Como cada diferença pareada está entre −1 e +1, a probabilidade de discordância limita o módulo do efeito populacional. Sob amostragem independente, o limite superior binomial exato de Clopper–Pearson para discordância (unilateral, α/6) é 0.01026, 0.00683, 0.00478 em 256, 512 e 1024. Essa análise conservadora só exclui efeitos de 0,005 em 1024. Em 256 e 512, a conclusão inequívoca refere-se ao prefixo observado. A extrapolação por bootstrap depende da distribuição empírica esparsa.

A regra escrita em §5 aciona o ramo P1+P2 neste prefixo e remete a avaliação com maior variação de ativações ao RGB (Item 7). Sua frase sobre as mesmas quatro regras vivas independentemente da base excede a evidência. Há três regras vivas disponíveis quando R15 é omitida e quatro quando incluída. Em 256 e 512 essa diferença muda o recall. Nem o teste nem o censo permitem generalizar a irrelevância do número de regras. O gatilho literal “se P1 falhar, reabrir Item 3 antes de qualquer outra coisa” não foi acionado. Mesmo que a margem falhasse, a existência de uma modificadora viva já permite um efeito maior: a falha isolada de P1 não provaria erro no censo. Uma falha de P2 exigiria investigar a reconciliação. Não há avaliação RGB nestes arquivos.

## Série B · curva registrada, interpretação exploratória

A média sem pesos mantém zero regras. Para cada um dos quatro pares fixos de sinais (connectivity, position), calculamos a média de recall nas perguntas de cada prefixo e depois a média e o DP amostral nas dez ordens. Quando um sinal ainda não entrou, reutilizamos a mesma célula nesse cenário. Nenhuma célula recebe peso adicional no cálculo dentro de um cenário. O CSV dá os quatro cenários e o contraste pareado com top-k por tamanho/orçamento. Cada entrada abaixo mostra a faixa de médias entre polaridades e, entre parênteses, a faixa de DPs entre ordens. As dez ordens usam as mesmas perguntas.

|Features|256|512|1024|2048|
|---:|---|---|---|---|
|1|[0.3412, 0.3419] ([0.0821, 0.0826])|[0.4959, 0.4983] ([0.0874, 0.0889])|[0.7983, 0.7991] ([0.0402, 0.0403])|[0.9950, 0.9952] ([0.0017, 0.0019])|
|2|[0.3411, 0.3473] ([0.0821, 0.0846])|[0.4952, 0.5048] ([0.0854, 0.0900])|[0.7965, 0.7997] ([0.0349, 0.0355])|[0.9948, 0.9953] ([0.0016, 0.0019])|
|3|[0.3601, 0.3701] ([0.1236, 0.1294])|[0.5182, 0.5316] ([0.1332, 0.1395])|[0.8132, 0.8189] ([0.0542, 0.0562])|[0.9951, 0.9963] ([0.0015, 0.0018])|
|4|[0.4465, 0.4533] ([0.1334, 0.1375])|[0.6106, 0.6201] ([0.1382, 0.1450])|[0.8518, 0.8597] ([0.0582, 0.0626])|[0.9964, 0.9976] ([0.0015, 0.0021])|
|5|[0.5057, 0.5156] ([0.1473, 0.1539])|[0.6780, 0.6886] ([0.1476, 0.1545])|[0.8867, 0.8903] ([0.0566, 0.0608])|[0.9969, 0.9979] ([0.0019, 0.0024])|
|6|[0.5928, 0.6010] ([0.0597, 0.0675])|[0.7713, 0.7784] ([0.0536, 0.0569])|[0.9252, 0.9291] ([0.0147, 0.0187])|[0.9980, 0.9988] ([0.0008, 0.0012])|
|7|[0.6206, 0.6278] ([0.0588, 0.0626])|[0.7937, 0.8000] ([0.0546, 0.0583])|[0.9358, 0.9401] ([0.0185, 0.0219])|[0.9980, 0.9990] ([0.0008, 0.0013])|
|8|[0.6267, 0.6324] ([0.0572, 0.0613])|[0.7984, 0.8015] ([0.0543, 0.0569])|[0.9355, 0.9402] ([0.0179, 0.0221])|[0.9980, 0.9989] ([0.0008, 0.0011])|
|9|[0.6284, 0.6362] ([0.0349, 0.0373])|[0.8029, 0.8062] ([0.0356, 0.0397])|[0.9349, 0.9425] ([0.0117, 0.0177])|[0.9984, 0.9996] ([0.0005, 0.0007])|
|10|[0.6420, 0.6465] ([0.0000, 0.0000])|[0.8160, 0.8200] ([0.0000, 0.0000])|[0.9385, 0.9450] ([0.0000, 0.0000])|[0.9985, 1.0000] ([0.0000, 0.0000])|

P3 conta transições entre prefixos adjacentes que acrescentam position ou connectivity com polaridades anteriores fixas. Deduplicamos o mesmo par de células quando um sinal está ausente.

|Tokens|Adições desconhecidas com queda / adições distintas|Ordens com queda / 10|Trajetórias com subida e queda / 40|
|---:|---:|---:|---:|
|256|39/58|10/10|40/40|
|512|36/58|9/10|38/40|
|1024|26/58|8/10|40/40|
|2048|10/58|6/10|34/40|

P7 compara o prefixo completo com top-k. As colunas trazem Δ médio de recall e IC percentil exploratório de 95%, pareado por pergunta, após média nas dez ordens. Os sinais são (connectivity, position). Este diagnóstico mede a direção da previsão pelas médias observadas. Em 512 os quatro ICs contêm zero. Em 1024 isso ocorre nos dois cenários com position negativa. A família confirmatória se restringe à série A.

|Tokens|Top-k|++|+−|−+|−−|
|---:|---:|---|---|---|---|
|256|0.6470|-0.0010 [-0.0180, 0.0160]|-0.0050 [-0.0220, 0.0120]|-0.0005 [-0.0180, 0.0165]|-0.0040 [-0.0210, 0.0130]|
|512|0.8090|+0.0070 [-0.0100, 0.0245]|+0.0090 [-0.0080, 0.0260]|+0.0070 [-0.0100, 0.0240]|+0.0110 [-0.0055, 0.0280]|
|1024|0.9290|+0.0160 [0.0045, 0.0280]|+0.0095 [-0.0020, 0.0210]|+0.0160 [0.0045, 0.0280]|+0.0100 [-0.0015, 0.0215]|
|2048|0.9980|+0.0020 [0.0005, 0.0040]|+0.0005 [-0.0010, 0.0020]|+0.0020 [0.0005, 0.0040]|+0.0010 [0.0000, 0.0025]|

## Admissão, desvios e limites

P4 e P5 usam correlação de postos agrupando 9927 parágrafos em 1000 pools, sem inferência que trate parágrafos da mesma pergunta como independentes. As duas correlações passam seus limites. Na varredura de connectivity, os limiares 1, 2, 3, 5 e 8 produzem, respectivamente, 945, 769, 508, 160 e 21 pools constantes em 1000. Com limiar 1 a média é 0,99834. Um rho pequeno pode satisfazer P4 trivialmente com tão pouca variação. Sua utilidade preditiva permanece indeterminada. Não se selecionou um novo limiar. reliability e recency são constantes e dão 17/45 correlações indefinidas, discriminadas no JSON. Esses NaN são diagnósticos, fora dos CSVs de resultados. P6 aciona a classificação de degeneração. o registro exige reportá-la, não remover retroativamente a feature nem reinterpretar a curva.

As análises por amplitude, o teste operacional de equivalência, os ICs exploratórios de P7 e a auditoria entre commits explicitam escolhas pós-registro. As duas séries, os critérios P1–P7, as dez ordens, a faixa de sinais e a exclusão de 2048 da família constam do registro anterior às células. A mistura de commits é um desvio de execução documentado. A evidência cobre todos os braços do desenho selado. As 268 escalações são pedidos de base fuzzy sem base aprovada para aqueles prefixos. Não representam tentativas com falha no agregador. Não houve seleção de polaridade, alteração da métrica, uso do smoke de 20 perguntas nem ajuste nos dados de avaliação.

É sustentado relatar, para o prefixo determinístico de 1000 perguntas de HotpotQA distractor dev anterior ao split do projeto, o pequeno efeito de R15 na base CORE5, a identidade condicional de recall e as curvas do agregador sem regras. O recall é a fração dos parágrafos gold selecionados sob orçamento, com média igual por pergunta. Não houve leitor. Não há estimativa de EM, F1 de resposta ou desempenho ponta a ponta. O efeito de tamanho depende da composição do prefixo e dos sinais. A comparação não isola o valor causal de uma feature individual. Não há conclusão sobre mais features em controladores fuzzy, generalização a RGB ou avaliação independente pós-split. A ablação de features dos seletores supervisionados continua em aberto.

Reprodução na raiz: `python reproduce/analyze_item6.py`. Fontes de decisão: `docs/preregistro/item6_controles_confundimento.md`, `artifacts/confound/PROVENANCE_MIXED.md`, `artifacts/confound/resume_guard_2026-09-23.json` e `artifacts/confound/manifest.json`. Valores completos, denominadores, diagnósticos e hashes estão em `results_item6.json`.
