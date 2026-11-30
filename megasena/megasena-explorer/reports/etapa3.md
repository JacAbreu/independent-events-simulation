# Etapa 3 — testes de aleatoriedade

Dados: concursos 1 a 3091 (3.091 sorteios). Parâmetros, seeds e critérios pré-registrados em `reports/hipoteses.md` (2026-11-27) antes da execução. Gerado por `python -m megasena.etapa3` e `python -m megasena.report_etapa3`; nenhum número foi digitado à mão.

**Status dos resultados.** Nada aqui é confirmatório para H1: todos os testes usam os mesmos concursos em que H1 foi formulada, e servem para medir consistência. Os testes de H2 (pares) e H3 (dependência serial) são confirmatórios, porque essas análises não tinham sido feitas antes (exceto a repetição com o concurso anterior). A única confirmação possível de H1 é o teste prospectivo nos concursos 3092 a 3541.

## Resumo

- **Dezena 26** (8,09% contra 10%) é a única significativa no histórico inteiro após Bonferroni (p ajustado 0,019). A **dezena 10** passa só por BH (q = 0,032); com o teste binomial exato ela **não** passa por Bonferroni (p ajustado 0,065), ao contrário do z normal da etapa 2. Em 1546–3091 a 10 tem z = 4,10 (Bonferroni 0,005).
- **Ponto de mudança:** nenhuma dezena tem mudança significativa após BH (menor q = 0,554). O teste multivariado dá p = 0,047 com t̂ no concurso **1738** (2015-09-02), longe de 1546. A mudança estimada para a dezena 10 é no concurso 1025, e a 26 não tem mudança (fica abaixo da média o tempo todo).
- **Walk-forward:** com janela móvel de 500 o modelo não ganha do nulo (p = 0,519). Com janela expansível ganha por uma margem minúscula mas acima do acaso (Δlog-loss = 1,1e-05 nats por célula, p = 0,006). A decomposição exploratória mostra que o ganho vem inteiro das dezenas 26 e 10 e dos testes após 1546.
- **Pares (H2):** o teste global pré-registrado rejeita no limite (p = 0,047), mas nenhum par individual é significativo (BH ou Bonferroni). Descontando as frequências das dezenas (exploratório), p = 0,628. Trincas: máximo 8, p = 1,000.
- **Dependência serial (H3):** nenhuma defasagem de 1 a 10 se afasta de 0,6 após Bonferroni (defasagem 1: média 0,581, p = 0,131). Teste de sequências: nenhuma dezena após BH. **H3 não rejeitada.**
- **Poder:** o teste prospectivo S atinge 80% com **M = 450** concursos (≈ 3,1 anos ao ritmo de 2025), *se* o viés for do tamanho estimado (τ = 0,0070). Para uma dezena isolada, 10% → 13% exige 1.978 concursos com Bonferroni.

## 1. Frequência por dezena

Teste binomial exato bilateral, IC de Wilson, Bonferroni e BH sobre as 60 dezenas.

![p̂ por dezena](figuras/etapa3_por_dezena.png)

**Total** (n = 3.091): Bonferroni [26], BH [10, 26].

| Dezena | Saídas | p̂ | IC 95% | z | p | Bonferroni | BH |
|---|---|---|---|---|---|---|---|
| 26 | 250 | 8,09% | 7,18%–9,10% | -3,54 | 3,2e-04 | 0,019 | 0,019 |
| 10 | 365 | 11,81% | 10,72%–12,99% | 3,35 | 0,001 | 0,065 | 0,032 |
| 21 | 262 | 8,48% | 7,55%–9,51% | -2,82 | 0,004 | 0,263 | 0,088 |
| 55 | 265 | 8,57% | 7,64%–9,61% | -2,64 | 0,008 | 0,456 | 0,114 |

**1546–3091** (n = 1.546): Bonferroni [10], BH [10].

| Dezena | Saídas | p̂ | IC 95% | z | p | Bonferroni | BH |
|---|---|---|---|---|---|---|---|
| 10 | 203 | 13,13% | 11,54%–14,91% | 4,10 | 7,8e-05 | 0,005 | 0,005 |
| 12 | 123 | 7,96% | 6,71%–9,41% | -2,68 | 0,007 | 0,398 | 0,133 |
| 26 | 123 | 7,96% | 6,71%–9,41% | -2,68 | 0,007 | 0,398 | 0,133 |
| 38 | 185 | 11,97% | 10,44%–13,68% | 2,58 | 0,012 | 0,738 | 0,184 |

**1–1545** (n = 1.545): Bonferroni nenhuma, BH nenhuma.

| Dezena | Saídas | p̂ | IC 95% | z | p | Bonferroni | BH |
|---|---|---|---|---|---|---|---|
| 5 | 182 | 11,78% | 10,27%–13,48% | 2,33 | 0,022 | 1,000 | 0,610 |
| 26 | 127 | 8,22% | 6,95%–9,70% | -2,33 | 0,020 | 1,000 | 0,610 |
| 22 | 129 | 8,35% | 7,07%–9,83% | -2,16 | 0,030 | 1,000 | 0,610 |
| 21 | 131 | 8,48% | 7,19%–9,97% | -1,99 | 0,046 | 1,000 | 0,693 |

Observação: na etapa 2 a dezena 10 passava de Bonferroni pelo z normal (3,35 > 3,34). Com o teste exato o p é 0,001, acima de 0,05/60 = 0,00083. É um caso de fronteira, e a conclusão não deve depender dele.

## 2. Ponto de mudança

Numa série 0/1 a estatística de Pettitt é exatamente n·(CUSUM), então os dois testes são o mesmo (identidade verificada em `tests/test_etapa3_methods.py`). p-valores por 2.000 permutações da ordem dos concursos, BH sobre 60.

![ponto de mudança](figuras/etapa3_ponto_mudanca.png)

| Dezena | Mudança estimada (concurso) | K | p permutação | p Kolmogorov | BH |
|---|---|---|---|---|---|
| 51 | 1715 | 26,1 | 0,013 | 0,015 | 0,554 |
| 10 | 1025 | 27,9 | 0,018 | 0,016 | 0,554 |
| 46 | 1296 | 23,5 | 0,042 | 0,043 | 0,554 |
| 11 | 1169 | 22,8 | 0,048 | 0,056 | 0,554 |
| 9 | 1061 | 21,5 | 0,055 | 0,063 | 0,554 |
| 26 | 2685 | 9,9 | 0,775 | 0,785 | 0,912 |

**Multivariado** (60 dezenas juntas): M = 99,0, p = 0,047 (1.000 permutações), t̂ = concurso 1738 (2015-09-02). O critério pré-registrado "perto de 1546" (1446–1646) **não** foi atendido.

Leitura: a 26 é baixa de forma estável desde o início (p = 0,775 para mudança), o que não combina com um ponto de mudança. O desvio da 10 começa antes de 2013 (estimativa no concurso 1025, 2008-11-26). Se existe um regime diferente, o teste multivariado o coloca em 2015, e mesmo isso está no limite de 5%, sem correção para as várias análises de sensibilidade desta etapa.

## 3. Validação walk-forward

Modelo beta-binomial com shrinkage estimado na janela de treino; pontuação nas 60 indicadoras de cada concurso de teste; p unilateral contra 1.000 históricos uniformes simulados submetidos ao mesmo procedimento.

| Janela | Log-loss modelo | Log-loss nulo | Δ por célula | p | Brier modelo | Brier nulo | p |
|---|---|---|---|---|---|---|---|
| Móvel 500 | 0,325097 | 0,325083 | -1,4e-05 | 0,519 | 0,090002 | 0,090000 | 0,502 |
| Expansível | 0,325072 | 0,325083 | 1,1e-05 | 0,006 | 0,089998 | 0,090000 | 0,006 |

As probabilidades previstas ficam entre 8,8% e 11,4% (janela móvel): o shrinkage mantém o modelo perto do nulo.

**Decomposição (exploratória, não pré-registrada)** do walk-forward expansível, em nats totais: ganho total 1,66; maiores contribuições: 26 (1,83), 10 (1,23), 21 (0,89), 55 (0,71). Sem as dezenas 10 e 26 o ganho é -1,41, ou seja, o modelo perde para o nulo. Por período de teste: -0,91 até o concurso 1545 e 2,57 a partir do 1546. Isso é coerente com H1, mas usa os mesmos dados que a geraram.

![calibração](figuras/etapa3_calibracao.png)

**Paradoxo da acurácia** (ilustração, janela móvel):

| Limiar | Previstos "sai" | Acertos | Acurácia | Precisão | Recall |
|---|---|---|---|---|---|
| 0,50 | 0 | 0 | 90,0% | — | 0,00% |
| 0,11 | 800 | 85 | 89,6% | 10,6% | 0,55% |

Com limiar de 0,5 o modelo nunca prevê que uma dezena sai e acerta 90,0% (a taxa base). Com limiar de 0,11 a precisão é 10,6%, praticamente a taxa base de 10%. A acurácia não serve para avaliar este problema, por isso a avaliação usa log-loss e Brier.

## 4. Estimativa bayesiana (beta-binomial)

τ é o desvio-padrão, entre dezenas, das probabilidades verdadeiras (0 = todas iguais a 10%), estimado por momentos.

| Período | τ | p a posteriori da 10 | da 26 | P(p₁₀ > 10%) | P(p₂₆ > 10%) |
|---|---|---|---|---|---|
| total | 0,0040 | 10,65% | 9,31% | 0,976 | 0,016 |
| 1–1545 | 0,0020 | 10,03% | 9,89% | 0,560 | 0,279 |
| 1546–3091 | 0,0070 | 11,44% | 9,06% | 0,997 | 0,032 |

O prior é estimado nos mesmos dados (bayes empírico), então as probabilidades a posteriori herdam o problema post hoc. Mesmo assim mostram a escala: no trecho recente o shrinkage leva a 10 de 13,1% para 11,4%.

## 5. Pares e trincas (H2, confirmatório)

Esperado por par: 26,19 concursos (1/118 por concurso).

- Pares significativos: BH 0, Bonferroni 0.
- Qui² global: 1.885,8 (nulo: mediana 1.752,4, p95 1.883,6), p = 0,047.
- Trinca mais frequente: 8 vezes. No nulo, o máximo variou de 8 a 13 (moda 9), p = 1,000: nenhuma trinca se repete mais do que o acaso produz.

| Par | Vezes | Esperado | Esperado dado as marginais | p | BH |
|---|---|---|---|---|---|
| 1–15 | 10 | 26,2 | 22,8 | 5,3e-04 | 0,592 |
| 3–12 | 11 | 26,2 | 22,2 | 0,001 | 0,592 |
| 21–45 | 11 | 26,2 | 21,5 | 0,001 | 0,592 |
| 51–55 | 11 | 26,2 | 22,5 | 0,001 | 0,592 |
| 5–27 | 43 | 26,2 | 30,9 | 0,003 | 0,668 |

**Leitura do teste pré-registrado:** o teste global rejeita H0 no limite (p = 0,047 < 0,05). Nenhum par individual se destaca após correção.

**Exploratório (não pré-registrado):** o qui² de pares também cresce se as *dezenas* desviam, mesmo sem nenhuma associação entre elas. Repetindo o teste com um nulo que fixa exatamente a frequência de cada dezena e as 6 dezenas por concurso (cadeia de trocas em tabuleiro, 400 estados), p = 0,628 (nulo: mediana 1.903,3, p95 1.987,6). Ou seja, o excesso dos pares é explicado pelas marginais, sem sinal de associação entre dezenas.

## 6. Dependência serial (H3, confirmatório)

| Defasagem | Sobreposição média | z | p | Bonferroni |
|---|---|---|---|---|
| 1 | 0,581 | -1,51 | 0,131 | 1,000 |
| 2 | 0,591 | -0,70 | 0,483 | 1,000 |
| 3 | 0,603 | 0,21 | 0,834 | 1,000 |
| 4 | 0,597 | -0,21 | 0,834 | 1,000 |
| 5 | 0,619 | 1,50 | 0,135 | 1,000 |
| 6 | 0,597 | -0,26 | 0,798 | 1,000 |
| 7 | 0,624 | 1,91 | 0,056 | 0,560 |
| 8 | 0,619 | 1,47 | 0,143 | 1,000 |
| 9 | 0,588 | -0,93 | 0,354 | 1,000 |
| 10 | 0,592 | -0,60 | 0,545 | 1,000 |

Teste de sequências por dezena: nenhuma significativa após BH (menor p = 0,011, dezena 35, q = 0,400). **H3 não rejeitada.**

## 7. Análise de poder

| Viés | α | n (fórmula normal) | Poder real nesse n | n exato (≥ 80%) |
|---|---|---|---|---|
| 10% → 12% | 0,05 | 1.856 | 78,8% | 1.981 |
| 10% → 12% | 0,05/60 | 4.071 | 77,9% | 4.296 |
| 10% → 13% | 0,05 | 843 | 76,4% | 933 |
| 10% → 13% | 0,05/60 | 1.837 | 76,1% | 1.978 |

A fórmula normal subestima o n necessário em 6% a 11% (o teste exato é discreto e conservador). Com 144 sorteios por ano (2025), detectar 10% → 13% numa dezena específica com Bonferroni leva 13,7 anos de dados novos.

![poder](figuras/etapa3_poder.png)

| M | Poder do teste S |
|---|---|
| 150 | 43,5% |
| 300 | 68,8% |
| 450 | 83,5% |
| 600 | 90,3% |
| 900 | 97,8% |
| 1200 | 99,7% |
| 1500 | 99,8% |

Cenário: H1 verdadeira com as probabilidades a posteriori de 1546–3091 (9,06% a 11,44%). Pelo critério pré-registrado, **M = 450** (concursos 3092–3541). Se o viés real for menor que o estimado (o shrinkage empírico ainda pode superestimá-lo), o poder cai.

## O que é confirmatório e o que é exploratório

| Análise | Natureza | Resultado |
|---|---|---|
| H1 — qualquer teste em 1–3091 | sensibilidade (dados já vistos) | sinais fracos e inconsistentes com um ponto de mudança em 2013 |
| H1 — teste prospectivo S | **confirmatório** | pendente, aguarda os concursos 3092–3541 |
| H2 — pares | confirmatório | global rejeita no limite (p = 0,047); nenhum par individual |
| H2 — pares dado as marginais | exploratório (não pré-registrado) | p = 0,628 |
| H3 — dependência serial | confirmatório | não rejeitada |
| Decomposição do walk-forward | exploratório (não pré-registrado) | ganho vem da 26 e da 10 |

Tempo total de execução: 135,6 s.
