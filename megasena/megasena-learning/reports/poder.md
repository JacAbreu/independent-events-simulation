# Curva de poder dos modelos de contagem (exploratório)

Gerado por `python -m megalearn.poder` em 01/12/2026 09:56 (127 s de CPU), 300 históricos por linha, 3091 concursos cada.

Viés plantado numa dezena (a 10): a probabilidade de inclusão sobe de 10% para o valor da linha. Poder = fração dos históricos em que o modelo supera o quantil 95% do ΔLL em históricos justos (falso positivo de 5%). O valor de referência usual é 80%.

## Aprendizado do todo (viés desde o concurso 1)

| Viés | bayes_expansivel | bayes_1500 | bayes_1000 |
|---|---|---|---|
| 11% | 11% | 9% | 7% |
| 12% | 33% | 23% | 14% |
| 13% | 68% | 54% | 36% |
| 14% | 93% | 82% | 76% |
| 15% | 99% | 98% | 95% |

Menor viés com poder ≥ 80%: bayes_expansivel: 14%; bayes_1500: 14%; bayes_1000: 15%.

## Aprendizado de um ponto em diante (viés a partir de um concurso sorteado entre 501 e 2600)

| Viés | bayes_expansivel | bayes_1500 | bayes_1000 |
|---|---|---|---|
| 11% | 10% | 9% | 6% |
| 12% | 14% | 15% | 14% |
| 13% | 25% | 22% | 24% |
| 14% | 42% | 40% | 40% |
| 15% | 57% | 61% | 62% |

Menor viés com poder ≥ 80%: bayes_expansivel: acima de 15%; bayes_1500: acima de 15%; bayes_1000: acima de 15%.

Para comparar: o achado em aberto da dezena 10 no histórico real é de 11,8% (365 saídas em 3.091 concursos), e o da 26 é de 8,1%. É um viés tamanho ~12% que o modelo precisaria ver.
