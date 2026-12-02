# Curva de poder dos modelos (exploratório)

Gerado por `python -m megalearn.poder` em 01/12/2026 17:21 (23 s de CPU), 300 históricos por linha, 3091 concursos cada. Pontuações: 13200 reaproveitadas do cache, 0 calculadas agora. Primeira coluna: o modelo escolhido no último `make treinar`; as demais são contagens de referência.

Viés plantado numa dezena (a 10): a probabilidade de inclusão sobe de 10% para o valor da linha. Poder = fração dos históricos em que o modelo supera o quantil 95% do ΔLL em históricos justos (falso positivo de 5%). O valor de referência usual é 80%.

## Aprendizado do todo (viés desde o concurso 1)

| Viés | bayes_ponto | bayes_expansivel | bayes_1500 | bayes_1000 |
|---|---|---|---|---|
| 11% | 5% | 11% | 9% | 7% |
| 12% | 30% | 33% | 23% | 14% |
| 13% | 86% | 68% | 54% | 36% |
| 14% | 99% | 93% | 82% | 76% |
| 15% | 100% | 99% | 98% | 95% |

Menor viés com poder ≥ 80%: bayes_ponto: 13%; bayes_expansivel: 14%; bayes_1500: 14%; bayes_1000: 15%.

## Aprendizado de um ponto em diante (viés a partir de um concurso sorteado entre 501 e 2600)

| Viés | bayes_ponto | bayes_expansivel | bayes_1500 | bayes_1000 |
|---|---|---|---|---|
| 11% | 3% | 10% | 9% | 6% |
| 12% | 12% | 14% | 15% | 14% |
| 13% | 39% | 25% | 22% | 24% |
| 14% | 68% | 42% | 40% | 40% |
| 15% | 83% | 57% | 61% | 62% |

Menor viés com poder ≥ 80%: bayes_ponto: 15%; bayes_expansivel: acima de 15%; bayes_1500: acima de 15%; bayes_1000: acima de 15%.

Para comparar: o achado em aberto da dezena 10 no histórico real é de 11,8% (365 saídas em 3.091 concursos), e o da 26 é de 8,1%. É um viés tamanho ~12% que o modelo precisaria ver: veja a linha de 12% acima para a chance de detectá-lo.
