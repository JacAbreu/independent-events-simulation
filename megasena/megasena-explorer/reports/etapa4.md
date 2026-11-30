# Etapa 4 — motor de simulação Monte Carlo (Go)

Gerado por `python -m megasena.etapa4` (resultados em `reports/etapa4_resultados.json`). Contrato do motor em `go/SCHEMA.md`; dados vistos só até o concurso 3091.

## 1. Validação contra as probabilidades exatas

1.000.000.000 sorteios uniformes, apostas de 6 a 10 dezenas (seed 4004). Maior |z| entre as 15 células: 2,20; com 15 testes, o limiar de Bonferroni a 5% é 2,94.

| Dezenas | Acertos | Observado | Esperado (exato) | z |
|---|---|---|---|---|
| 6 | 4 | 428.369 | 428.752,4 | -0,59 |
| 6 | 5 | 6.497 | 6.471,7 | 0,31 |
| 6 | 6 | 12 | 20,0 | -1,78 |
| 7 | 4 | 962.624 | 963.369,6 | -0,76 |
| 7 | 5 | 22.252 | 22.231,6 | 0,14 |
| 7 | 6 | 137 | 139,8 | -0,24 |
| 8 | 4 | 1.851.735 | 1.854.032,0 | -1,69 |
| 8 | 5 | 58.293 | 58.165,7 | 0,53 |
| 8 | 6 | 577 | 559,3 | 0,75 |
| 9 | 4 | 3.205.333 | 3.208.901,6 | -2,00 |
| 9 | 5 | 128.712 | 128.356,1 | 0,99 |
| 9 | 6 | 1.702 | 1.677,9 | 0,59 |
| 10 | 4 | 5.135.319 | 5.138.437,2 | -1,38 |
| 10 | 5 | 252.781 | 251.678,6 | 2,20 |
| 10 | 6 | 4.224 | 4.194,6 | 0,45 |

O motor também é testado contra o modelo ponderado exato (Plackett-Luce) e contra a implementação NumPy (`tests/test_weighted_megasim.py`, `go/internal/*/…_test.go`), e dá resultado idêntico com 1, 3 ou 8 workers.

## 2. Desempenho

NumPy: 1,71 milhões de sorteios/s. Go com 1 worker: 25,6 milhões/s (15×). Go com 8 workers: 79,7 milhões/s (47×). Detalhes em `reports/benchmark.md`.

## 3. Cenário com viés (hipotético)

Modelo: as probabilidades de cada dezena são as médias a posteriori beta-binomiais de 1546–3091 (9,06% a 11,44%), convertidas em pesos de sorteio. Fatores **exatos** (Plackett-Luce), não simulados. H1 não está confirmada.

| Aposta simples | Dezenas | Quadra | Quina | Sena |
|---|---|---|---|---|
| mais favorecidas | 10 11 37 38 46 53 | 1,42× | 1,57× | 1,74× |
| menos favorecidas | 03 12 21 26 50 55 | 0,71× | 0,64× | 0,58× |

Entre 20.000 apostas simples sorteadas ao acaso, o fator da sena tem média 1,001, mediana 0,99 e 90% entre 0,81 e 1,22. O máximo possível (as 6 mais favorecidas) é 1,74×: mesmo no melhor caso, a sena continuaria em 1 em 28.694.474.

O efeito no **valor esperado** depende de preço, rateio e acumulado, que exigem as regras atuais da Caixa; fica para a etapa 5.

## 4. Estratégias em "carreiras" de 3.091 concursos

2.000 carreiras por cenário; em quentes/frias os 500 primeiros concursos só acumulam frequências e não são pontuados. Acertos médios por concurso (o acaso dá 0,600) e quadras ou mais por 1.000 concursos (o acaso dá 0,435).

| Mundo | Estratégia | Acertos médios | IC 95% | Quadras+ por 1.000 concursos | IC 95% |
|---|---|---|---|---|---|
| uniforme | aleatória | 0,6000 | 0,5994–0,6006 | 0,447 | 0,430–0,463 |
| uniforme | 6 quentes | 0,5997 | 0,5991–0,6003 | 0,451 | 0,433–0,469 |
| uniforme | 6 frias | 0,5999 | 0,5993–0,6005 | 0,430 | 0,412–0,448 |
| com viés | aleatória | 0,6008 | 0,6003–0,6014 | 0,452 | 0,435–0,468 |
| com viés | 6 quentes | 0,6303 | 0,6297–0,6310 | 0,513 | 0,493–0,533 |
| com viés | 6 frias | 0,5751 | 0,5744–0,5757 | 0,380 | 0,363–0,397 |

No mundo justo, quentes, frias e aleatória são equivalentes. No mundo com viés, seguir as quentes sobe a média de 0,5997 para 0,6303 acerto por concurso: um ganho real, mas pequeno, e só existiria se H1 fosse verdadeira.

Tempo total: 68 s.
