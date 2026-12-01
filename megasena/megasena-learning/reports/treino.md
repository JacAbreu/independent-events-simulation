# Treino dos modelos (exploratório)

Gerado por `python -m megalearn.treino` em 30/11/2026 22:58 (407 s de CPU). Concursos reais 1–3091; S1 com viés {10: 0.13} a partir do concurso 1546.

ΔLL = log-loss do nulo − log-loss do modelo, por célula (positivo = melhor). Poder = fração dos históricos S1 acima do quantil 95% de S0. Posição média das sorteadas no ranking: acaso = 30,5. Acertos das 6 mais prováveis: acaso = 0,6.

| Modelo | Históricos S0/S1 | ΔLL real | p (vs S0) | Poder em S1 | Posição média real | Acertos top-6 real | Posição média S1 |
|---|---|---|---|---|---|---|---|
| bayes_expansivel **(escolhido)** | 1000 | 1,07e-05 | 0,007 | 23,9% | 30,25 | 0,594 | 30,44 |
| bayes_movel | 1000 | -1,38e-05 | 0,523 | 14,7% | 30,32 | 0,612 | 30,43 |
| logistica | 200 | -3,80e-06 | 0,040 | 4,5% | 30,31 | 0,618 | 30,49 |
| boosting | 20 | -3,39e-04 | 0,238 | 10,0% | 30,37 | 0,595 | 30,50 |

## Pesos da regressão logística (último ajuste, concursos reais × S0)

Se uma crença de apostador funcionasse, o peso real destoaria dos pesos obtidos em históricos justos (S0, 200 históricos). p = fração de S0 com peso tão ou mais distante da mediana de S0 (bilateral). Com 8 coeficientes, Bonferroni exige p < 0,05/8 = 0,0063.

| Atributo | Peso real | Mediana em S0 | p (vs S0) | Passa Bonferroni? |
|---|---|---|---|---|
| intercepto | -2,1571 | -2,1965 | 0,179 | não |
| log1p_atraso | -0,0177 | -0,0002 | 0,234 | não |
| taxa_10 | -0,1098 | +0,0015 | 0,418 | não |
| taxa_50 | +0,1158 | -0,0036 | 0,647 | não |
| taxa_100 | +0,4948 | +0,0341 | 0,179 | não |
| taxa_500 | -0,1164 | +0,0191 | 0,781 | não |
| taxa_total | +0,5545 | -0,0028 | 0,224 | não |
| saiu_anterior | -0,0745 | +0,0019 | 0,015 | não |

## Escolha do modelo do palpite

Regra fixada antes de rodar: maior poder em S1, empate abaixo de 5 pontos fica com o mais simples; os dados reais não entram. Escolhido: **bayes_expansivel**.

Poder baixo quer dizer que, mesmo com um viés real de 10% → 13% numa dezena desde 2013, o modelo quase sempre não o veria. Nesse caso, ΔLL real ≤ 0 não prova que o sorteio é justo.
