# Treino dos modelos (exploratório)

Gerado por `python -m megalearn.treino` em 08/12/2026 14:58 (19 s de CPU, pico de 178 MB). Concursos reais 1–3091. Históricos sintéticos: 21000 pontuações reaproveitadas de rodadas anteriores, 0 calculadas agora.

## Cenários sintéticos (viés plantado)

| Cenário | Aprendizado | Viés (probabilidade de inclusão) | Quando |
|---|---|---|---|
| todo_forte | aprendizado do todo | 10: 13,0% | a partir do concurso 1 |
| todo_fracos | aprendizado do todo | 10: 12,0%, 05: 12,0%, 53: 12,0%, 26: 8,0%, 21: 8,0%, 33: 8,0% | a partir do concurso 1 |
| todo_crescente | aprendizado do todo | 10: 15,0% | cresce do concurso 1 ao último |
| ponto_aleatorio | aprendizado de um ponto em diante | 10: 13,0% | num concurso sorteado entre 501 e 2600 (um por histórico) |
| ponto_2013 | aprendizado de um ponto em diante | 10: 13,0% | a partir do concurso 1546 |
| ponto_recente | aprendizado de um ponto em diante | 10: 14,0% | a partir do concurso 2591 |

## Poder por cenário

Poder = fração dos históricos do cenário em que o modelo supera o quantil 95% do ΔLL em S0 (históricos justos). Falso positivo fixado em 5%: poder ≈ 5% é cegueira.

| Modelo | Históricos | todo_forte | todo_fracos | todo_crescente | ponto_aleatorio | ponto_2013 | ponto_recente | Média do todo | Média de um ponto em diante |
|---|---|---|---|---|---|---|---|---|---|
| bayes_expansivel | 500 | 72,6% | 99,8% | 10,2% | 28,6% | 23,8% | 7,8% | 60,9% | 20,1% |
| bayes_movel | 500 | 22,0% | 70,4% | 5,4% | 12,2% | 9,6% | 7,6% | 32,6% | 9,8% |
| bayes_1000 | 500 | 42,4% | 95,0% | 9,2% | 23,2% | 21,6% | 8,0% | 48,9% | 17,6% |
| bayes_1500 | 500 | 53,6% | 98,8% | 9,0% | 26,4% | 24,0% | 7,0% | 53,8% | 19,1% |
| bayes_auto | 500 | 36,4% | 94,4% | 8,6% | 16,6% | 17,6% | 6,6% | 46,5% | 13,6% |
| bayes_ponto **(escolhido: aprendizado do todo, aprendizado de um ponto em diante)** | 500 | 88,2% | 99,6% | 10,4% | 45,0% | 42,0% | 15,4% | 66,1% | 34,1% |

## Nos concursos reais (1–3091)

ΔLL = log-loss do nulo − do modelo, por célula (positivo = melhor); p contra S0. Posição média das sorteadas no ranking: acaso = 30,5. Acertos das 6 mais prováveis: acaso = 0,6.

| Modelo | ΔLL real | p (vs S0) | Posição média | Acertos top-6 |
|---|---|---|---|---|
| bayes_expansivel | 1,07e-05 | 0,004 | 30,25 | 0,594 |
| bayes_movel | -1,38e-05 | 0,525 | 30,32 | 0,612 |
| bayes_1000 | 2,45e-05 | 0,002 | 30,15 | 0,620 |
| bayes_1500 | 2,13e-05 | 0,002 | 30,21 | 0,597 |
| bayes_auto | 4,66e-06 | 0,048 | 30,11 | 0,623 |
| bayes_ponto | 1,41e-05 | 0,004 | 30,24 | 0,613 |

## Os mesmos modelos em recortes dos concursos reais

O modelo aprende sempre com todo o passado disponível; muda só quais concursos são pontuados. p contra S0 no mesmo recorte. Poder médio = fração dos históricos dos 6 cenários acima do quantil 95% de S0 nesse recorte: mostra o quanto cada recorte consegue ver.

| Modelo | Total: ΔLL | p | poder médio | concursos 1546–3091: ΔLL | p | poder médio | Mega da Virada (18 concursos): ΔLL | p | poder médio |
|---|---|---|---|---|---|---|---|---|---|
| bayes_expansivel | 1,07e-05 | 0,004 | 40,5% | 2,77e-05 | 0,004 | 39,2% | 1,20e-04 | 0,046 | 17,7% |
| bayes_movel | -1,38e-05 | 0,525 | 21,2% | -8,25e-06 | 0,421 | 21,4% | 2,34e-07 | 0,471 | 10,6% |
| bayes_1000 | 2,45e-05 | 0,002 | 33,2% | 4,47e-05 | 0,002 | 31,6% | -1,49e-04 | 0,898 | 15,7% |
| bayes_1500 | 2,13e-05 | 0,002 | 36,5% | 4,54e-05 | 0,002 | 38,1% | -1,83e-04 | 0,952 | 16,5% |
| bayes_auto | 4,66e-06 | 0,048 | 30,0% | 1,68e-05 | 0,014 | 30,3% | 2,10e-04 | 0,040 | 16,2% |
| bayes_ponto | 1,41e-05 | 0,004 | 50,1% | 2,98e-05 | 0,002 | 53,3% | -4,27e-05 | 0,754 | 19,0% |

A Mega da Virada tem só 18 concursos (1.080 células, contra 155 mil no total): compare o poder médio dela com o do total. O que muda na Virada é sobretudo o comportamento dos apostadores (não acumula, muito mais apostas), que afeta a divisão do prêmio (etapa 5 do explorer); se o equipamento ou o procedimento do sorteio difere, está a verificar.

## Janela que o bayes_auto aprendeu (média por bloco, em concursos)

| Reais | S0 (justo) | todo_forte | todo_fracos | todo_crescente | ponto_aleatorio | ponto_2013 | ponto_recente |
|---|---|---|---|---|---|---|---|
| 865 | 1186 | 1093 | 1234 | 1163 | 1097 | 1087 | 1165 |

## Onde o bayes_ponto põe o ponto de mudança (no último bloco)

P(viés) = probabilidade a posteriori de haver mudança (contra "sempre justo"); ponto = concurso médio em que o viés começaria, dado que há viés. Em S0 e S1, média entre os históricos. Nos cenários, o ponto plantado: todo = 1; ponto_2013 = 1546; ponto_recente = 2591; aleatório = entre 501 e 2600 (média ≈ 1550).

| Trilha | P(viés) | Ponto (concurso) |
|---|---|---|
| Reais | 92,3% | 1096 |
| S0 (justo) | 27,2% | – |
| todo_forte | 90,5% | 522 |
| todo_fracos | 99,5% | 167 |
| todo_crescente | 34,5% | 2087 |
| ponto_aleatorio | 60,2% | 1679 |
| ponto_2013 | 59,3% | 1769 |
| ponto_recente | 36,1% | 2177 |

## Modelos escolhidos para o palpite

Regra fixada antes de rodar, uma por aprendizado: maior poder médio nos cenários da família; empate abaixo de 5 pontos fica com o mais simples; os dados reais não entram. O `palpite` registra os dois.

- Aprendizado do todo: **bayes_ponto**
- Aprendizado de um ponto em diante: **bayes_ponto**

Correção conjunta (Holm), posição média e acertos do top-6 com z: `reports/avaliacao.md`.

## Evolução entre rodadas

Uma linha por execução de `make treinar` (`reports/treinos.jsonl`, só cresce; últimas 20). Mesmo código, dados e históricos devem dar o mesmo resultado (coluna Resultado). Evidência nova só aparece quando entram concursos novos.

| Quando | Código | Último concurso | Pontuações (reaproveitadas / calculadas) | CPU | RAM | Escolhido (todo) | Poder todo | Poder ponto | p total | Resistem a Holm | p White | Resistem (White) | Resultado |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-01 16:52 | 9144bc4+alterado | 3091 | 0 / 17500 | 307 s | 175 MB | bayes_expansivel | 60,9% | 20,1% | 0,004 | 6 de 15 | – | – | primeira |
| 2026-12-01 16:58 | 9144bc4+alterado | 3091 | 17500 / 0 | 0 s | 173 MB | bayes_expansivel | 60,9% | 20,1% | 0,004 | 6 de 15 | 0,002 | 6 de 15 | igual à anterior |
| 2026-12-01 17:12 | 9144bc4+alterado | 3091 | 17500 / 3500 | 129 s | 178 MB | bayes_ponto | 66,1% | 34,1% | 0,004 | 5 de 18 | 0,002 | 8 de 18 | novo (dados, código ou históricos mudaram) |
| 2026-12-01 17:28 | 9144bc4+alterado | 3091 | 21000 / 0 | 0 s | 177 MB | bayes_ponto | 66,1% | 34,1% | 0,004 | 5 de 18 | 0,002 | 8 de 18 | igual à anterior |
| 2026-12-08 14:58 | 4c230de+alterado | 3091 | 21000 / 0 | 19 s | 178 MB | bayes_ponto | 66,1% | 34,1% | 0,004 | 5 de 18 | 0,002 | 8 de 18 | igual à anterior |
