# O que o modelo aprendeu com os concursos novos

Gerado por `python -m megalearn.aprendizado` em 09/12/2026 07:40. Cada linha é o modelo retreinado com os concursos 1 até o da linha (a primeira, 3091, é a versão congelada; a última, 3096, é a atualizada do próximo palpite).

Os concursos depois do 3091 entram só como dados de treino: aqui não há acertos, ΔLL nem p-valor neles (placar: `make conferir`; avaliação: teste confirmatório HL1). Um sorteio a mais mexe pouco em contagens de mais de 3 mil; mudanças grandes no topo seriam raras.

Modelo escolhido para: aprendizado do todo, aprendizado de um ponto em diante.

### bayes_ponto

| Treino até | Sorteadas nesse concurso | P(viés) | Ponto de mudança | Dezena 10 | 6 mais prováveis | Mudou? |
|---|---|---|---|---|---|---|
| 3091 | 04 19 22 23 28 37 | 96,0% | 1024 | 12,30% | 10 11 27 35 38 53 | — |
| 3092 | 03 29 30 39 44 51 | 95,9% | 1009 | 12,29% | 10 11 27 35 38 53 | não |
| 3093 | 09 11 20 32 40 49 | 96,0% | 1011 | 12,28% | 10 11 27 35 38 53 | não |
| 3094 | 01 09 17 22 28 53 | 96,1% | 1008 | 12,27% | 10 11 27 35 38 53 | não |
| 3095 | 33 36 44 46 47 60 | 96,1% | 1005 | 12,26% | 10 11 27 35 38 53 | não |
| 3096 | 28 30 36 44 53 59 | 96,2% | 998 | 12,26% | 10 11 27 35 38 53 | não |

Maiores mudanças de 3091 para 3096:

- subiram: 53 (10,19% → 10,24%), 51 (9,92% → 9,93%), 44 (10,03% → 10,05%), 30 (10,06% → 10,07%), 03 (9,91% → 9,92%)
- desceram: 26 (8,99% → 8,93%), 21 (9,19% → 9,13%), 10 (12,30% → 12,26%), 55 (9,52% → 9,48%), 35 (10,16% → 10,14%)

P(viés) = probabilidade a posteriori de a frequência de alguma dezena ter mudado num ponto do passado (contra "sempre justo"); ponto = concurso médio em que a mudança começaria, dado que há viés. Ao acaso, toda dezena tem 10,00%.
