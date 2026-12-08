# Houve aprendizado? (exploratório)

Gerado por `python -m megalearn.avaliacao` em 08/12/2026 15:02, a partir de `reports/treino.json` (treino de 08/12/2026 14:58). Concursos reais 1–3091; o modelo só pontua concursos que ainda não viu (walk-forward).

## Resposta curta

- **Estatisticamente:** 5 de 18 combinações modelo × recorte superam os históricos justos depois da correção de Holm (α = 0,05). O modelo aprendeu algo real sobre o passado: as frequências das dezenas não foram uniformes.
- **Reality check de White:** o melhor teste (bayes_1500, concursos 1546–3091) contra o máximo dos 18 testes em cada um dos 500 históricos justos dá p = 0,002; no passo a passo de Romano e Wolf, 8 de 18 resistem.
- **Na prática:** as 6 dezenas mais prováveis acertaram de 0,594 a 0,623 por concurso, contra 0,6 do acaso (z de -0,41 a 1,66). O ganho aparece no meio do ranking, não no topo, onde uma aposta seria decidida.
- **Tamanho do efeito (IC 95% do ΔLL, bootstrap sobre concursos):** 12 de 12 intervalos (total e desde 2013) contêm o zero, inclusive nas linhas que resistem ao Holm. As duas leituras respondem perguntas diferentes: o p contra S0 pergunta se um sorteio justo produziria este ΔLL (num histórico justo o modelo quase não se afasta de 10%, e o ΔLL fica muito concentrado); o IC pergunta se, com as probabilidades que o modelo deu de fato, o ganho sobre o nulo é seguramente positivo. Resumo: há evidência de que as frequências do passado não foram uniformes, mas não de que as previsões do modelo batam o 10% com folga.

## Por modelo e recorte

ΔLL por célula (positivo = melhor que o nulo de 10%); nats no recorte = ΔLL × células. Posição média das sorteadas: acaso = 30,5, negativo no z = melhor. p contra S0; p Holm sobre os 18 testes.

| Modelo | Recorte | Concursos | ΔLL | IC 95% do ΔLL (bootstrap) | Nats no recorte | p | p Holm | t (vs S0) | p White passo a passo | Resiste? (Holm / White) | Posição média | z posição | Acertos top-6 | z top-6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bayes_expansivel | total | 2591 | 1,07e-05 | -1,35e-05 a 3,65e-05 (contém 0) | 1,66 | 0,004 | 0,052 | 2,76 | 0,050 | não / sim | 30,25 | -1,87 | 0,594 | -0,41 |
| bayes_expansivel | concursos 1546–3091 | 1546 | 2,77e-05 | -3,63e-06 a 5,90e-05 (contém 0) | 2,57 | 0,004 | 0,052 | 4,65 | 0,016 | não / sim | 30,11 | -2,27 | – | – |
| bayes_expansivel | Mega da Virada | 18 | 1,20e-04 | -1,23e-04 a 3,83e-04 (contém 0) | 0,13 | 0,046 | 0,367 | 1,41 | 0,238 | não / não | 28,58 | -1,20 | – | – |
| bayes_movel | total | 2591 | -1,38e-05 | -5,68e-05 a 2,80e-05 (contém 0) | -2,15 | 0,525 | 1,000 | -0,00 | 0,902 | não / não | 30,32 | -1,33 | 0,612 | 0,85 |
| bayes_movel | concursos 1546–3091 | 1546 | -8,25e-06 | -7,47e-05 a 5,93e-05 (contém 0) | -0,77 | 0,421 | 1,000 | 0,34 | 0,774 | não / não | 30,36 | -0,80 | – | – |
| bayes_movel | Mega da Virada | 18 | 2,34e-07 | -2,85e-04 a 3,22e-04 (contém 0) | 0,00 | 0,471 | 1,000 | 0,08 | 0,900 | não / não | 29,16 | -0,84 | – | – |
| bayes_1000 | total | 2591 | 2,45e-05 | -2,16e-05 a 6,70e-05 (contém 0) | 3,81 | 0,002* | 0,036 | 3,93 | 0,018 | sim / sim | 30,15 | -2,66 | 0,620 | 1,46 |
| bayes_1000 | concursos 1546–3091 | 1546 | 4,47e-05 | -2,80e-05 a 1,14e-04 (contém 0) | 4,15 | 0,002* | 0,036 | 4,96 | 0,014 | sim / sim | 29,96 | -3,12 | – | – |
| bayes_1000 | Mega da Virada | 18 | -1,49e-04 | -4,54e-04 a 1,79e-04 (contém 0) | -0,16 | 0,898 | 1,000 | -1,16 | 0,946 | não / não | 29,40 | -0,69 | – | – |
| bayes_1500 | total | 2591 | 2,13e-05 | -1,28e-05 a 5,46e-05 (contém 0) | 3,30 | 0,002* | 0,036 | 4,38 | 0,016 | sim / sim | 30,21 | -2,20 | 0,597 | -0,18 |
| bayes_1500 | concursos 1546–3091 | 1546 | 4,54e-05 | -4,29e-06 a 9,59e-05 (contém 0) | 4,21 | 0,002* | 0,036 | 6,47 | 0,002 | sim / sim | 30,04 | -2,70 | – | – |
| bayes_1500 | Mega da Virada | 18 | -1,83e-04 | -4,78e-04 a 1,20e-04 (contém 0) | -0,20 | 0,952 | 1,000 | -1,70 | 0,952 | não / não | 29,11 | -0,87 | – | – |
| bayes_auto | total | 2591 | 4,66e-06 | -4,99e-05 a 5,84e-05 (contém 0) | 0,72 | 0,048 | 0,367 | 1,31 | 0,263 | não / não | 30,11 | -2,93 | 0,623 | 1,66 |
| bayes_auto | concursos 1546–3091 | 1546 | 1,68e-05 | -6,79e-05 a 1,03e-04 (contém 0) | 1,56 | 0,014 | 0,140 | 1,84 | 0,144 | não / não | 29,94 | -3,26 | – | – |
| bayes_auto | Mega da Virada | 18 | 2,10e-04 | -4,83e-04 a 1,29e-03 (contém 0) | 0,23 | 0,040 | 0,359 | 1,52 | 0,192 | não / não | 29,69 | -0,51 | – | – |
| bayes_ponto | total | 2591 | 1,41e-05 | -1,32e-05 a 4,03e-05 (contém 0) | 2,19 | 0,004 | 0,052 | 3,75 | 0,024 | não / sim | 30,24 | -1,97 | 0,613 | 0,93 |
| bayes_ponto | concursos 1546–3091 | 1546 | 2,98e-05 | -1,17e-05 a 7,13e-05 (contém 0) | 2,76 | 0,002* | 0,036 | 5,27 | 0,008 | sim / sim | 30,05 | -2,63 | – | – |
| bayes_ponto | Mega da Virada | 18 | -4,27e-05 | -4,34e-04 a 3,69e-04 (contém 0) | -0,05 | 0,754 | 1,000 | -0,39 | 0,916 | não / não | 28,65 | -1,16 | – | – |

\* p no piso da simulação: com 500 históricos justos, o menor p possível é 0,0020. O valor real pode ser menor; o Holm sobre o piso é conservador.

Na Mega da Virada (18 concursos) o z da posição usa aproximação normal: leia só como ilustração.

IC 95% do ΔLL: bootstrap sobre concursos (2000 reamostras, seed 20261208, percentis 2,5 e 97,5). Mede o tamanho do efeito de cada linha isolada; não corrige a escolha do melhor entre os testes (para isso, Holm e White). Na Virada, com 18 concursos, o IC é só ilustrativo.

Posição média e AUC são a mesma informação: num concurso, AUC = (345 − 6 × posição média) / 324 (posição 30,5 → AUC 0,5; 25,5 → 0,59).

## As duas correções conjuntas

- **Holm (1979):** ordena os p-valores e exige do k-ésimo menor p < α/(m−k+1). Vale para qualquer dependência entre os testes, mas não a aproveita: aqui os testes são muito correlacionados (mesmos concursos, modelos parecidos), então é conservadora.
- **Reality check de White (2000)**, passo a passo de Romano e Wolf (2005): t = ΔLL padronizado pela média e desvio em S0. A pergunta "o melhor de todos os testes supera o acaso?" é respondida comparando o maior t real com o maior t de cada histórico justo, que passou pelos mesmos modelos e recortes; a correlação entre os testes entra sozinha. O passo a passo retira os testes já rejeitados e repete, dando um p ajustado por teste. A padronização segue a versão studentizada de Hansen (2005), para a Virada (18 concursos, ΔLL muito variável) não dominar o máximo.
- O piso do p é o mesmo nas duas: 1/(históricos justos + 1).

## Por que isto ainda não é aprendizado comprovado

1. **Mesmos dados da hipótese.** A anomalia da dezena 10 foi vista neste histórico. Isto é a versão fora da amostra do qui-quadrado do explorer, não evidência independente.
2. **Correlação entre testes.** Os modelos e os recortes compartilham dados; Holm é válido sob qualquer dependência, mas conservador. O *reality check* de White (2000) usaria essa dependência.
3. **Retreinar não muda nada.** Seeds fixas e dados até o concurso 3091: o resultado é determinístico. Evidência nova só vem de concursos novos: teste confirmatório pré-registrado (HL1, concursos 3092–3541) e palpites registrados em `registro/palpites.jsonl`.
