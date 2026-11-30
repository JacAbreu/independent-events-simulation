# Regras da Mega-Sena (fonte oficial)

Consultado em **28/11/2026** em https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx.
A página não informa data de vigência dos preços. Reconferir antes de usar em
relatórios futuros.

## Aposta

- Marcar de 6 a 20 números, entre os 60. A aposta mínima (6 números) custa **R$ 6,00**.
- Preço = número de combinações de 6 cobertas × R$ 6,00 (conferido: 7 → R$ 42,00,
  10 → R$ 1.260,00, 15 → R$ 30.030,00, 20 → R$ 232.560,00).
- Sorteios às terças e quintas, a partir das 21h, e aos domingos, a partir das 11h.
- Os prêmios prescrevem 90 dias após o sorteio. Os valores não resgatados vão para o FIES.
- Imposto de renda sobre prêmios: **não consta na página (a verificar)**.

| Números | Preço | Sena (1 em) | Quina (1 em) | Quadra (1 em) |
|---|---|---|---|---|
| 6 | R$ 6,00 | 50.063.860 | 154.518 | 2.332 |
| 7 | R$ 42,00 | 7.151.980 | 44.981 | 1.038 |
| 8 | R$ 168,00 | 1.787.995 | 17.192 | 539 |
| 9 | R$ 504,00 | 595.998 | 7.791 | 312 |
| 10 | R$ 1.260,00 | 238.399 | 3.973 | 195 |
| 11 | R$ 2.772,00 | 108.363 | 2.211 | 129 |
| 12 | R$ 5.544,00 | 54.182 | 1.317 | 90 |
| 13 | R$ 10.296,00 | 29.175 | 828 | 65 |
| 14 | R$ 18.018,00 | 16.671 | 544 | 48 |
| 15 | R$ 30.030,00 | 10.003 | 370 | 37 |
| 16 | R$ 48.048,00 | 6.252 | 260 | 29 |
| 17 | R$ 74.256,00 | 4.045 | 188 | 23 |
| 18 | R$ 111.384,00 | 2.697 | 139 | 19 |
| 19 | R$ 162.792,00 | 1.845 | 105 | 16 |
| 20 | R$ 232.560,00 | 1.292 | 81 | 13 |

As probabilidades da Caixa batem com `theory.p_hits`.

## Prêmios por aposta de 7 a 20 números

Uma aposta de k números que acerta j dezenas recebe um prêmio para cada combinação
de 6 dentro dela, na faixa correspondente. A tabela da Caixa coincide com
`theory.prize_counts` (teste `test_prize_counts_match_caixa_table`).

Os cabeçalhos da tabela vieram embaralhados na extração. A atribuição das colunas foi
feita pela combinatória, e todas as 15 linhas conferem.

| Números | Acertou 6: sena / quina / quadra | Acertou 5: quina / quadra | Acertou 4: quadra |
|---|---|---|---|
| 7 | 1 / 6 / 0 | 2 / 5 | 3 |
| 8 | 1 / 12 / 15 | 3 / 15 | 6 |
| 10 | 1 / 24 / 90 | 5 / 50 | 15 |
| 15 | 1 / 54 / 540 | 10 / 225 | 55 |
| 20 | 1 / 84 / 1.365 | 15 / 525 | 120 |

## Rateio

- Prêmio bruto: **43,79%** da arrecadação.
- Do prêmio bruto:
  - 40% vão para a sena;
  - 10% para a quina;
  - 10% para a quadra;
  - 25% acumulam para a sena dos concursos de final 0 ou 5;
  - 15% acumulam para a primeira faixa do último concurso especial (Mega da Virada).
- Sem acertador numa faixa, o valor acumula para o concurso seguinte, na mesma faixa.
- Não verificado: desde quando valem esses percentuais. O histórico desde 1996
  provavelmente teve regras diferentes. A verificar antes de modelar concursos antigos.

## Bolão

- Até 10 apostas por bolão, todas com a mesma quantidade de números. De 2 a 100
  cotas; para 6 números, de 2 a 8.
- Mínimos para 6 números: bolão de R$ 18,00 e cota de R$ 7,00. Para 7 a 9
  números, a cota mínima é de R$ 8,00.
- **Tarifa de serviço adicional de até 35% do valor da cota**, nas lotéricas e no
  portal Loterias Online.
