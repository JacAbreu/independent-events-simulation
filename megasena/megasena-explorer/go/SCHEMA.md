# megasim — contrato de entrada e saída

`megasim cenario.json` (ou `megasim -` lendo da entrada padrão) escreve o
resultado em JSON na saída padrão. Erros de configuração saem em stderr, com
código 1. Campos desconhecidos são rejeitados.

Compilar: `make go` (gera `go/bin/megasim`). Do Python: `megasena.megasim.run(config)`.

## Entrada

```json
{
  "seed": 20261127,
  "draws": 1000000,
  "runs": 1,
  "workers": 0,
  "model": {"type": "uniform"},
  "strategy": {"type": "fixed", "bets": [[3, 14, 15, 27, 32, 58]]}
}
```

| Campo | Tipo | Significado |
|---|---|---|
| `seed` | uint64 | seed mestre. Mesma seed e mesma configuração ⇒ mesma saída, com qualquer `workers` |
| `draws` | int64 > 0 | concursos simulados **por rodada** |
| `runs` | int ≥ 1 (padrão 1) | rodadas independentes ("carreiras"), cada uma com `draws` concursos |
| `workers` | int (0 = nº de CPUs) | só afeta o tempo, nunca o resultado |
| `model.type` | `"uniform"` \| `"weighted"` | sorteio justo, ou ponderado (Plackett-Luce: cada extração proporcional ao peso entre as dezenas restantes) |
| `model.weights` | 60 floats > 0 | só para `weighted`. Pesos **não** são probabilidades de inclusão; para obter inclusões-alvo, calibre com `megasena.power.calibrate_weights` e passe `exp(log_w)` |
| `strategy.type` | `"fixed"` \| `"random"` \| `"hot"` \| `"cold"` | como a aposta é escolhida a cada concurso |
| `strategy.bets` | lista de apostas (6–20 dezenas, 1..60, distintas) | `fixed`: todas as apostas são conferidas em todo concurso. Um desdobramento é uma lista de apostas |
| `strategy.size` | 6–20 | `random`/`hot`/`cold`: dezenas por aposta |
| `strategy.warmup` | 1..draws−1 | `hot`/`cold`: concursos iniciais só para acumular frequências (não pontuados) |

Estratégias:
- **`random`**: uma aposta nova, uniforme, a cada concurso.
- **`hot` / `cold`**: aposta nas `size` dezenas mais (menos) frequentes até o
  concurso anterior **dentro da rodada simulada**, com desempate aleatório.

## Saída

Saída real da entrada acima (`elapsed_seconds` varia):

```json
{
  "version": "megasim/1",
  "config": { ... ecoada, com padrões preenchidos ... },
  "draws_scored": 1000000,
  "hits": [[515858, 379084, 94706, 9948, 399, 5, 0]],
  "per_run": [[515858, 379084, 94706, 9948, 399, 5, 0]],
  "workers": 8,
  "elapsed_seconds": 0.02
}
```

| Campo | Significado |
|---|---|
| `hits[b][h]` | concursos em que a aposta `b` acertou exatamente `h` dezenas (h = 0..6). Para `random`/`hot`/`cold` há uma só linha |
| `per_run[r][h]` | o mesmo, somado sobre as apostas, por rodada (para intervalos entre "carreiras") |
| `draws_scored` | concursos pontuados por aposta (`runs × draws`, menos o aquecimento em `hot`/`cold`) |

`hits` conta **acertos do sorteio**, não prêmios. Quantos prêmios de cada faixa
uma aposta de 7+ dezenas recebe depende das regras da Caixa (etapa 5, a verificar).

## Reprodutibilidade

O trabalho é dividido em unidades fixas: blocos de 262.144 concursos (`ChunkSize`)
nas estratégias sem estado, e uma rodada inteira em `hot`/`cold`. Cada unidade
tem seu gerador PCG (`math/rand/v2`), com seeds derivadas por splitmix64 de
(`seed`, rodada, bloco). Os workers só escolhem a ordem de processamento, e a
soma de inteiros não depende dela. Mudar `ChunkSize` ou o algoritmo de sorteio
muda os números; por isso a saída registra `version`.

Os números **não** coincidem com os do NumPy para a mesma seed (geradores
diferentes). A concordância entre as duas implementações é estatística, testada
contra as probabilidades exatas.

## megaenum: todas as combinações

`megaenum saida.bin < entrada.json` confere as 50.063.860 combinações de 6 dezenas
contra um histórico. Compilar: `go build -o bin/megaenum ./cmd/megaenum`. Do Python:
`megasena.todas.compute(draws)`, que guarda o resultado em `data/cache/`.

Entrada: `{"draws": [[d1, …, d6], …], "workers": 0, "top": 30}`, dezenas crescentes em 1..60.

Saída em `saida.bin` (gravada como `.tmp` e renomeada no fim): 4 bytes por combinação,
`q3 q4 q5 q6` (quantos sorteios dariam terno, quadra, quina e sena), na **ordem
lexicográfica** (01 02 03 04 05 06 é a posição 0). A posição de x1<…<x6 (base 0) é
`C(60,6) − 1 − Σ_i C(59 − x_(6−i), i+1)` (`megasena.todas.rank`).

Saída padrão (JSON): `joint[q6][q5][q4]` (nº de combinações em cada célula), `terno[q3]`,
`sums` (Σ q3..q6, para conferência), `champions.quina|quadra` = `{max, rows}`, com cada
linha `[d1..d6, q3, q4, q5, q6]`, e `elapsed_seconds`.

Método: conta quantas vezes cada grupo de 3, 4 e 5 dezenas saiu e usa
Σ_{S⊂C,|S|=k} vezes(S) = Σ_sorteios C(|C∩sorteio|, k), sem comparar cada combinação com cada
sorteio. Memória: ~30 MB (blocos de ≤ 1,7 MB por tarefa, gravados direto no arquivo).
Validado contra a força bruta em `go/internal/enum/enum_test.go`.

### megaenum -vies: chance de sena de todas as combinações num sorteio com pesos

`megaenum -vies < pesos.json`, entrada `{"weights": [60 pesos > 0], "workers": 0, "top": 30}`.
Calcula a chance exata P(S) de cada combinação no modelo Plackett-Luce (o mesmo do
`megasim`) pela recorrência nos 64 subconjuntos de S, e o fator P(S)·C(60,6). Não grava
arquivo (~5 MB de RAM, ~6 s com 8 CPUs).

Saída: `hist[i]` (nº de combinações com fator em `[i·bin, (i+1)·bin)`, `bin` = 0,0005, a
última faixa acumula tudo acima de 8), `sum_p` (Σ P(S), tem de dar 1), `above_1`, `max` e
`min` (as `top` combinações de maior e menor fator, `{numbers, factor}`, empates na ordem
lexicográfica). Do Python: `megasena.todas.compute_bias(log_w)`, com cache em `data/cache/vies_<hash>.json`.

### megaenum -acertos: chance de acertar h dezenas de uma aposta, com pesos

`megaenum -acertos < aposta.json`, entrada
`{"bet": [6 a 20 dezenas 1..60], "weights": [[60 pesos > 0], ...], "hits": [6, 5, 4], "workers": 0}`.
Para cada vetor de pesos e cada h, soma P(S) (a mesma recorrência de `-vies`) sobre os
C(k,h)·C(60−k,6−h) conjuntos que acertam exatamente h da aposta. Cada célula é somada
por um único worker, sempre na mesma ordem: o resultado não depende de `workers`.

Saída: `{"version": "megaenum-acertos/1", "elapsed_seconds", "sets": [nº de conjuntos por h],
"p": [[P(h) por h] por vetor de pesos]}`. Do Python: `megasena.weighted.p_hits_many`, usada
por `prob --vies` e `preditiva`; sem o Go, ela cai no cálculo em Python (720 ordens por
conjunto, limite de 300 mil conjuntos em vez de 20 milhões). Concorda com o Python até
~1e-14 (`tests/test_weighted_go.py`).
