# megalearn — contrato entre Go e Python

`megalearn gen|eval config.json` (ou `-` para ler da entrada padrão). Campos
desconhecidos são rejeitados; erros saem em stderr com código 1.

## Arquivo de históricos (`.u64`)

uint64 little-endian, uma bitmask por concurso (bit i = dezena i+1), históricos
um após o outro: tamanho = `histories × draws × 8` bytes. O Python lê com
`megalearn.data.read` (memmap). Os concursos reais viram um arquivo com 1 histórico.

## `gen`

```json
{"seed": 20261201, "histories": 1000, "draws": 3091, "output": "data/synth/s0.u64",
 "model": {"type": "weighted", "weights": [60 floats], "change_at": 1545}, "workers": 0}
```

- `model.type`: `uniform` ou `weighted` (Plackett-Luce, o mesmo `draw.Weighted` do megasim).
  `weights` não são probabilidades de inclusão: use `megalearn.synth.biased_weights`.
- `change_at`: índice 0-based do primeiro concurso com viés (antes é justo).
- Reprodutibilidade: o histórico h usa um PCG com seed splitmix64(seed, h); o
  resultado não depende de `workers`. Cada worker grava na posição fixa do arquivo
  (RAM ≈ draws × 8 bytes por worker).

- `first` (opcional): gera só os históricos `first..histories-1` num arquivo que já tem
  os `first` primeiros (complemento). O resultado é idêntico a gerar tudo de uma vez.
  O Python guarda a configuração em `data/synth/<nome>.json` para decidir entre
  reaproveitar, complementar ou refazer (`megalearn.synth.generate`).

Saída: `{"version": "megalearn/1", "config": {...}}`.

## `eval`

```json
{"input": "data/synth/s0.u64", "draws": 3091, "histories": 1000,
 "models": [{"name": "bayes_exp", "type": "bayes", "train": 500, "test": 100, "step": 100, "expanding": true}]}
```

- `type`: `null` (10% sempre) ou `bayes` (média a posteriori beta-binomial, igual a
  `megasena.bayes.fit_counts`). Walk-forward idêntico a `megasena.forecast.walk_forward`
  (teste `test_go_matches_explorer_on_real_draws`).

- `first` (opcional): avalia só os históricos `first..histories-1`; `scores[modelo]`
  tem `histories − first` itens. Usado pelo cache de pontuações (`megalearn.cache`).

Saída: `scores[modelo][h] = {"delta_log_loss", "delta_brier", "cells"}`, por célula
(concurso × dezena), positivo = modelo melhor que o nulo.

- `per_draw` (opcional, `true`): cada pontuação traz também `per_draw`, o ΔLL por célula
  de cada concurso pontuado, em ordem (só no total, não nos segmentos); a média é
  `delta_log_loss`. Usado pelo bootstrap sobre concursos do `make avaliar`.

## `predict`

`{"input", "draws", "model"}` → `{"probabilities": [60]}` com o modelo treinado em todo o histórico;
`coef` na logística. No `changepoint`, também `p_bias` (P(viés) a posteriori) e `change_at` (ponto de
mudança médio, índice 0-based do concurso, dado que há viés). Usado por `palpite` e `aprendizado`.

