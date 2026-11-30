"""Probabilidades exatas no modelo ponderado (Plackett-Luce).

Sorteio: 6 extrações sem reposição, cada uma proporcional ao peso entre as
dezenas restantes (o mesmo modelo do `megasim` e do Gumbel-top-k em `power`).

P(sair o conjunto S) = Σ_{ordens σ de S} Π_i w_σi / (W − Σ_{j<i} w_σj)

Somando sobre os conjuntos que acertam exatamente h dezenas da aposta,
obtém-se P(h acertos) sem simulação.
"""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np

_PERMS = np.array(list(permutations(range(6))))  # 720×6


def set_probabilities(weights: np.ndarray, sets: np.ndarray, chunk: int = 4000) -> np.ndarray:
    """P(sair exatamente cada conjunto de 6 dezenas), conjuntos em índices 0..59."""
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    out = np.empty(len(sets))
    for s in range(0, len(sets), chunk):
        ws = w[sets[s:s + chunk]]  # m×6
        ordered = ws[:, _PERMS]  # m×720×6
        before = np.cumsum(ordered, axis=2) - ordered
        out[s:s + chunk] = np.prod(ordered / (total - before), axis=2).sum(axis=1)
    return out


MAX_SETS = 300_000  # ~2 s; acima disso use simulação (megasim)


def n_sets(k: int, hits: int) -> int:
    from math import comb
    return comb(k, hits) * comb(60 - k, 6 - hits)


def p_hits(bet, weights: np.ndarray, hits: int) -> float:
    """P(o sorteio acertar exatamente `hits` das dezenas apostadas), dezenas 1..60.

    Custo proporcional ao nº de conjuntos C(k,h)·C(60−k,6−h) × 720: barato para
    quina e sena, caro para quadra com apostas grandes e inviável para h ≤ 3.
    """
    bet = list(bet)
    if n_sets(len(bet), hits) > MAX_SETS:
        raise ValueError(f"{n_sets(len(bet), hits):,} conjuntos: caro demais para o cálculo "
                         "exato; use simulação")
    inside = [b - 1 for b in bet]
    outside = [i for i in range(60) if i not in set(inside)]
    sets = [a + b for a in combinations(inside, hits) for b in combinations(outside, 6 - hits)]
    if not sets:
        return 0.0
    return float(set_probabilities(weights, np.array(sets)).sum())
