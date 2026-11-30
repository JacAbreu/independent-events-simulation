"""Probabilidades exatas no modelo ponderado (Plackett-Luce).

Sorteio: 6 extrações sem reposição, cada uma proporcional ao peso entre as
dezenas restantes (o mesmo modelo do `megasim` e do Gumbel-top-k em `power`).

P(sair o conjunto S) = Σ_{ordens σ de S} Π_i w_σi / (W − Σ_{j<i} w_σj)

Somando sobre os conjuntos que acertam exatamente h dezenas da aposta,
obtém-se P(h acertos) sem simulação.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from itertools import combinations, permutations

import numpy as np

_PERMS = np.array(list(permutations(range(6))))  # 720×6


def set_probabilities(weights: np.ndarray, sets: np.ndarray, chunk: int = 500) -> np.ndarray:
    """P(sair exatamente cada conjunto de 6 dezenas), conjuntos em índices 0..59.

    Em blocos de `chunk` conjuntos: cada bloco ocupa ~chunk × 35 KB (500 → ~17 MB por
    matriz intermediária). Blocos maiores não aceleram e custam RAM.
    """
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    out = np.empty(len(sets))
    for s in range(0, len(sets), chunk):
        ws = w[sets[s:s + chunk]]  # m×6
        ordered = ws[:, _PERMS]  # m×720×6
        before = np.cumsum(ordered, axis=2) - ordered
        out[s:s + chunk] = np.prod(ordered / (total - before), axis=2).sum(axis=1)
    return out


MAX_SETS = 300_000  # Python: ~2 s; acima disso use simulação (megasim)
MAX_SETS_GO = 20_000_000  # Go (megaenum -acertos): ~1 s por vetor de pesos com 8 núcleos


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


# ------------------------------------------------------------------ motor Go

def go_available() -> bool:
    from .todas import BINARY
    return BINARY.exists() or shutil.which("go") is not None


def max_sets() -> int:
    """Maior nº de conjuntos por faixa que o cálculo exato aceita com o motor disponível."""
    return MAX_SETS_GO if go_available() else MAX_SETS


def _p_hits_go(bet, weights: np.ndarray, hits: list[int]) -> np.ndarray:
    from . import todas
    todas.build()
    payload = json.dumps({"bet": [int(b) for b in bet], "weights": weights.tolist(),
                          "hits": [int(h) for h in hits]})
    for attempt in (0, 1):
        proc = subprocess.run([str(todas.BINARY), "-acertos"], input=payload,
                              capture_output=True, text=True)
        if proc.returncode == 2 and attempt == 0:  # binário antigo, sem -acertos: recompila
            todas.build(force=True)
            continue
        break
    if proc.returncode != 0:
        raise RuntimeError(f"megaenum -acertos falhou: {proc.stderr.strip()}")
    return np.array(json.loads(proc.stdout)["p"], dtype=float)


def p_hits_many(bet, weights, hits) -> np.ndarray:
    """Matriz (vetores de pesos × faixas): P(acertar exatamente h) para cada h em `hits`.

    Usa o motor Go (DP nos 64 subconjuntos, em paralelo) se disponível; senão,
    :func:`p_hits` em Python. Os dois concordam até o arredondamento (~1e-14).
    """
    bet = list(bet)
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    hits = [int(h) for h in hits]
    limit = max_sets()
    for h in hits:
        if n_sets(len(bet), h) > limit:
            raise ValueError(f"{n_sets(len(bet), h):,} conjuntos para {h} acertos: caro demais "
                             "para o cálculo exato; use simulação")
    if go_available():
        return _p_hits_go(bet, weights, hits)
    return np.array([[p_hits(bet, w, h) for h in hits] for w in weights])
