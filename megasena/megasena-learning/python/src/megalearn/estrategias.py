"""Estratégias de comparação para o registro de palpites (não são modelos).

Cada estratégia é uma regra fixa, escrita antes dos concursos que ela vai jogar, que monta
uma aposta a partir dos concursos já sorteados. Elas ficam ao lado do modelo (congelado e
atualizado) e da aposta aleatória, como placar: num sorteio justo, toda aposta de 6 dezenas
acerta em média 0,6 por concurso, seja qual for a regra. O registro mede, com o tempo, se
alguma se afasta disso. Nenhuma é recomendação de aposta.

Usam todos os concursos já sorteados (como o modelo atualizado), só como dados: as regras
foram fixadas em 02/12/2026, sem olhar para os concursos que vão pontuar.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import numpy as np

SEED_RANDOM_2 = 20261202  # segundo controle aleatório, independente do SEED_RANDOM do palpite

RULES = {
    "quadras": "as dezenas cujas quadras mais saíram juntas: a quadra mais repetida do histórico, "
               "completada uma dezena por vez com a que mais forma quadras já sorteadas com as escolhidas",
    "quentes": "as mais sorteadas em todo o histórico",
    "quentes_100": "as mais sorteadas nos últimos 100 concursos",
    "atrasadas": "as que estão há mais concursos sem sair (testa a falácia do apostador)",
    "repete_ultimo": "as dezenas do último concurso sorteado (só com 6 dezenas)",
    "aleatoria_2": "aposta aleatória com seed própria (segundo grupo de controle)",
}


def _freq(draws: np.ndarray) -> np.ndarray:
    return np.bincount(np.asarray(draws).ravel() - 1, minlength=60)


def _top(score: np.ndarray, k: int) -> list[int]:
    """As k dezenas de maior pontuação (empate: a menor dezena)."""
    order = np.lexsort((np.arange(60), -np.asarray(score, dtype=float)))
    return sorted(int(i) + 1 for i in order[:k])


def quadras(draws: np.ndarray, k: int) -> list[int]:
    count = Counter(q for row in draws for q in combinations(sorted(int(x) for x in row), 4))
    freq = _freq(draws)
    # quadra mais repetida; empate: a de dezenas mais sorteadas, depois a menor em ordem
    best = min(count, key=lambda q: (-count[q], -sum(freq[x - 1] for x in q), q))
    chosen = list(best)
    while len(chosen) < k:
        def gain(x):
            return sum(count.get(tuple(sorted((*t, x))), 0) for t in combinations(chosen, 3))
        rest = [x for x in range(1, 61) if x not in chosen]
        chosen.append(min(rest, key=lambda x: (-gain(x), -freq[x - 1], x)))
    return sorted(chosen)


def atrasadas(draws: np.ndarray, k: int) -> list[int]:
    last_seen = np.full(60, -1)
    for i, row in enumerate(draws):
        last_seen[np.asarray(row) - 1] = i
    return _top(len(draws) - last_seen, k)


def bets(draws: np.ndarray, concurso: int, k: int) -> dict[str, list[int]]:
    """Aposta de cada estratégia para o concurso alvo, com os concursos sorteados até ali."""
    out = {
        "quadras": quadras(draws, k),
        "quentes": _top(_freq(draws), k),
        "quentes_100": _top(_freq(draws[-100:]), k),
        "atrasadas": atrasadas(draws, k),
    }
    if k == 6:
        out["repete_ultimo"] = sorted(int(x) for x in draws[-1])
    rng = np.random.default_rng([SEED_RANDOM_2, concurso, k])
    out["aleatoria_2"] = sorted(int(x) + 1 for x in rng.choice(60, k, replace=False))
    return out
