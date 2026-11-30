"""Probabilidades exatas sob a hipótese de sorteio uniforme de 6 entre 60.

Tudo aqui é combinatória exata (inteiros e frações), sem simulação.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np

N_BALLS = 60
N_DRAWN = 6
TOTAL_COMBINATIONS = comb(N_BALLS, N_DRAWN)  # 50.063.860
P_BALL = Fraction(N_DRAWN, N_BALLS)  # 1/10


def p_hits(bet_size: int, hits: int) -> Fraction:
    """P(o sorteio acertar exatamente `hits` das `bet_size` dezenas apostadas).

    Hipergeométrica: C(k, j)·C(60−k, 6−j) / C(60, 6).
    """
    if not 6 <= bet_size <= N_BALLS:
        raise ValueError("bet_size deve estar entre 6 e 60")
    if not 0 <= hits <= N_DRAWN:
        raise ValueError("hits deve estar entre 0 e 6")
    return Fraction(comb(bet_size, hits) * comb(N_BALLS - bet_size, N_DRAWN - hits),
                    TOTAL_COMBINATIONS)


def p_sena(bet_size: int = 6) -> Fraction:
    return p_hits(bet_size, 6)


def p_quina(bet_size: int = 6) -> Fraction:
    return p_hits(bet_size, 5)


def p_quadra(bet_size: int = 6) -> Fraction:
    return p_hits(bet_size, 4)


def count_split(k: int, group_size: int = 30) -> Fraction:
    """P(exatamente k das 6 dezenas num grupo de `group_size`), ex.: ímpares, baixos."""
    return Fraction(comb(group_size, k) * comb(N_BALLS - group_size, N_DRAWN - k),
                    TOTAL_COMBINATIONS)


def odd_distribution() -> list[Fraction]:
    """Distribuição do número de ímpares (0..6). Igual à de baixos (1–30)."""
    return [count_split(k, 30) for k in range(N_DRAWN + 1)]


@lru_cache(maxsize=1)
def sum_counts() -> dict[int, int]:
    """Número de combinações para cada soma possível (DP sobre subconjuntos)."""
    dp = [dict() for _ in range(N_DRAWN + 1)]
    dp[0][0] = 1
    for n in range(1, N_BALLS + 1):
        for k in range(N_DRAWN, 0, -1):
            for s, c in dp[k - 1].items():
                dp[k][s + n] = dp[k].get(s + n, 0) + c
    return dict(sorted(dp[N_DRAWN].items()))


def sum_pmf() -> tuple[np.ndarray, np.ndarray]:
    """(somas, probabilidades) da soma das 6 dezenas."""
    counts = sum_counts()
    s = np.array(list(counts.keys()))
    p = np.array(list(counts.values()), dtype=float) / TOTAL_COMBINATIONS
    return s, p


def sum_cdf(value: int) -> Fraction:
    """P(soma ≤ value), exata."""
    return Fraction(sum(c for s, c in sum_counts().items() if s <= value), TOTAL_COMBINATIONS)


def sum_mean() -> Fraction:
    return Fraction(N_DRAWN * (N_BALLS + 1), 2)  # 183


def sum_variance() -> Fraction:
    """Variância da soma, amostragem sem reposição: k·σ²·(N−k)/(N−1)."""
    pop_var = Fraction(N_BALLS**2 - 1, 12)
    return N_DRAWN * pop_var * Fraction(N_BALLS - N_DRAWN, N_BALLS - 1)


def sum_quantile(q: float) -> int:
    """Menor soma s com P(soma ≤ s) ≥ q."""
    acc = 0
    target = q * TOTAL_COMBINATIONS
    for s, c in sum_counts().items():
        acc += c
        if acc >= target:
            return s
    raise AssertionError("inalcançável")


def p_any_consecutive() -> Fraction:
    """P(≥1 par de dezenas consecutivas) = 1 − C(55,6)/C(60,6)."""
    return 1 - Fraction(comb(N_BALLS - N_DRAWN + 1, N_DRAWN), TOTAL_COMBINATIONS)


def repeat_distribution() -> list[Fraction]:
    """P(exatamente k dezenas em comum com o concurso anterior), k = 0..6."""
    return [Fraction(comb(N_DRAWN, k) * comb(N_BALLS - N_DRAWN, N_DRAWN - k), TOTAL_COMBINATIONS)
            for k in range(N_DRAWN + 1)]


def p_any_repeat() -> Fraction:
    """P(≥1 dezena repetida do concurso anterior) = 1 − C(54,6)/C(60,6)."""
    return 1 - repeat_distribution()[0]


def gap_pmf(g: int) -> Fraction:
    """P(intervalo até a dezena voltar = g), geométrica com p = 0,1 (g ≥ 1)."""
    return (1 - P_BALL) ** (g - 1) * P_BALL


def gap_sf(g: int) -> Fraction:
    """P(intervalo ≥ g) = 0,9^(g−1)."""
    return (1 - P_BALL) ** (g - 1)


def gap_median() -> int:
    """Menor g com P(intervalo ≤ g) ≥ 1/2."""
    g = 1
    while 1 - gap_sf(g + 1) < Fraction(1, 2):
        g += 1
    return g


def chi2_scale() -> float:
    """Fator de escala do qui² de frequências sob o nulo.

    Cada contagem tem variância N·p·(1−p) (não N·p) e as 60 somam 6N, então
    Σ(f−e)²/e ~ c·χ²(59) com c = (1−p)·60/59 ≈ 0,915. O teste ingênuo
    (``scipy.stats.chisquare``) supõe c = 1 e fica conservador.
    """
    return float((1 - P_BALL) * Fraction(N_BALLS, N_BALLS - 1))


def prize_counts(bet_size: int, hits: int) -> dict[int, int]:
    """Quantos prêmios de sena (6), quina (5) e quadra (4) recebe uma aposta de `bet_size`
    dezenas quando `hits` delas são sorteadas: as combinações de 6 dentro da aposta que
    contêm exatamente 6, 5 ou 4 das dezenas sorteadas. Confere com a tabela da Caixa
    (reports/regras_caixa.md)."""
    misses = bet_size - hits
    return {j: comb(hits, j) * comb(misses, 6 - j) for j in (6, 5, 4)}
