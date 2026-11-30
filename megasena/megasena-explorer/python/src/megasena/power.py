"""Análise de poder: uma dezena e o teste prospectivo S de H1."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .descriptive import frequencies


def n_single_ball(p1: float, p0: float = 0.1, alpha: float = 0.05, power: float = 0.8) -> int:
    """Concursos para detectar p0 → p1 numa dezena (teste bilateral, aproximação normal)."""
    za = stats.norm.isf(alpha / 2)
    zb = stats.norm.isf(1 - power)
    n = ((za * np.sqrt(p0 * (1 - p0)) + zb * np.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2
    return int(np.ceil(n))


def exact_power_single(n: int, p1: float, alpha: float, p0: float = 0.1) -> float:
    """Poder exato do teste binomial bilateral (p por duplicação da cauda menor)."""
    k = np.arange(n + 1)
    pval = np.minimum(1, 2 * np.minimum(stats.binom.cdf(k, n, p0), stats.binom.sf(k - 1, n, p0)))
    return float(stats.binom.pmf(k[pval < alpha], n, p1).sum())


def n_single_ball_exact(p1: float, p0: float = 0.1, alpha: float = 0.05,
                        power: float = 0.8) -> int:
    """Menor n com poder exato ≥ `power` a partir do qual ele não cai mais abaixo
    (o poder exato oscila com n por ser discreto). Parte da fórmula normal."""
    n = n_single_ball(p1, p0, alpha, power)
    # estabilidade: n e os 20 seguintes devem atingir o poder
    while any(exact_power_single(n + j, p1, alpha, p0) < power for j in range(21)):
        n += 1
    return n


def simulated_power_single(n: int, p1: float, alpha: float, reps: int, seed: int,
                           p0: float = 0.1) -> float:
    """Poder do teste binomial bilateral exato por simulação (confere a fórmula)."""
    rng = np.random.default_rng(seed)
    k = rng.binomial(n, p1, size=reps)
    lo = stats.binom.cdf(k, n, p0)
    hi = stats.binom.sf(k - 1, n, p0)
    return float((np.minimum(1, 2 * np.minimum(lo, hi)) < alpha).mean())


def gumbel_weighted_draws(n: int, log_w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """n sorteios de 6 sem reposição com pesos (truque de Gumbel-top-k), dezenas 1..60.

    Em blocos de GUMBEL_CHUNK sorteios: a matriz de chaves n×60 inteira ocuparia
    ~1 GB com n = 2 milhões. O gerador produz a mesma sequência com ou sem blocos,
    então o resultado é idêntico.
    """
    out = np.empty((n, 6), dtype=np.intp)
    for s in range(0, n, GUMBEL_CHUNK):
        m = min(GUMBEL_CHUNK, n - s)
        keys = log_w + rng.gumbel(size=(m, 60))
        out[s:s + m] = np.argpartition(-keys, 6, axis=1)[:, :6] + 1
    return out


GUMBEL_CHUNK = 10_000


def calibrate_weights(target: np.ndarray, seed: int, n: int = 200_000, iters: int = 6) -> np.ndarray:
    """Ajusta log-pesos para as probabilidades de inclusão baterem com `target` (soma 6)."""
    rng = np.random.default_rng(seed)
    log_w = np.log(target)
    for _ in range(iters):
        # Em blocos, para não montar uma matriz n×60 de uma vez (~100 MB com n = 200 mil).
        # O gerador produz a mesma sequência de números com ou sem blocos.
        counts = np.zeros(60)
        for start in range(0, n, CALIB_CHUNK):
            counts += frequencies(gumbel_weighted_draws(min(CALIB_CHUNK, n - start), log_w, rng))
        log_w += np.log(target / (counts / n))
    return log_w


CALIB_CHUNK = 10_000


def s_statistic(dev_a: np.ndarray, freq_b: np.ndarray, m: int) -> np.ndarray:
    """S = Σᵢ (fᵢᴬ − eᴬ)(fᵢᴮ − eᴮ); aceita freq_b com várias linhas."""
    return (freq_b - 0.1 * m) @ dev_a


def s_null_sd(dev_a: np.ndarray, m: int) -> float:
    """DP exato de S sob o nulo: Cov(fᴮ) = M·0,09·(60/59)·(I − J/60) e Σ dev_a = 0."""
    return float(np.sqrt(m * 0.09 * 60 / 59 * (dev_a**2).sum()))


def power_s_test(dev_a: np.ndarray, log_w: np.ndarray, m: int, reps: int,
                 rng: np.random.Generator, alpha: float = 0.05) -> float:
    """Poder do teste S unilateral (crítico normal) quando B segue os pesos `log_w`."""
    crit = stats.norm.isf(alpha) * s_null_sd(dev_a, m)
    s = np.empty(reps)
    for r in range(reps):
        s[r] = s_statistic(dev_a, frequencies(gumbel_weighted_draws(m, log_w, rng)), m)
    return float((s > crit).mean())
