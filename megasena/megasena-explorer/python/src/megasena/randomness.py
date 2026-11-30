"""Testes de aleatoriedade da etapa 3: por dezena, ponto de mudança, pares e
dependência serial. Parâmetros pré-registrados em `reports/hipoteses.md`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

from . import theory
from .descriptive import frequencies, presence
from .simulation import simulate_draws

# ---------------------------------------------------------------- correções


def bonferroni(p: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.asarray(p) * len(p))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """q-valores de BH (p ajustados, step-up)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


# ---------------------------------------------------------------- por dezena


def wilson_ci(count, n, z: float = 1.959964):
    """IC de Wilson para proporção (aceita arrays)."""
    count = np.asarray(count, dtype=float)
    p = count / n
    den = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return center - half, center + half


def per_ball_table(d: np.ndarray) -> pd.DataFrame:
    """p̂, Wilson, z binomial, p bilateral, Bonferroni e BH para as 60 dezenas."""
    n = len(d)
    f = frequencies(d)
    lo, hi = wilson_ci(f, n)
    z = (f - 0.1 * n) / np.sqrt(n * 0.09)
    p = np.array([stats.binomtest(int(k), n, 0.1).pvalue for k in f])
    return pd.DataFrame({
        "dezena": np.arange(1, 61), "n": n, "count": f, "p_hat": f / n,
        "ci_lo": lo, "ci_hi": hi, "z": z, "p": p,
        "p_bonf": bonferroni(p), "q_bh": benjamini_hochberg(p),
    })


# ---------------------------------------------------------------- ponto de mudança


def cusum_paths(m: np.ndarray) -> np.ndarray:
    """Aₜ − t·S/n para t = 1..n−1, por coluna (matriz (n−1)×k)."""
    n = len(m)
    a = np.cumsum(m, axis=0)[:-1]
    t = np.arange(1, n)[:, None]
    return a - t * m.sum(axis=0) / n


def pettitt_u(x: np.ndarray) -> np.ndarray:
    """Estatística de Pettitt Uₜ = Σ_{i≤t} Σ_{j>t} sign(xᵢ − xⱼ), força bruta (testes)."""
    n = len(x)
    s = np.sign(x[:, None] - x[None, :])
    return np.array([s[:t, t:].sum() for t in range(1, n)])


@dataclass(frozen=True)
class ChangePointBall:
    table: pd.DataFrame  # dezena, K, t_hat (concurso), p_perm, p_kolmogorov, q_bh
    paths: np.ndarray  # (n−1)×60


def changepoint_per_ball(d: np.ndarray, first_concurso: int = 1, perms: int = 2000,
                         seed: int = 301) -> ChangePointBall:
    """CUSUM (≡ Pettitt para série binária) por dezena, p por permutação dos concursos."""
    m = presence(d).astype(np.int32)
    n = len(m)
    paths = cusum_paths(m)
    k_obs = np.abs(paths).max(axis=0)
    t_hat = np.abs(paths).argmax(axis=0) + 1  # nº de concursos antes da mudança
    rng = np.random.default_rng(seed)
    exceed = np.zeros(60)
    for _ in range(perms):
        k_null = np.abs(cusum_paths(m[rng.permutation(n)])).max(axis=0)
        exceed += k_null >= k_obs
    p_perm = (exceed + 1) / (perms + 1)
    phat = m.mean(axis=0)
    p_kol = stats.kstwobign.sf(k_obs / np.sqrt(n * phat * (1 - phat)))
    table = pd.DataFrame({
        "dezena": np.arange(1, 61), "K": k_obs,
        "t_hat": t_hat, "concurso_mudanca": first_concurso + t_hat,
        "p_perm": p_perm, "p_kolmogorov": p_kol, "q_bh": benjamini_hochberg(p_perm),
    })
    return ChangePointBall(table, paths)


def _multivariate_profile(m: np.ndarray, lo: int, hi: int) -> np.ndarray:
    n = len(m)
    s = m.sum(axis=0)
    a = np.cumsum(m, axis=0)[lo - 1:hi]
    t = np.arange(lo, hi + 1)[:, None]
    dev = a - t * s / n
    var = t * (s / n) * (1 - s / n) * (n - t) / (n - 1)
    return (dev**2 / var).sum(axis=1)


@dataclass(frozen=True)
class ChangePointMulti:
    stat: float
    t_hat: int  # nº de concursos antes da mudança
    concurso_mudanca: int  # primeiro concurso do novo regime
    p_perm: float
    profile_t: np.ndarray
    profile: np.ndarray


def changepoint_multivariate(d: np.ndarray, first_concurso: int = 1, perms: int = 1000,
                             seed: int = 302, trim: float = 0.05) -> ChangePointMulti:
    """max_t Σᵢ (Aᵢₜ − tSᵢ/n)² / Var_hiper, p por permutação da ordem dos concursos."""
    m = presence(d).astype(np.int32)
    n = len(m)
    lo, hi = int(np.ceil(trim * n)), int(np.floor((1 - trim) * n))
    prof = _multivariate_profile(m, lo, hi)
    stat = float(prof.max())
    t_hat = lo + int(prof.argmax())
    rng = np.random.default_rng(seed)
    null = np.array([_multivariate_profile(m[rng.permutation(n)], lo, hi).max()
                     for _ in range(perms)])
    p = float(((null >= stat).sum() + 1) / (perms + 1))
    return ChangePointMulti(stat, t_hat, first_concurso + t_hat, p,
                            np.arange(lo, hi + 1), prof)


# ---------------------------------------------------------------- pares e trincas

P_PAIR = comb(58, 4) / theory.TOTAL_COMBINATIONS  # 1/118
P_TRIPLE = comb(57, 3) / theory.TOTAL_COMBINATIONS  # 1/1711
_PAIRS = np.array(list(combinations(range(60), 2)))
_TRIPLE_IDX = np.array(list(combinations(range(6), 3)))


def pair_counts(d: np.ndarray) -> np.ndarray:
    """Contagem dos 1.770 pares, na ordem de `combinations(range(60), 2)`."""
    m = presence(d).astype(np.int32)
    c = m.T @ m
    return c[_PAIRS[:, 0], _PAIRS[:, 1]]


def triple_counts(d: np.ndarray) -> np.ndarray:
    """Contagem das trincas que aparecem (bincount sobre código i·3600 + j·60 + k)."""
    s = np.sort(d, axis=1) - 1
    t = s[:, _TRIPLE_IDX]  # n×20×3
    code = t[..., 0] * 3600 + t[..., 1] * 60 + t[..., 2]
    return np.bincount(code.ravel(), minlength=216000)


def _binom_two_sided(k: np.ndarray, n: int, p: float) -> np.ndarray:
    lo = stats.binom.cdf(k, n, p)
    hi = stats.binom.sf(k - 1, n, p)
    return np.minimum(1.0, 2 * np.minimum(lo, hi))


@dataclass(frozen=True)
class PairsResult:
    table: pd.DataFrame
    chi2: float
    chi2_p: float
    triple_max: int
    triple_max_p: float
    null_chi2: np.ndarray
    null_triple_max: np.ndarray


def pairs_test(d: np.ndarray, reps: int = 1000, seed: int = 304) -> PairsResult:
    n = len(d)
    c = pair_counts(d)
    e = n * P_PAIR
    p = _binom_two_sided(c, n, P_PAIR)
    f = frequencies(d)
    e_cond = f[_PAIRS[:, 0]] * f[_PAIRS[:, 1]] / n * (P_PAIR / 0.01)
    table = pd.DataFrame({
        "a": _PAIRS[:, 0] + 1, "b": _PAIRS[:, 1] + 1, "count": c, "expected": e,
        "expected_cond": e_cond, "p": p, "p_bonf": bonferroni(p), "q_bh": benjamini_hochberg(p),
    })
    chi2 = float(((c - e) ** 2 / e).sum())
    tmax = int(triple_counts(d).max())
    rng = np.random.default_rng(seed)
    null_chi2 = np.empty(reps)
    null_tmax = np.empty(reps, dtype=int)
    for r in range(reps):
        sim = simulate_draws(n, rng)
        null_chi2[r] = ((pair_counts(sim) - e) ** 2 / e).sum()
        null_tmax[r] = triple_counts(sim).max()
    return PairsResult(
        table, chi2, float(((null_chi2 >= chi2).sum() + 1) / (reps + 1)),
        tmax, float(((null_tmax >= tmax).sum() + 1) / (reps + 1)), null_chi2, null_tmax,
    )


def swap_chain(d: np.ndarray, samples: int, thin: int, seed: int, burn: int | None = None):
    """Gera históricos com as mesmas frequências por dezena e 6 dezenas por concurso.

    Cadeia de trocas "em tabuleiro": escolhe dois concursos r1 ≠ r2, uma dezena
    a ∈ r1∖r2 e uma b ∈ r2∖r1 e troca. Preserva exatamente as margens; a
    distribuição estacionária é uniforme sobre as matrizes 0/1 com essas margens.
    Produz `samples` estados, separados por `thin` trocas, após `burn` trocas.
    """
    rng = np.random.default_rng(seed)
    rows = [set(r) for r in d.tolist()]
    n = len(rows)
    burn = thin * 5 if burn is None else burn

    def step():
        r1, r2 = rng.integers(n, size=2)
        if r1 == r2:
            return
        only1 = list(rows[r1] - rows[r2])
        only2 = list(rows[r2] - rows[r1])
        if not only1:
            return
        a = only1[rng.integers(len(only1))]
        b = only2[rng.integers(len(only2))]
        rows[r1].remove(a); rows[r1].add(b)
        rows[r2].remove(b); rows[r2].add(a)

    for _ in range(burn):
        step()
    for _ in range(samples):
        for _ in range(thin):
            step()
        yield np.array([sorted(r) for r in rows])


# ---------------------------------------------------------------- dependência serial

OVERLAP_VAR = 6 * 0.1 * 0.9 * 54 / 59  # hipergeométrica(60, 6, 6)


def overlap_by_lag(d: np.ndarray, lags=range(1, 11)) -> pd.DataFrame:
    """Sobreposição média entre t e t+L contra 0,6, com z e Bonferroni."""
    m = presence(d)
    rows = []
    for lag in lags:
        o = (m[lag:] & m[:-lag]).sum(axis=1)
        z = (o.mean() - 0.6) / np.sqrt(OVERLAP_VAR / len(o))
        rows.append({"lag": lag, "n": len(o), "mean": o.mean(), "z": z,
                     "p": 2 * stats.norm.sf(abs(z))})
    df = pd.DataFrame(rows)
    df["p_bonf"] = bonferroni(df["p"].to_numpy())
    return df


def runs_test(x: np.ndarray) -> tuple[int, float, float]:
    """Wald–Wolfowitz para série binária: (nº de sequências, z, p bilateral)."""
    x = np.asarray(x, dtype=bool)
    n = len(x)
    n1 = x.sum()
    n0 = n - n1
    runs = 1 + int((x[1:] != x[:-1]).sum())
    mu = 1 + 2 * n1 * n0 / n
    var = 2 * n1 * n0 * (2 * n1 * n0 - n) / (n**2 * (n - 1))
    z = (runs - mu) / np.sqrt(var)
    return runs, float(z), float(2 * stats.norm.sf(abs(z)))


def runs_per_ball(d: np.ndarray) -> pd.DataFrame:
    m = presence(d)
    rows = [dict(zip(("runs", "z", "p"), runs_test(m[:, j])), dezena=j + 1) for j in range(60)]
    df = pd.DataFrame(rows)[["dezena", "runs", "z", "p"]]
    df["q_bh"] = benjamini_hochberg(df["p"].to_numpy())
    return df
