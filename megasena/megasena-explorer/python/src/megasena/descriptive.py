"""Estatística descritiva observada × teórica (etapa 2).

Migrado de `analises_iniciais/02_exploracao.py`, `02b_eras.py` e
`02d_periodo_recente.py`. Todas as funções recebem a matriz N×6 de dezenas
(ver :func:`megasena.io.draws`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from . import theory


def frequencies(d: np.ndarray) -> np.ndarray:
    """Contagem de cada dezena 1..60 (índice 0 = dezena 1)."""
    return np.bincount(d.ravel(), minlength=61)[1:]


def presence(d: np.ndarray) -> np.ndarray:
    """Matriz booleana N×60: a dezena j+1 saiu no concurso i."""
    m = np.zeros((len(d), 60), dtype=bool)
    m[np.arange(len(d))[:, None], d - 1] = True
    return m


def z_scores(d: np.ndarray) -> np.ndarray:
    """z por dezena com a variância binomial exata N·p·(1−p).

    A contagem de uma dezena isolada é Binomial(N, 0,1). O fator 60/59 usado
    em `02b_eras.py` vale só para a soma do qui², não para uma dezena.
    """
    n = len(d)
    e = n * 0.1
    return (frequencies(d) - e) / np.sqrt(e * 0.9)


def wald_ci(count: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """IC de Wald para uma proporção (o usado na etapa 2)."""
    p = count / n
    h = z * np.sqrt(p * (1 - p) / n)
    return p - h, p + h


def bonferroni_z(m: int = 60, alpha: float = 0.05) -> float:
    """Limiar bilateral de |z| com correção de Bonferroni para m testes."""
    return float(stats.norm.isf(alpha / (2 * m)))


@dataclass(frozen=True)
class Chi2Result:
    stat: float
    p_naive: float  # scipy.stats.chisquare, supõe variância de Poisson
    p_scaled: float  # corrigido por theory.chi2_scale(); comparar com o simulado


def chi2_uniform(d: np.ndarray) -> Chi2Result:
    """Qui² das frequências contra o esperado N·0,1."""
    f = frequencies(d)
    stat, p_naive = stats.chisquare(f)
    p_scaled = stats.chi2.sf(stat / theory.chi2_scale(), df=59)
    return Chi2Result(float(stat), float(p_naive), float(p_scaled))


def odd_counts(d: np.ndarray) -> np.ndarray:
    """Quantos concursos com 0..6 ímpares."""
    return np.bincount((d % 2).sum(axis=1), minlength=7)


def low_counts(d: np.ndarray) -> np.ndarray:
    """Quantos concursos com 0..6 dezenas baixas (1–30)."""
    return np.bincount((d <= 30).sum(axis=1), minlength=7)


def split_test_p(counts: np.ndarray) -> float:
    """Qui² de aderência de ímpares/baixos contra a hipergeométrica."""
    expected = np.array([float(p) for p in theory.odd_distribution()]) * counts.sum()
    return float(stats.chisquare(counts, expected).pvalue)


def sums(d: np.ndarray) -> np.ndarray:
    return d.sum(axis=1)


def sum_ks_distance(d: np.ndarray) -> float:
    """Distância KS entre a CDF empírica da soma e a CDF exata."""
    s_obs = sums(d)
    values, p = theory.sum_pmf()
    cdf_teo = np.cumsum(p)
    cdf_obs = np.searchsorted(np.sort(s_obs), values, side="right") / len(s_obs)
    return float(np.abs(cdf_obs - cdf_teo).max())


def ks_critical(n: int, alpha_coef: float = 1.36) -> float:
    """Valor crítico aproximado de KS a 5% (1,36/√n; conservador para dados discretos)."""
    return alpha_coef / np.sqrt(n)


def has_consecutive(d: np.ndarray) -> np.ndarray:
    """Concurso tem ≥1 par de dezenas consecutivas (d deve estar ordenada)."""
    return (np.diff(d, axis=1) == 1).any(axis=1)


def consecutive_test(d: np.ndarray) -> tuple[float, float]:
    """(proporção observada, p binomial bilateral contra a teoria)."""
    c = has_consecutive(d)
    p0 = float(theory.p_any_consecutive())
    return float(c.mean()), float(stats.binomtest(int(c.sum()), len(c), p0).pvalue)


def repeats_with_previous(d: np.ndarray) -> np.ndarray:
    """Número de dezenas em comum com o concurso anterior (tamanho N−1)."""
    m = presence(d)
    return (m[1:] & m[:-1]).sum(axis=1)


def repeat_test(d: np.ndarray) -> float:
    """Qui² das repetições agrupando 3+ (as caudas têm esperado minúsculo)."""
    rep = repeats_with_previous(d)
    obs = np.bincount(rep, minlength=7)
    teo = [float(p) for p in theory.repeat_distribution()]
    obs_g = np.append(obs[:3], obs[3:].sum())
    exp_g = np.append(teo[:3], sum(teo[3:])) * len(rep)
    return float(stats.chisquare(obs_g, exp_g).pvalue)


def gaps(d: np.ndarray) -> np.ndarray:
    """Intervalos completos entre aparições de cada dezena, concatenados.

    Exclui o trecho antes da primeira aparição e o atraso em aberto no fim
    (ambos censurados), como na etapa 2.
    """
    m = presence(d)
    out = [np.diff(np.flatnonzero(m[:, j])) for j in range(60)]
    return np.concatenate(out)


def current_delays(d: np.ndarray) -> np.ndarray:
    """Concursos desde a última aparição de cada dezena (0 = saiu no último)."""
    m = presence(d)
    n = len(d)
    last = np.array([np.flatnonzero(m[:, j])[-1] for j in range(60)])
    return n - 1 - last


def spearman_between(d_a: np.ndarray, d_b: np.ndarray):
    """Spearman entre os vetores de frequência de dois trechos."""
    return stats.spearmanr(frequencies(d_a), frequencies(d_b))


def backtest_top_k(d: np.ndarray, start: int, hot: bool = True, k: int = 6,
                   ties: str = "fractional") -> np.ndarray:
    """Acertos por concurso apostando nas k dezenas mais (ou menos) frequentes.

    Para cada t em [start, N−1), usa as frequências dos concursos 0..t−1 e
    conta acertos no concurso t. O limite N−1 reproduz o script original, que
    deixa o último concurso de fora.

    Empates na fronteira da k-ésima colocada (36% dos concursos no histórico)
    são tratados por `ties`:

    - ``"fractional"`` (padrão): valor esperado sob desempate uniforme. As
      dezenas acima da fronteira contam inteiras; as v vagas restantes se
      dividem entre as m empatadas, cada uma com peso v/m. Determinístico e
      sem favorecer nenhuma dezena.
    - ``"low_first"``: desempate estável, a menor dezena primeiro (arbitrário,
      só para comparação).
    """
    m = presence(d)
    cum = np.cumsum(m, axis=0)
    hits = np.empty(len(d) - 1 - start, dtype=float)
    for i, t in enumerate(range(start, len(d) - 1)):
        score = cum[t - 1] if hot else -cum[t - 1]
        if ties == "low_first":
            hits[i] = m[t, np.argsort(-score, kind="stable")[:k]].sum()
        elif ties == "fractional":
            boundary = np.sort(score)[::-1][k - 1]
            above = score > boundary
            tied = score == boundary
            slots = k - above.sum()
            hits[i] = m[t, above].sum() + slots * m[t, tied].sum() / tied.sum()
        else:
            raise ValueError(f"ties desconhecido: {ties!r}")
    return hits
