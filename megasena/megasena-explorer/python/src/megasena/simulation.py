"""Simulações nulas em NumPy (sorteio uniforme de 6 entre 60).

Migrado de `analises_iniciais/02_exploracao.py` e `02c_simulacoes_frequencia.py`.
Referência de NumPy para o benchmark contra o motor Go da etapa 4.
Toda função recebe uma seed explícita.
"""

from __future__ import annotations

import numpy as np


def simulate_draws(n: int, rng: np.random.Generator) -> np.ndarray:
    """N sorteios uniformes de 6 entre 60, dezenas 1..60 (não ordenadas)."""
    return np.argpartition(rng.random((n, 60)), 6, axis=1)[:, :6] + 1


def simulate_frequencies(n: int, reps: int, seed: int) -> np.ndarray:
    """Matriz reps×60 de frequências sob o nulo."""
    rng = np.random.default_rng(seed)
    out = np.empty((reps, 60), dtype=np.int64)
    for r in range(reps):
        out[r] = np.bincount(simulate_draws(n, rng).ravel(), minlength=61)[1:]
    return out


def chi2_stat(freq: np.ndarray, n: int) -> np.ndarray:
    """Σ(f−e)²/e por linha (aceita vetor ou matriz)."""
    e = n * 0.1
    return ((freq - e) ** 2 / e).sum(axis=-1)


def p_value_upper(observed: float, null: np.ndarray) -> float:
    """p de Monte Carlo unilateral superior, com +1 (nunca zero)."""
    return float(((null >= observed).sum() + 1) / (len(null) + 1))


def null_chi2(n: int, reps: int, seed: int) -> np.ndarray:
    return chi2_stat(simulate_frequencies(n, reps, seed), n)


def null_amplitude(n: int, reps: int, seed: int) -> np.ndarray:
    """Distribuição nula de max−min das frequências."""
    f = simulate_frequencies(n, reps, seed)
    return f.max(axis=1) - f.min(axis=1)
