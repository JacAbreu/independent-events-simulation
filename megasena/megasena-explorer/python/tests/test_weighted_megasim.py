"""Modelo ponderado exato e integração com o motor Go (`megasim`)."""

import numpy as np
import pytest

from megasena import megasim, power, theory, weighted

go = pytest.mark.skipif(not megasim.available(), reason="Go indisponível")


def test_equal_weights_reduce_to_hypergeometric():
    w = np.ones(60)
    for k, h in [(6, 6), (6, 5), (6, 4), (8, 5)]:
        assert weighted.p_hits(range(1, k + 1), w, h) == pytest.approx(float(theory.p_hits(k, h)), rel=1e-10)


def test_set_probabilities_sum_to_one_small_check():
    """Soma sobre todos os conjuntos de um universo reduzido: pesos em 8 dezenas."""
    w = np.full(60, 1e-12)
    w[:8] = np.arange(1, 9)
    sets = np.array(list(__import__("itertools").combinations(range(8), 6)))
    assert weighted.set_probabilities(w, sets).sum() == pytest.approx(1, rel=1e-6)


def test_exact_matches_gumbel_simulation():
    rng = np.random.default_rng(0)
    lw = np.log(np.where(np.arange(60) < 6, 1.6, 1.0))
    d = power.gumbel_weighted_draws(400_000, lw, rng)
    hits = np.isin(d, np.arange(1, 7)).sum(axis=1)
    p4 = weighted.p_hits(range(1, 7), np.exp(lw), 4)
    assert (hits == 4).mean() == pytest.approx(p4, abs=4 * np.sqrt(p4 / 400_000))


@go
def test_megasim_matches_exact_uniform():
    bets = [[3, 14, 15, 27, 32, 58], list(range(1, 11))]
    n = 20_000_000
    h = megasim.hits_fixed(bets, n, seed=5)
    assert h.sum(axis=1).tolist() == [n, n]
    for b, k in ((0, 6), (1, 10)):
        for j in (3, 4, 5):
            p = float(theory.p_hits(k, j))
            assert abs(h[b, j] - n * p) < 4.5 * np.sqrt(n * p), (k, j)
    # contrato do CLAUDE.md: P(quadra) simples = 1/2.332,35
    assert n / h[0, 4] == pytest.approx(2332.35, rel=0.03)


@go
def test_megasim_matches_exact_weighted():
    w = np.where(np.arange(60) % 10 == 9, 1.5, 1.0)  # dezenas 10, 20, ..., 60 mais pesadas
    bet = [10, 20, 30, 40, 50, 60]
    n = 20_000_000
    h = megasim.hits_fixed([bet], n, seed=6, weights=w)[0]
    for j in (4, 5):
        p = weighted.p_hits(bet, w, j)
        assert abs(h[j] - n * p) < 4.5 * np.sqrt(n * p), j


@go
def test_megasim_weighted_matches_python_gumbel():
    """Pesos calibrados no Python dão a mesma distribuição de acertos no Go
    (Plackett-Luce) e no NumPy (Gumbel-top-6)."""
    target = np.full(60, 0.1); target[9] = 0.114; target[25] = 0.091
    target *= 6 / target.sum()
    lw = power.calibrate_weights(target, seed=7)
    bet = [10, 26, 1, 2, 3, 4]
    n = 2_000_000
    go_h = megasim.hits_fixed([bet], n, seed=8, weights=np.exp(lw))[0] / n
    d = power.gumbel_weighted_draws(n, lw, np.random.default_rng(9))
    py_h = np.bincount(np.isin(d, bet).sum(axis=1), minlength=7) / n
    for j in (0, 1, 2):
        se = np.sqrt(2 * py_h[j] * (1 - py_h[j]) / n)
        assert abs(go_h[j] - py_h[j]) < 4.5 * se, j


def test_guard_against_expensive_requests():
    with pytest.raises(ValueError):
        weighted.p_hits(range(1, 7), np.ones(60), 0)


@go
def test_megasim_reports_errors():
    with pytest.raises(RuntimeError, match="dezena 61"):
        megasim.run({"seed": 1, "draws": 10, "strategy": {"type": "fixed", "bets": [[1, 2, 3, 4, 5, 61]]}})
