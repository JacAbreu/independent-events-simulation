"""Probabilidades exatas: tabela "Referência teórica" do CLAUDE.md."""

from fractions import Fraction
from math import comb, sqrt

import numpy as np
import pytest

from megasena import theory


def test_total():
    assert theory.TOTAL_COMBINATIONS == 50_063_860


def test_prizes_simple_bet():
    assert theory.p_sena() == Fraction(1, 50_063_860)
    assert 1 / theory.p_quina() == pytest.approx(154_518, abs=0.5)
    assert 1 / theory.p_quadra() == pytest.approx(2_332.35, abs=0.005)


@pytest.mark.parametrize("k", range(6, 16))
def test_hits_distribution_sums_to_one(k):
    assert sum(theory.p_hits(k, j) for j in range(7)) == 1


def test_bigger_bets_equal_sum_of_simple_bets():
    """P(sena) com k dezenas = C(k,6) apostas simples."""
    for k in range(6, 16):
        assert theory.p_sena(k) == comb(k, 6) * theory.p_sena(6)


def test_odd_distribution():
    pct = [round(float(p) * 100, 2) for p in theory.odd_distribution()]
    assert pct == [1.19, 8.54, 23.81, 32.93, 23.81, 8.54, 1.19]
    assert sum(theory.odd_distribution()) == 1


def test_sum_distribution():
    counts = theory.sum_counts()
    assert sum(counts.values()) == theory.TOTAL_COMBINATIONS
    assert min(counts) == 21 and max(counts) == 345
    s, p = theory.sum_pmf()
    mean = (s * p).sum()
    assert mean == pytest.approx(183)
    assert theory.sum_mean() == 183
    assert sqrt((((s - mean) ** 2) * p).sum()) == pytest.approx(40.58, abs=0.005)
    assert sqrt(theory.sum_variance()) == pytest.approx(40.58, abs=0.005)
    assert theory.sum_quantile(0.5) == 183
    assert (theory.sum_quantile(0.25), theory.sum_quantile(0.75)) == (155, 211)
    assert (theory.sum_quantile(0.05), theory.sum_quantile(0.95)) == (116, 250)


def test_consecutive():
    assert float(theory.p_any_consecutive()) == pytest.approx(0.4209, abs=5e-5)


def test_consecutive_by_brute_force_small():
    """Fórmula C(n−k+1, k) conferida por enumeração num caso pequeno (6 de 15)."""
    from itertools import combinations
    no_cons = sum(1 for c in combinations(range(15), 6)
                  if all(b - a > 1 for a, b in zip(c, c[1:])))
    assert no_cons == comb(15 - 6 + 1, 6)


def test_repeat():
    assert float(theory.p_any_repeat()) == pytest.approx(0.4841, abs=5e-5)
    assert sum(theory.repeat_distribution()) == 1


def test_gaps():
    assert sum(g * theory.gap_pmf(g) for g in range(1, 2000)) == pytest.approx(10)
    assert theory.gap_median() == 7
    assert float(theory.gap_sf(30)) == pytest.approx(0.0471, abs=5e-5)
    assert theory.gap_sf(30) == Fraction(9, 10) ** 29


def test_chi2_scale_matches_simulation():
    """E[qui²] sob o nulo = 59·c ≈ 54, conferido por Monte Carlo."""
    from megasena.simulation import null_chi2
    sims = null_chi2(n=500, reps=2000, seed=1)
    assert sims.mean() == pytest.approx(59 * theory.chi2_scale(), rel=0.02)
    assert np.var(sims) == pytest.approx(2 * 59 * theory.chi2_scale() ** 2, rel=0.1)


def test_prize_counts_match_caixa_table():
    """Tabela de prêmios por aposta, site da Caixa consultado em 28/11/2026."""
    caixa = {  # dezenas: (acertou 6: sena, quina, quadra), (acertou 5: quina, quadra), (acertou 4: quadra)
        7: ((1, 6, 0), (2, 5), 3), 8: ((1, 12, 15), (3, 15), 6), 10: ((1, 24, 90), (5, 50), 15),
        15: ((1, 54, 540), (10, 225), 55), 20: ((1, 84, 1365), (15, 525), 120),
    }
    for k, (six, five, four) in caixa.items():
        assert tuple(theory.prize_counts(k, 6).values()) == six
        assert tuple(theory.prize_counts(k, 5).values())[1:] == five
        assert theory.prize_counts(k, 4)[4] == four
    for k in range(6, 21):  # preço = combinações de 6 × R$ 6,00
        assert theory.p_sena(k) * theory.TOTAL_COMBINATIONS == __import__("math").comb(k, 6)
