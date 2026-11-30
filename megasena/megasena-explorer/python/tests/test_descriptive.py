"""Etapa 2: reproduz os números da seção "Resultados das etapas 1–2" do CLAUDE.md.

Tolerâncias = arredondamento usado no CLAUDE.md.
"""

import numpy as np
import pytest

from megasena import descriptive as ds


def test_odd(d):
    obs = ds.odd_counts(d)
    assert obs[3] / len(d) == pytest.approx(0.308, abs=5e-4)
    assert ds.split_test_p(obs) == pytest.approx(0.20, abs=0.005)


def test_low(d):
    assert ds.split_test_p(ds.low_counts(d)) == pytest.approx(0.30, abs=0.005)


def test_sum(d):
    s = ds.sums(d)
    assert s.mean() == pytest.approx(183.03, abs=0.005)
    assert s.std() == pytest.approx(39.94, abs=0.005)
    assert ds.sum_ks_distance(d) == pytest.approx(0.011, abs=5e-4)
    assert ds.ks_critical(len(d)) == pytest.approx(0.024, abs=5e-4)


def test_consecutive(d):
    obs, p = ds.consecutive_test(d)
    assert obs == pytest.approx(0.4203, abs=5e-5)
    assert p == pytest.approx(0.94, abs=0.005)


def test_repeat(d):
    rep = ds.repeats_with_previous(d)
    assert (rep == 0).mean() == pytest.approx(0.519, abs=5e-4)
    assert ds.repeat_test(d) == pytest.approx(0.065, abs=5e-4)


def test_repeat_308_309(df, d):
    rep = ds.repeats_with_previous(d)
    assert rep.max() == 5
    i = int(np.flatnonzero(rep == 5)[0])
    assert df["Concurso"].iloc[[i, i + 1]].tolist() == [308, 309]


def test_gaps(d):
    g = ds.gaps(d)
    assert g.mean() == pytest.approx(9.97, abs=0.005)
    assert np.median(g) == 7
    assert (g >= 30).mean() == pytest.approx(0.0473, abs=5e-5)
    assert g.max() == 109


def test_current_delay(d):
    delays = ds.current_delays(d)
    assert int(np.argmax(delays)) + 1 == 26
    assert delays.max() == 44


def test_frequency_extremes(d):
    f = ds.frequencies(d)
    n = len(d)
    assert n * 0.1 == pytest.approx(309.1)
    assert (f[9], f[25]) == (365, 250)
    assert f.max() == 365 and f.min() == 250
    assert f[9] / n == pytest.approx(0.1181, abs=5e-5)
    assert f[25] / n == pytest.approx(0.0809, abs=5e-5)
    lo, hi = ds.wald_ci(int(f[9]), n)
    assert (lo, hi) == (pytest.approx(0.1067, abs=5e-5), pytest.approx(0.1295, abs=5e-5))
    z = ds.z_scores(d)
    assert z[9] == pytest.approx(3.35, abs=0.005)
    assert z[25] == pytest.approx(-3.54, abs=0.005)
    assert f.max() - f.min() == 115


def test_bonferroni_threshold():
    assert ds.bonferroni_z(60) == pytest.approx(3.34, abs=0.005)


def test_chi2_total(d):
    r = ds.chi2_uniform(d)
    assert r.stat == pytest.approx(84.3, abs=0.05)
    # p ingênuo (o que está em resultados_etapa2.json) é conservador
    assert r.p_naive == pytest.approx(0.017, abs=5e-4)
    # p corrigido deve concordar com o simulado (≈ 0,004)
    assert r.p_scaled == pytest.approx(0.004, abs=0.0015)


def test_chi2_halves(d):
    assert ds.chi2_uniform(d[:1545]).stat == pytest.approx(57.5, abs=0.05)
    assert ds.chi2_uniform(d[1545:]).stat == pytest.approx(99.9, abs=0.05)


def test_spearman_halves(d):
    assert ds.spearman_between(d[:1545], d[1545:]).statistic == pytest.approx(0.01, abs=0.005)


def test_spearman_quarters(d):
    r = ds.spearman_between(d[1545:2318], d[2318:])
    assert r.statistic == pytest.approx(0.52, abs=0.005)
    assert r.pvalue == pytest.approx(2e-5, rel=0.5)


def test_ball_10_in_both_recent_quarters(d):
    for part in (d[1545:2318], d[2318:]):
        assert ds.frequencies(part)[9] / len(part) == pytest.approx(0.13, abs=0.005)


def test_hot_cold_backtest(d):
    """Valores revistos na etapa 0: o 0,606/0,575 original dependia do desempate."""
    assert ds.backtest_top_k(d, 500, hot=True).mean() == pytest.approx(0.602, abs=5e-4)
    assert ds.backtest_top_k(d, 500, hot=False).mean() == pytest.approx(0.574, abs=5e-4)


def test_backtest_depends_on_tie_rule(d):
    """Documenta a sensibilidade: com 'menor dezena primeiro' o resultado muda."""
    assert ds.backtest_top_k(d, 500, hot=True, ties="low_first").mean() == pytest.approx(0.5996, abs=5e-4)
    assert ds.backtest_top_k(d, 500, hot=False, ties="low_first").mean() == pytest.approx(0.571, abs=5e-4)


def test_fractional_equals_mean_of_random_tie_breaks():
    """O método fracionário é a média exata sobre desempates aleatórios."""
    rng = np.random.default_rng(3)
    d = np.sort(np.argpartition(rng.random((120, 60)), 6, axis=1)[:, :6] + 1, axis=1)
    frac = ds.backtest_top_k(d, 20, hot=True)
    m = ds.presence(d)
    cum = np.cumsum(m, axis=0)
    reps = 4000
    acc = np.zeros(len(frac))
    for _ in range(reps):
        for i, t in enumerate(range(20, len(d) - 1)):
            order = np.lexsort((rng.random(60), -cum[t - 1]))
            acc[i] += m[t, order[:6]].sum()
    assert np.abs(acc / reps - frac).max() < 0.05
