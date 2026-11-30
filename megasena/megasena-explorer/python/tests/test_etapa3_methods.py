"""Testes dos métodos da etapa 3 em dados sintéticos com resposta conhecida."""

import numpy as np
import pytest
from scipy import stats

from megasena import bayes, forecast, power
from megasena import randomness as rd
from megasena.descriptive import frequencies, presence
from megasena.simulation import simulate_draws


def uniform(n, seed):
    return np.sort(simulate_draws(n, np.random.default_rng(seed)), axis=1)


def test_bh_known_example():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(rd.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
    assert np.allclose(rd.bonferroni(p), [0.04, 0.16, 0.12, 0.02])


def test_wilson_known_value():
    lo, hi = rd.wilson_ci(50, 100)
    assert (lo, hi) == (pytest.approx(0.4038, abs=1e-4), pytest.approx(0.5962, abs=1e-4))


def test_pettitt_equals_n_times_cusum():
    x = np.random.default_rng(0).random(80) < 0.1
    u = rd.pettitt_u(x.astype(int))
    c = rd.cusum_paths(x.astype(int)[:, None])[:, 0]
    assert np.allclose(u, len(x) * c)


def test_changepoint_detects_planted_shift():
    """Dezena 1 passa a sair 25% a partir do concurso 600."""
    rng = np.random.default_rng(1)
    d = simulate_draws(1200, rng)
    w = np.zeros(60); w[0] = np.log(3.2)
    d[600:] = power.gumbel_weighted_draws(600, w, rng)
    d = np.sort(d, axis=1)
    cp = rd.changepoint_per_ball(d, perms=300, seed=2)
    row = cp.table.iloc[0]
    # p de permutação no piso 1/(perms+1); com BH×60 o q fica limitado pela resolução
    assert row.p_perm == pytest.approx(1 / 301)
    assert row.p_kolmogorov < 1e-10
    assert cp.table.p_perm.idxmin() == 0
    assert abs(row.t_hat - 600) < 60
    mv = rd.changepoint_multivariate(d, perms=200, seed=3)
    assert mv.p_perm < 0.01 and abs(mv.t_hat - 600) < 60


def test_changepoint_null_is_calm():
    cp = rd.changepoint_per_ball(uniform(800, 4), perms=300, seed=5)
    assert cp.table.p_perm.between(0, 1).all()
    assert (cp.table.q_bh > 0.05).all()
    # permutação e Kolmogorov devem concordar aproximadamente
    assert np.corrcoef(cp.table.p_perm, cp.table.p_kolmogorov)[0, 1] > 0.9


def test_swap_chain_preserves_margins_and_mixes():
    d = uniform(300, 15)
    f0 = frequencies(d)
    states = list(rd.swap_chain(d, samples=3, thin=3000, seed=16))
    for s in states:
        assert (np.sort(s, axis=1) == s).all()
        assert all(len(set(r)) == 6 for r in s)
        assert (frequencies(s) == f0).all()
    # a cadeia se afasta do estado inicial
    assert (presence(states[-1]) != presence(d)).sum() > 1000


def test_swap_chain_pair_null_matches_uniform_when_margins_flat():
    """Com marginais próximas de uniformes, o nulo condicional ≈ nulo incondicional."""
    d = uniform(1500, 17)
    e = 1500 * rd.P_PAIR
    chi = [((rd.pair_counts(s) - e) ** 2 / e).sum()
           for s in rd.swap_chain(d, samples=60, thin=8000, seed=18)]
    unc = [((rd.pair_counts(uniform(1500, 100 + i)) - e) ** 2 / e).sum() for i in range(60)]
    assert np.mean(chi) == pytest.approx(np.mean(unc), rel=0.05)


def test_overlap_variance():
    d = uniform(40_000, 6)
    m = presence(d)
    o = (m[1:] & m[:-1]).sum(axis=1)
    assert o.mean() == pytest.approx(0.6, abs=0.01)
    assert o.var() == pytest.approx(rd.OVERLAP_VAR, rel=0.03)


def test_runs_test_extremes():
    alt = np.tile([0, 1], 50)
    runs, z, p = rd.runs_test(alt)
    assert runs == 100 and z > 0 and p < 1e-10
    block = np.r_[np.zeros(50), np.ones(50)]
    runs, z, p = rd.runs_test(block)
    assert runs == 2 and z < 0 and p < 1e-10


def test_pair_and_triple_counts():
    d = np.array([[1, 2, 3, 4, 5, 6], [1, 2, 7, 8, 9, 10]])
    c = rd.pair_counts(d)
    assert c.sum() == 30 and c.max() == 2 and len(c) == 1770
    t = rd.triple_counts(d)
    assert t.sum() == 40 and t.max() == 1
    assert rd.P_PAIR == pytest.approx(1 / 118)
    assert rd.P_TRIPLE == pytest.approx(1 / 1711)


def test_bayes_null_and_planted():
    fit0 = bayes.fit(uniform(3000, 7))
    assert fit0.tau < 0.006
    rng = np.random.default_rng(8)
    true_p = np.clip(0.1 + rng.normal(0, 0.015, 60), 0.05, 0.15)
    true_p *= 6 / true_p.sum()
    lw = power.calibrate_weights(true_p, seed=9, n=100_000)
    d = power.gumbel_weighted_draws(20_000, lw, rng)
    fit1 = bayes.fit(d)
    assert fit1.tau == pytest.approx(np.std(true_p), rel=0.15)
    assert np.isclose(fit1.posterior_mean().sum(), 6)


def test_walk_forward_shapes_and_null():
    d = uniform(900, 10)
    wf = forecast.walk_forward(d)
    assert wf.pred.shape == wf.obs.shape == (400, 60)
    # num histórico uniforme o modelo não deve ganhar do nulo de forma relevante
    assert wf.delta_log_loss < 5e-4
    assert wf.log_loss(0.1) == pytest.approx(forecast.LL_NULL, rel=0.03)


def test_power_formula_vs_exact_and_simulation():
    """A fórmula normal é otimista (~76% de poder real com o teste exato);
    o n exato atinge 80%, e a simulação concorda com o cálculo exato."""
    n = power.n_single_ball(0.13)
    exact = power.exact_power_single(n, 0.13, 0.05)
    sim = power.simulated_power_single(n, 0.13, 0.05, reps=20_000, seed=11)
    assert sim == pytest.approx(exact, abs=0.01)
    assert 0.7 < exact < 0.8
    n_ex = power.n_single_ball_exact(0.13)
    assert n_ex > n
    assert power.exact_power_single(n_ex, 0.13, 0.05) >= 0.8


def test_calibrated_weights_and_s_null_sd():
    target = np.full(60, 0.1); target[9] = 0.13; target[25] = 0.07
    lw = power.calibrate_weights(target, seed=12, n=200_000)
    rng = np.random.default_rng(13)
    incl = frequencies(power.gumbel_weighted_draws(300_000, lw, rng)) / 300_000
    assert np.abs(incl - target).max() < 0.002
    dev_a = rng.normal(0, 10, 60); dev_a -= dev_a.mean()
    freq_b = np.array([frequencies(simulate_draws(300, rng)) for _ in range(4000)])
    s = power.s_statistic(dev_a, freq_b, 300)
    assert s.std() == pytest.approx(power.s_null_sd(dev_a, 300), rel=0.05)
    assert abs(s.mean()) < 3 * power.s_null_sd(dev_a, 300) / np.sqrt(4000)
