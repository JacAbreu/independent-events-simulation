import numpy as np

from megasena import preditiva, theory


def test_bayes_factor_penalizes_perfectly_even_counts():
    """Frequências idênticas (o mais justo possível): M1 nunca ganha de M0."""
    d = np.array([np.arange(6 * i, 6 * i + 6) % 60 + 1 for i in range(3000)])
    d.sort(axis=1)
    assert (preditiva.log_bf(d) < 1e-9).all()


def test_posterior_equals_prior_without_evidence():
    p_fair, post = preditiva.posterior(np.zeros((len(preditiva.TAUS), len(preditiva.AS))), 0.9)
    assert abs(p_fair - 0.9) < 1e-12 and abs(post.sum() - 1) < 1e-12


def test_strong_bias_is_detected():
    """Dezena 1 em 30% dos sorteios: P(justo) tem de despencar."""
    rng = np.random.default_rng(3)
    from megasena.power import gumbel_weighted_draws
    lw = np.zeros(60); lw[0] = np.log(3.5)
    d = np.sort(gumbel_weighted_draws(3000, lw, rng), axis=1)
    assert preditiva.p_fair_of(d) < 1e-6


def test_uniform_theta_gives_factor_one():
    th = np.full((3, 60), 1 / 60)
    for j in (5, 6):
        assert np.allclose(preditiva.bet_factors([3, 14, 15, 32, 47, 59], th, j), 1)
    big = preditiva.bet_factors(list(range(1, 21)), th, 5)  # 620 mil conjuntos
    from megasena import weighted
    if weighted.go_available():
        assert np.allclose(big, 1, rtol=1e-10)  # o motor Go calcula
    else:
        assert big is None  # caro demais em Python


def test_cli_runs(capsys):
    assert preditiva.main(["3", "14", "15", "32", "47", "59", "--amostras", "20"]) == 0
    out = capsys.readouterr().out
    assert "depois de olhar" in out and "fator" in out
