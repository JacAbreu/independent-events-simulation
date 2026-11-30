import numpy as np

from megasena import ordem


def _fair(n, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(60)[:6] + 1 for _ in range(n)])


def test_fair_order_not_rejected():
    res = ordem.h5_test(_fair(800, 1), reps=300, seed=2)
    assert res["p_spearman"] > 0.01 and res["p_global"] > 0.01


def test_heavy_balls_first_is_detected():
    """Plackett-Luce com pesos desiguais: as pesadas saem antes; o teste tem de ver."""
    from megasena.power import gumbel_weighted_draws
    rng = np.random.default_rng(3)
    lw = np.linspace(-2, 2, 60)
    # gumbel-top-k devolve em ordem decrescente de chave = ordem de extração do PL
    g = lw[None, :] - np.log(-np.log(rng.random((3000, 60))))
    order = np.argsort(-g, axis=1)[:, :6] + 1
    res = ordem.h5_test(order, reps=300, seed=4)
    assert res["obs"]["spearman"] < -0.5 and res["p_spearman"] < 0.01


def test_position_stats_shapes():
    st = ordem.position_stats(np.array([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]]))
    assert st["mean"][0] == 3.5 and st["n"][:6].tolist() == [2] * 6 and st["table"].sum() == 12


def test_fast_spearman_matches_scipy():
    from scipy import stats
    rng = np.random.default_rng(5)
    for _ in range(200):
        x = rng.integers(250, 370, 60)  # frequências, com empates
        y = rng.random(60) + 3
        assert abs(ordem.spearman(x, y) - stats.spearmanr(x, y).statistic) < 1e-14
