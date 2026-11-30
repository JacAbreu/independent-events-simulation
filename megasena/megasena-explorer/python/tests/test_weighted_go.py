"""Plackett-Luce exato no motor Go (megaenum -acertos) contra o Python (720 ordens)."""

import numpy as np
import pytest

from megasena import theory, weighted

pytestmark = pytest.mark.skipif(not weighted.go_available(), reason="sem Go")


@pytest.mark.slow
def test_go_matches_python():
    rng = np.random.default_rng(11)
    ws = rng.uniform(0.6, 1.6, size=(3, 60))
    for bet in ([3, 14, 15, 32, 47, 59], [1, 7, 13, 22, 30, 41, 52, 60]):
        hits = [6, 5, 4]
        go = weighted.p_hits_many(bet, ws, hits)
        py = np.array([[weighted.p_hits(bet, w, h) for h in hits] for w in ws])
        np.testing.assert_allclose(go, py, rtol=1e-12)


def test_uniform_weights_give_exact_combinatorics():
    bet = list(range(1, 16))  # 15 dezenas: a quadra passa de 1 milhão de conjuntos
    p = weighted.p_hits_many(bet, np.ones(60), [6, 5, 4])[0]
    for got, h in zip(p, (6, 5, 4)):
        assert got == pytest.approx(float(theory.p_hits(15, h)), rel=1e-12)


def test_limit_raises():
    with pytest.raises(ValueError):
        weighted.p_hits_many(list(range(1, 7)), np.ones(60), [0])  # C(54,6) = 25,8 milhões
