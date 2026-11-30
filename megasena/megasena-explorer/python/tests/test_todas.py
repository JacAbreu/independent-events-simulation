"""Enumeração das 50.063.860 combinações (megasena.todas, motor go/bin/megaenum)."""

from math import comb

import numpy as np
import pytest

from megasena import io, todas
from megasena.prob import matching_draws


def test_rank_unrank_lexicographic():
    assert todas.rank([1, 2, 3, 4, 5, 6]) == 0
    assert todas.rank([1, 2, 3, 4, 5, 60]) == 54
    assert todas.rank([1, 2, 3, 4, 6, 7]) == 55
    assert todas.rank([55, 56, 57, 58, 59, 60]) == todas.TOTAL - 1
    rng = np.random.default_rng(1)
    for r in rng.integers(0, todas.TOTAL, 500):
        assert todas.rank(todas.unrank(int(r))) == r


def test_expected_joint_sums_to_total():
    # A grade vai até q6 = 1; o que falta é a massa de q6 ≥ 2 (combinação sorteada duas vezes).
    from scipy.stats import binom
    e = todas.expected_joint(3091)
    missing = todas.TOTAL * binom.sf(1, 3091, 1 / todas.TOTAL)
    assert e.sum() + missing == pytest.approx(todas.TOTAL, rel=1e-12)


@pytest.fixture(scope="module")
def table():
    df = io.load_clean()
    d = io.draws(df[df["Concurso"] <= todas.LAST_SEEN])
    path, meta = todas.compute(d)
    return d, path, meta


@pytest.mark.slow
def test_sums_match_combinatorics(table):
    d, _, meta = table
    n = len(d)
    # cada sorteio dá terno/quadra/quina/sena a C(6,j)·C(54,6−j) combinações
    assert meta["sums"] == [n * comb(6, j) * comb(54, 6 - j) for j in (3, 4, 5, 6)]
    assert np.array(meta["joint"]).sum() == todas.TOTAL


@pytest.mark.slow
def test_lookup_agrees_with_matching_draws(table):
    _, path, _ = table
    for bet in ([3, 14, 15, 32, 47, 59], [5, 19, 22, 44, 47, 59], [4, 11, 25, 39, 55, 58]):
        m = matching_draws(bet, min_hits=4)
        hit = todas.lookup(path, bet)
        for j, name in ((6, "sena"), (5, "quina"), (4, "quadra")):
            assert hit[name] == sum(r["acertos"] == j for r in m), (bet, name)


@pytest.mark.slow
def test_champions(table):
    _, path, meta = table
    q = meta["champions"]["quina"]
    assert q["max"] == 4 and q["rows"][0][:6] == [14, 36, 46, 53, 55, 60]
    assert meta["champions"]["quadra"]["max"] == 11
    for r in meta["champions"]["quadra"]["rows"][:5]:
        assert todas.lookup(path, r[:6])["quadra"] == r[7]


@pytest.mark.slow
def test_bias_all_combinations():
    from megasena import theory, weighted
    from megasena.prob import bias_weights
    lw = bias_weights(20261127)
    b = todas.compute_bias(lw)
    assert b["sum_p"] == pytest.approx(1, abs=1e-12)
    assert sum(b["hist"]) == todas.TOTAL
    # a mais favorecida é a das 6 dezenas mais pesadas
    assert b["max"][0]["numbers"] == sorted((np.argsort(-lw)[:6] + 1).tolist())
    # o fator do Go bate com o cálculo exato do Python (o mesmo de prob --vies)
    for r in b["max"][:3] + b["min"][:3]:
        p = weighted.p_hits(r["numbers"], b["weights"], 6) / float(theory.p_hits(6, 6))
        assert r["factor"] == pytest.approx(p, rel=1e-10)
    out = __import__("io").StringIO()
    import contextlib
    with contextlib.redirect_stdout(out):
        todas.main(["3", "14", "15", "32", "47", "59", "--vies"])
    assert "fator 0,866" in out.getvalue()
