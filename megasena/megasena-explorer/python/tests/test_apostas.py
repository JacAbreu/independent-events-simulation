"""Montagem e comparação de conjuntos de apostas (megasena.apostas)."""

import itertools

import numpy as np
import pytest

from megasena import apostas, theory
from megasena.prob import bias_weights


@pytest.fixture(scope="module")
def w():
    return np.exp(bias_weights(apostas.SEED_BIAS))


def test_parse_bets():
    assert apostas.parse_bets(["02 13 41 53 05 06/1,2,3,4,5,60"]) == [[2, 5, 6, 13, 41, 53], [1, 2, 3, 4, 5, 60]]
    for bad in (["1 2 3 4 5"], ["1 2 3 4 5 61"], ["1 1 2 3 4 5"], ["1 2 3 4 5 6", "6 5 4 3 2 1"], [" / "]):
        with pytest.raises(ValueError):
            apostas.parse_bets(bad)


def test_choose_follows_criteria(w):
    pick = apostas.choose(w)
    assert len(pick) == 20 and len({tuple(b) for b in pick}) == 20
    assert pick[0] == [10, 35, 37, 38, 45, 53]  # números publicados na conversa de 2026-11-30
    for b in pick:
        assert sum(d <= 31 for d in b) <= 2 and apostas.no_three_consecutive(b)
    assert max(len(set(a) & set(b)) for a, b in itertools.combinations(pick, 2)) <= 2


def test_quadra_designs(w):
    quadras = [[2, 13, 41, 53], [4, 18, 21, 38], [8, 9, 25, 41], [30, 38, 46, 59], [36, 53, 55, 60]]
    d = apostas.quadra_designs(quadras, w)
    for bets in d.values():
        assert len(bets) == 20 and len({tuple(b) for b in bets}) == 20
    for k in ("A1 quadras + complemento quente", "A2 quadras + complementos distintos"):
        assert all(set(quadras[i // 4 if k.startswith("A1") else i % 5]) <= set(b) for i, b in enumerate(d[k]))
    comp = [x for b, q in zip(d["A2 quadras + complementos distintos"], itertools.cycle(quadras)) for x in set(b) - set(q)]
    assert len(comp) == len(set(comp)) == 40


def test_union_rate_single_bet_matches_exact():
    """Uma aposta só: a simulação reproduz P(4+) e P(5+) exatas do sorteio justo."""
    n = 400_000
    r = apostas.union_rates({"x": [[1, 2, 3, 4, 5, 6]]}, apostas.simulate_draws, n, 3)["x"]
    for got, h in ((r[0], 4), (r[1], 5)):
        p = sum(float(theory.p_hits(6, j)) for j in range(h, 7))
        assert abs(got - p) < 4.5 * np.sqrt(p / n), h


def test_evaluate_exact_parts(w):
    bets = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
    r = apostas.evaluate({"x": bets}, w, apostas.SIM_CHUNK)["x"]
    assert r["fair_sena"] == 2 / apostas.TOTAL
    assert r["dezenas"] == 12 and r["overlap"] == 0 and r["low"] == 6
    assert 0.5 < r["bias_sena"] * apostas.TOTAL / 2 < 2


def test_choose_nine(w):
    pick = apostas.choose(w, 2, k=9)
    assert len(pick) == 2 and all(len(b) == 9 and len(set(b)) == 9 for b in pick)
    for b in pick:
        assert sum(d <= 31 for d in b) <= 3 and apostas.no_three_consecutive(b)
    assert len(set(pick[0]) & set(pick[1])) <= 2
    r = apostas.evaluate({"x": pick}, w, apostas.SIM_CHUNK)["x"]
    assert r["fair_sena"] == 2 * 84 / apostas.TOTAL


def test_write_bets(tmp_path):
    f = tmp_path / "a.txt"
    apostas.write_bets(str(f), [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], "T")
    rows = [l for l in f.read_text().splitlines() if not l.startswith("#")]
    assert apostas.parse_bets(rows) == [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
