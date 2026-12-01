from datetime import date, datetime

import numpy as np
import pytest

from megalearn import conferir, palpite


def test_pick_top_k_with_ties():
    p = np.full(60, 0.1)
    p[9], p[25] = 0.12, 0.11
    assert palpite.pick(p, 6) == [1, 2, 3, 4, 10, 26]


def test_random_bet_is_reproducible():
    assert palpite.random_bet(3093, 6) == palpite.random_bet(3093, 6)
    assert len(set(palpite.random_bet(3093, 8))) == 8


def test_score_known_case():
    p = np.full(60, 0.1)
    rec = {"dezenas": 6, "probabilidades": p.tolist(),
           "aposta_modelo": [3, 29, 30, 39, 1, 2], "aposta_aleatoria": [5, 6, 7, 8, 9, 10]}
    s = conferir.score(rec, [3, 29, 30, 39, 44, 51])
    assert s["hits_model"] == 4 and s["hits_random"] == 0
    assert s["prize_model"] == "1 quadra"
    assert s["delta_ll"] == pytest.approx(0)
    # P(≥4) = quadra + quina + sena
    assert s["p_model"] == pytest.approx(1 / 2332.35 + 1 / 154518 + 1 / 50063860, rel=1e-3)


def test_in_time():
    d = date(2026, 12, 1)
    assert conferir.in_time(datetime(2026, 11, 30, 22, 0, tzinfo=palpite.TZ).isoformat(), d)
    assert not conferir.in_time(datetime(2026, 12, 1, 21, 30, tzinfo=palpite.TZ).isoformat(), d)


def test_refuses_past_contest(capsys):
    assert palpite.main(["--concurso", "3000"]) == 1
    assert "já foi sorteado" in capsys.readouterr().err


def test_parse_bets():
    assert palpite.parse_bets("10 35 37 38 45 53/4 18 21 35 37 60") == [
        [10, 35, 37, 38, 45, 53], [4, 18, 21, 35, 37, 60]]
    with pytest.raises(SystemExit):
        palpite.parse_bets("1 2 3 4 5 5")
