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


def test_bought_in_time():
    at = lambda *a: datetime(*a, tzinfo=palpite.TZ).isoformat()  # noqa: E731
    tue, sun = date(2026, 12, 1), date(2026, 12, 6)
    assert conferir.bought_in_time(at(2026, 12, 1, 17, 40), tue)      # terça: sorteio às 21h
    assert not conferir.bought_in_time(at(2026, 12, 1, 21, 5), tue)
    assert conferir.bought_in_time(at(2026, 12, 6, 10, 30), sun)      # domingo: sorteio às 11h
    assert not conferir.bought_in_time(at(2026, 12, 6, 12, 0), sun)


def test_refuses_past_contest(capsys):
    assert palpite.main(["--concurso", "3000"]) == 1
    assert "já foi sorteado" in capsys.readouterr().err


def test_parse_bets():
    assert palpite.parse_bets("10 35 37 38 45 53/4 18 21 35 37 60") == [
        [10, 35, 37, 38, 45, 53], [4, 18, 21, 35, 37, 60]]
    with pytest.raises(SystemExit):
        palpite.parse_bets("1 2 3 4 5 5")


def test_two_versions(tmp_path, monkeypatch):
    """Registra congelado (1–3091) e atualizado (1–último); repetir não duplica."""
    from megalearn import registro
    path = tmp_path / "palpites.jsonl"
    monkeypatch.setattr(registro, "PATH", path)
    monkeypatch.setattr(palpite, "default_models", lambda: {"todo": "bayes_expansivel"})
    assert palpite.main([]) == 0
    recs = [r for r in registro.load(path) if r.get("tipo") is None]
    assert [palpite.version_of(r) for r in recs] == ["congelado", "atualizado"]
    assert recs[0]["treino_ate"] == palpite.TRAIN_LAST < recs[1]["treino_ate"]
    assert recs[0]["probabilidades"] != recs[1]["probabilidades"]
    n = len(registro.load(path))
    assert sum(r.get("tipo") == "estrategia" for r in registro.load(path)) == 6
    assert palpite.main([]) == 0
    assert len(registro.load(path)) == n
    # registros antigos, sem o campo, são lidos como congelados
    assert palpite.version_of({"treino_ate": palpite.TRAIN_LAST}) == "congelado"


def test_strategies_known_cases():
    from megalearn import estrategias
    draws = np.array([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8], [1, 2, 3, 9, 10, 11], [20, 21, 22, 23, 24, 25]])
    b = estrategias.bets(draws, 9999, 6)
    assert b["quadras"][:4] == [1, 2, 3, 4]                 # a quadra que saiu duas vezes
    assert b["quentes"] == [1, 2, 3, 4, 5, 6]               # 1–3 três vezes, 4 duas, depois as menores
    assert b["repete_ultimo"] == [20, 21, 22, 23, 24, 25]
    assert set(b["atrasadas"]) <= set(range(12, 20)) | set(range(26, 61))  # nunca saíram
    assert b["aleatoria_2"] == estrategias.bets(draws, 9999, 6)["aleatoria_2"]
    assert "repete_ultimo" not in estrategias.bets(draws, 9999, 8)


def test_traits():
    assert conferir.traits([1, 2, 3, 4, 5, 6]) == (3, 6, 21, 5)
    assert conferir.traits([49, 9, 11, 20, 32, 40]) == (3, 3, 161, 0)  # concurso 3093


def test_user_bets_with_receipt(tmp_path, monkeypatch):
    """Registro depois do sorteio só com o horário do comprovante; repetir não duplica."""
    from megalearn import registro
    path = tmp_path / "palpites.jsonl"
    monkeypatch.setattr(registro, "PATH", path)
    assert palpite.main(["--minhas", "1 2 3 4 5 6", "--concurso", "3093"]) == 1   # sem comprovante: recusa
    args = ["--minhas", "1 2 3 4 5 6/7 8 9 10 11 12", "--concurso", "3093", "--comprado", "01/12/2026 17:40"]
    assert palpite.main(args) == 0
    recs = registro.load(path)
    assert len(recs) == 1 and recs[0]["comprado_em"] == "2026-12-01T17:40:00-03:00"
    assert palpite.main(args) == 0
    assert len(registro.load(path)) == 1
    with pytest.raises(SystemExit):
        palpite.main(["--minhas", "1 2 3 4 5 6", "--comprado", "31/12/2099 10:00"])


def test_virada_resolves_by_date():
    from megasena import io
    df = io.load_clean().set_index("Concurso")
    assert conferir.virada_concurso(df, 2024) == 2810          # 31/12/2024
    assert conferir.virada_concurso(df, 2025) == 2955          # sorteada em 01/01/2026
    assert conferir.virada_concurso(df, 2026) is None          # ainda não sorteada
    assert conferir.virada_year_default(date(2026, 12, 8)) == 2026
    assert conferir.virada_year_default(date(2027, 1, 1)) == 2026


def test_virada_register_and_check(tmp_path, monkeypatch, capsys):
    from megalearn import registro
    path = tmp_path / "palpites.jsonl"
    monkeypatch.setattr(registro, "PATH", path)
    assert palpite.main(["--minhas", "1 2 3 4 5 6", "--virada", "2026"]) == 0
    rec = registro.load(path)[0]
    assert rec["virada"] == 2026 and rec["concurso"] is None
    assert palpite.main(["--minhas", "1 2 3 4 5 6", "--virada", "2026"]) == 0      # não duplica
    assert len(registro.load(path)) == 1
    assert palpite.main(["--minhas", "1 2 3 4 5 6", "--virada", "2024"]) == 1      # já sorteada, sem comprovante
    # edição já sorteada, com comprovante: o conferir resolve o concurso pela data
    assert palpite.main(["--minhas", "10 20 30 40 50 60", "--virada", "2024", "--comprado", "31/12/2024 15:00"]) == 0
    capsys.readouterr()
    assert conferir.main(["--virada", "2024"]) == 0
    out = capsys.readouterr().out
    assert "MEGA DA VIRADA 2024: concurso 2810" in out and "CONCURSO 2810" in out and "MEGA DA VIRADA ===" in out
    assert conferir.main(["--virada", "2026"]) == 0
    assert "Mega da Virada 2026: aguardando o sorteio" in capsys.readouterr().out
