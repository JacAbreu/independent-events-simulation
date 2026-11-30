import numpy as np
import pytest

from megasena import prob, theory


def test_parse_bet_validation():
    assert prob.parse_bet([58, 3, 15, 14, 32, 27]).tolist() == [3, 14, 15, 27, 32, 58]
    for bad in ([1, 2, 3, 4, 5], [1, 1, 2, 3, 4, 5], [0, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 61]):
        with pytest.raises(ValueError):
            prob.parse_bet(bad)


@pytest.mark.parametrize("k", [6, 10])
def test_simulation_matches_exact(k):
    bet = np.arange(1, k + 1)
    n = 400_000
    c = prob.count_hits(bet, n, seed=1)
    assert c.sum() == n
    p4 = float(theory.p_hits(k, 4))
    assert abs(c[4] - n * p4) < 4 * np.sqrt(n * p4)


def test_cli_runs(capsys):
    assert prob.main(["3", "15", "14", "32", "27", "58", "--sims", "200000"]) == 0
    out = capsys.readouterr().out
    assert "1 em 2.332" in out and "nos 3.091 sorteios realizados" in out and "bate com o cálculo" in out


def test_concurso_option_excludes_its_own_draw(capsys):
    assert prob.drawn_combination(3091) == ([4, 19, 22, 23, 28, 37], "26/11/2026")
    assert prob.main(["--concurso", "309", "--sims", "100000", "--motor", "python"]) == 0
    out = capsys.readouterr().out
    assert "309  31/10/2001  04 11 25 39 50 55   04 11 25 39 50 55   (é exatamente" in out
    assert "308  27/10/2001  04 11 25 29 39 55   04 11 25 39 55" in out
    assert "o concurso 309 não entra aqui" in out
    # 308 e 309 têm 5 dezenas em comum: a quina aparece, a sena (o próprio 309) não
    hist, n = prob.historical_hits(prob.parse_bet([int(x) for x in prob.drawn_combination(309)[0]]), exclude=309)
    assert n == 3090 and hist[5] >= 1 and hist[6] == 0


def test_concurso_option_errors():
    with pytest.raises(SystemExit):
        prob.main(["--concurso", "9999"])
    with pytest.raises(SystemExit):
        prob.main(["1", "2", "3", "4", "5", "6", "--concurso", "10"])


def test_typed_past_draw_is_detected(capsys):
    """Digitar à mão uma combinação já sorteada não pode gerar uma 'sena' no histórico."""
    assert prob.main(["5", "19", "22", "44", "47", "57", "--sims", "100000", "--motor", "python"]) == 0
    out = capsys.readouterr().out
    assert "3069  11/10/2026  05 19 22 44 47 57   05 19 22 44 47 57   (é exatamente" in out
    assert "o concurso 3069 não entra aqui" in out
    assert "INCOMUM" not in out
    assert "5 em comum (quina): nenhum sorteio" in out and "4 em comum (quadra): nenhum sorteio" in out
    # aposta de 7 dezenas que contém a do 3069
    assert prob.contained_draws(prob.parse_bet([5, 19, 22, 44, 47, 57, 1])) == [(3069, "11/10/2026")]


def test_matching_draws_lists_quina_and_quadra():
    """309 contra o histórico: quina no 308 (5 em comum, conhecido) e nenhuma sena."""
    bet = prob.parse_bet(prob.drawn_combination(309)[0])
    m = prob.matching_draws(bet, 4, exclude=[309])
    quinas = [x for x in m if x["acertos"] == 5]
    assert [x["concurso"] for x in quinas] == [308]
    assert quinas[0]["data"] == "27/10/2001" and quinas[0]["comuns"] == [4, 11, 25, 39, 55]
    assert all(x["acertos"] < 6 for x in m)
    # sem excluir, o próprio 309 aparece como sena, no topo
    assert prob.matching_draws(bet, 4)[0]["concurso"] == 309


def test_matching_draws_agrees_with_counts():
    """A listagem tem de bater com as contagens do bloco 3, para apostas de vários tamanhos."""
    rng = np.random.default_rng(7)
    for k in (6, 8, 10, 15):
        bet = np.sort(rng.choice(np.arange(1, 61), k, replace=False))
        hist, _ = prob.historical_hits(bet)
        m = prob.matching_draws(bet, 4)
        for j in (4, 5, 6):
            assert sum(x["acertos"] == j for x in m) == hist[j]
        assert all(set(x["comuns"]) <= set(bet.tolist()) and len(x["comuns"]) == x["acertos"] for x in m)


def test_one_number_changed_shows_quina_at_3069(capsys):
    assert prob.main(["5", "19", "22", "44", "47", "58", "--sims", "100000", "--motor", "python"]) == 0
    out = capsys.readouterr().out
    assert "3069  11/10/2026  05 19 22 44 47 57   05 19 22 44 47\n" in out
    assert "já sabendo o resultado" in out


def test_quadra_list_truncated_without_todas(capsys):
    bet = [str(x) for x in range(1, 21)]  # 20 dezenas: dezenas de quadras no histórico
    prob.main(bet + ["--sims", "10000", "--motor", "python"])
    assert "use --todas" in capsys.readouterr().out
    prob.main(bet + ["--sims", "10000", "--motor", "python", "--todas"])
    assert "use --todas" not in capsys.readouterr().out


def test_historico_only_shows_matches(capsys):
    """Exemplo do usuário: 3 14 15 32 47 59 tem duas quadras (569 e 2123), conferidas à parte no CSV."""
    assert prob.main(["3", "14", "15", "32", "47", "59", "--historico"]) == 0
    out = capsys.readouterr().out
    assert "569  05/06/2004  03 09 14 15 32 57   03 14 15 32" in out
    assert "2123  09/02/2019  14 15 47 50 56 59   14 15 47 59" in out
    assert "4 em comum (quadra): 2 sorteios" in out and "5 em comum (quina): nenhum sorteio" in out
    assert "SUA CHANCE" not in out and "SIMULAÇÃO" not in out


def test_bayes_block(capsys):
    assert prob.main(["3", "14", "15", "32", "47", "59", "--sims", "10000", "--motor", "python", "--bayes"]) == 0
    out = capsys.readouterr().out
    assert "LEVANDO O HISTÓRICO EM CONTA" in out and "leva a 35%" in out and "(fator 0,96" in out


def test_contained_draws_ignore_reserved_contests():
    """Concursos > 3091 (teste prospectivo de H1) não aparecem, mesmo se já estiverem nos dados."""
    import numpy as np
    from megasena import io
    df = io.load_clean()
    late = df[df["Concurso"] > prob.LAST_SEEN]
    if late.empty:
        pytest.skip("nenhum concurso depois do 3091 nos dados")
    first = io.draws(late)[0]
    bet = np.array(sorted({*first.tolist(), next(x for x in range(1, 61) if x not in first)}))
    assert all(c <= prob.LAST_SEEN for c, _ in prob.contained_draws(bet))
