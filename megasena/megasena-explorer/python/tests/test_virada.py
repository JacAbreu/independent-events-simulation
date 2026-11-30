import numpy as np

from megasena import virada


def test_eighteen_editions():
    v, d = virada.virada_draws()
    assert v["Concurso"].tolist() == [1035, 1140, 1245, 1350, 1455, 1560, 1665, 1775, 1890,
                                      2000, 2110, 2220, 2330, 2440, 2550, 2670, 2810, 2955]
    assert d[10].tolist() == [5, 10, 12, 18, 25, 33]


def test_statistics_against_theory():
    """Médias do nulo simulado batem com os valores exatos (soma 183, consecutivas 42,09%)."""
    rng = np.random.default_rng(1)
    from megasena.simulation import simulate_draws
    sims = np.sort(simulate_draws(20_000 * 18, rng), axis=1).reshape(20_000, 18, 6)
    st = virada.statistics(sims)
    assert abs(st["soma média"].mean() - 183) < 0.2
    assert abs(st["sorteios com consecutivas"].mean() - 0.4209) < 0.003
    assert abs(st["repetidas da Virada anterior"].mean() - 0.6) < 0.005
    assert abs(st["dezenas até 31 por sorteio"].mean() - 3.1) < 0.005


def test_popularity_index_known_case():
    """2110 (05 10 12 18 25 33, 52 ganhadores da sena) é a Virada mais popular."""
    from megasena import io
    pop = virada.popularity(io.load_clean())
    v = pop[pop["Concurso"].isin(virada.virada_draws()[0]["Concurso"])]
    best = v.loc[v["indice_sena"].idxmax()]
    assert int(best["Concurso"]) == 2110 and abs(best["indice_sena"] - 3.67) < 0.01


def test_cli_runs(capsys):
    assert virada.main(["--reps", "2000"]) == 0
    out = capsys.readouterr().out
    assert "18 edições" in out and "esperado 1,8x cada" in out
