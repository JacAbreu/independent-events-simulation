"""Modo de período (1–3091 ou tudo) e o teste confirmatório de H1."""

import numpy as np
import pandas as pd
import pytest

from megasena import h1, io, periodo, power, prob
from megasena.simulation import simulate_frequencies


def test_default_stops_at_3091():
    assert not periodo.tudo() and periodo.ultimo() == 3091
    df = io.load_clean()
    assert periodo.filtrar(df)["Concurso"].max() == 3091
    assert periodo.aviso() is None


def test_tudo_goes_to_last_contest():
    last = int(io.load_clean()["Concurso"].max())
    periodo.usar_tudo()
    assert periodo.ultimo() == last and periodo.rotulo() == f"concursos 1–{last}"
    assert (periodo.aviso() is not None) == (last > 3091)


def test_env_var_sets_mode(monkeypatch):
    import importlib
    monkeypatch.setenv("MEGASENA_PERIODO", "tudo")
    mod = importlib.reload(periodo)
    try:
        assert mod.tudo()
    finally:
        monkeypatch.delenv("MEGASENA_PERIODO")
        importlib.reload(periodo)


def test_bias_weights_cached_per_period():
    """O cache dos pesos do viés não mistura os dois modos."""
    w_h1 = prob.bias_weights(20261127)
    periodo.usar_tudo()
    w_all = prob.bias_weights(20261127)
    if periodo.ultimo() > 3091:
        assert not np.array_equal(w_h1, w_all)
    periodo.usar_tudo(False)
    assert np.array_equal(prob.bias_weights(20261127), w_h1)


def test_h1_null_matches_registered_procedure():
    """null_s reproduz S calculado sobre simulation.simulate_frequencies (o registrado)."""
    dev = np.random.default_rng(0).normal(size=60)
    dev -= dev.mean()
    f = simulate_frequencies(30, 50, 7)
    assert np.allclose(h1.null_s(dev, 30, reps=50, seed=7), power.s_statistic(dev, f, 30))


def test_h1_on_synthetic_data():
    """B igual a A em proporção dá S grande e p pequeno; sem B, não há resultado."""
    rng = np.random.default_rng(1)
    w = np.where(np.isin(np.arange(1, 61), [10, 11, 12]), 2.0, 1.0)
    d = power.gumbel_weighted_draws(3541, np.log(w), rng)
    d = np.sort(d, axis=1)
    df = pd.DataFrame(d, columns=io.SORTED_COLS)
    df.insert(0, "Concurso", np.arange(1, 3542))
    r = h1.run(df, reps=2000)
    assert r["complete"] and r["n_b"] == 450 and r["p"] < 0.01 and r["p10"] < 0.025
    r0 = h1.run(df[df["Concurso"] <= 3091], reps=10)
    assert r0["n_b"] == 0 and "p" not in r0


def test_h1_cli_hides_partial_result(capsys):
    assert h1.main([]) == 0
    out = capsys.readouterr().out
    assert "TESTE CONFIRMATÓRIO DE H1" in out
    if int(io.load_clean()["Concurso"].max()) < 3541:
        assert "S observado" not in out and "--parcial" in out
