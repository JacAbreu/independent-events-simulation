"""p-valores simulados da etapa 2 (Monte Carlo com seed fixa).

Não é reprodução bit a bit dos scripts antigos (o método de sorteio mudou de
argsort para argpartition); os valores devem bater dentro do erro de Monte Carlo.
"""

import numpy as np
import pytest

from megasena import descriptive as ds
from megasena import simulation as sim

REPS = 5000


def test_simulated_draws_are_valid():
    x = sim.simulate_draws(10_000, np.random.default_rng(0))
    assert x.min() == 1 and x.max() == 60
    assert all(len(set(r)) == 6 for r in x[:500])
    f = np.bincount(x.ravel(), minlength=61)[1:] / len(x)
    assert np.abs(f - 0.1).max() < 0.012


@pytest.mark.slow
def test_chi2_total_simulated(d):
    p = sim.p_value_upper(ds.chi2_uniform(d).stat, sim.null_chi2(len(d), REPS, seed=7))
    assert 0.002 <= p <= 0.007  # CLAUDE.md: ≈ 0,004


@pytest.mark.slow
def test_chi2_first_half_simulated(d):
    part = d[:1545]
    p = sim.p_value_upper(ds.chi2_uniform(part).stat, sim.null_chi2(len(part), REPS, seed=8))
    # Revisto na etapa 0: o 0,36 do script antigo era variação de Monte Carlo;
    # o qui² corrigido dá 0,341 e seeds diferentes dão 0,338–0,361.
    assert p == pytest.approx(0.34, abs=0.025)
    assert ds.chi2_uniform(part).p_scaled == pytest.approx(0.34, abs=0.005)


@pytest.mark.slow
def test_chi2_second_half_simulated(d):
    part = d[1545:]
    p = sim.p_value_upper(ds.chi2_uniform(part).stat, sim.null_chi2(len(part), REPS, seed=9))
    assert p <= 1 / (REPS + 1) + 1e-12  # CLAUDE.md: < 0,0002 (nenhuma simulação ≥ observado)


@pytest.mark.slow
def test_amplitude_simulated(d):
    amp = sim.null_amplitude(len(d), 2000, seed=42)
    f = ds.frequencies(d)
    assert (amp >= f.max() - f.min()).mean() <= 0.006  # CLAUDE.md: acima de 99,7%
