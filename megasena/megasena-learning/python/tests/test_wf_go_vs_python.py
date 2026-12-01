"""O walk-forward do Go precisa reproduzir o do explorer (megasena.forecast)."""

import numpy as np
import pytest

from megasena import forecast
from megalearn import data, golearn


@pytest.mark.parametrize("expanding", [False, True])
def test_go_matches_explorer_on_real_draws(tmp_path, expanding):
    d = data.real_draws()
    path = data.write(tmp_path / "real.u64", data.to_masks(d))
    spec = {"name": "m", "type": "bayes", "train": 500, "test": 100, "step": 100,
            "expanding": expanding}
    out = golearn.evaluate({"input": str(path), "draws": len(d), "histories": 1, "models": [spec]})
    go = out["scores"]["m"][0]
    py = forecast.walk_forward(d, expanding=expanding)
    assert go["cells"] == py.obs.size
    assert go["delta_log_loss"] == pytest.approx(py.delta_log_loss, rel=1e-9, abs=1e-15)
    assert go["delta_brier"] == pytest.approx(py.delta_brier, rel=1e-9, abs=1e-15)


def test_masks_roundtrip():
    d = data.real_draws()[:50]
    p = data.presence(data.to_masks(d))
    assert (p.sum(axis=1) == 6).all()
    for row, pres in zip(d, p):
        assert set(np.flatnonzero(pres) + 1) == set(row)


def test_inclusion_target_sums_to_six():
    from megalearn import synth
    t = synth.inclusion_target({10: 0.13, 26: 0.08})
    assert t.sum() == pytest.approx(6)
    assert t[9] == 0.13 and t[25] == 0.08
