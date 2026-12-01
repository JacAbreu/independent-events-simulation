"""Conferências cruzadas Go × Python das métricas e dos atributos do treino."""

import numpy as np
import pytest

from megasena import forecast
from megalearn import data, golearn, hgb, models, treino


def test_rank_metrics_go_vs_python(tmp_path):
    d = data.real_draws()
    path = data.write(tmp_path / "r.u64", data.to_masks(d))
    spec = models.COUNTING[0]
    go = golearn.evaluate({"input": str(path), "draws": len(d), "histories": 1, "models": [spec]})
    go = go["scores"][spec["name"]][0]
    wf = forecast.walk_forward(d, expanding=True)
    py = hgb.scores(wf.pred, wf.obs)
    assert py["mean_rank"] == pytest.approx(go["mean_rank"], rel=1e-12)
    assert py["top6_hits"] == pytest.approx(go["top6_hits"], rel=1e-12)
    assert py["delta_log_loss"] == pytest.approx(go["delta_log_loss"], rel=1e-9)


def test_features_go_vs_python(tmp_path):
    d = data.real_draws()[:700]
    masks = data.to_masks(d)
    path = data.write(tmp_path / "r.u64", masks)
    f = hgb.features(path, len(d), 1, tmp_path / "f.f32")[0]
    y = data.presence(masks)
    for t in (1, 37, 600, 700):
        for i in (0, 9, 25, 59):
            seen = np.flatnonzero(y[:t, i])
            delay = t - (seen[-1] if len(seen) else -1) - 1
            assert f[t, i, 0] == pytest.approx(np.log1p(delay), abs=1e-6)
            for k, w in enumerate((10, 50, 100, 500)):
                a = max(0, t - w)
                assert f[t, i, 1 + k] == pytest.approx(y[a:t, i].mean() - 0.1, abs=1e-6)
            assert f[t, i, 5] == pytest.approx(y[:t, i].mean() - 0.1, abs=1e-6)
            assert f[t, i, 6] == y[t - 1, i]


def test_choose_prefers_simpler_on_tie():
    f = lambda x: {"power_family": {"todo": x, "ponto": 0.0}}  # noqa: E731
    res = {"bayes_expansivel": f(0.30), "logistica": f(0.33), "boosting": f(0.50)}
    assert treino.choose(res, "todo") == "boosting"
    res["boosting"] = f(0.34)
    assert treino.choose(res, "todo") == "bayes_expansivel"
