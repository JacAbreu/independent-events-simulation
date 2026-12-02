"""Reaproveitamento de históricos e de pontuações entre rodadas."""

import numpy as np
import pytest

from megalearn import cache, data, golearn, models, synth

pytestmark = pytest.mark.skipif(not golearn.BIN.exists(), reason="rode `make go`")
DRAWS = 700
SPECS = [models.spec("bayes_expansivel")]


@pytest.fixture(autouse=True)
def tmp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(synth, "SYNTH_DIR", tmp_path / "synth")
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")


def test_reaproveita_e_complementa_igual_a_gerar_de_uma_vez():
    full = data.read(synth.generate("a", 5, 6, DRAWS, bias={10: 0.13}, change_range=(100, 600)), DRAWS).copy()
    synth.generate("b", 5, 2, DRAWS, bias={10: 0.13}, change_range=(100, 600))
    assert synth.LAST["b"] == (0, 2)
    synth.generate("b", 5, 2, DRAWS, bias={10: 0.13}, change_range=(100, 600))
    assert synth.LAST["b"] == (2, 0)                      # reaproveitou
    p = synth.generate("b", 5, 6, DRAWS, bias={10: 0.13}, change_range=(100, 600))
    assert synth.LAST["b"] == (2, 4)                      # complementou
    assert np.array_equal(data.read(p, DRAWS), full)
    synth.generate("b", 6, 6, DRAWS, bias={10: 0.13}, change_range=(100, 600))
    assert synth.LAST["b"] == (0, 6)                      # seed diferente: refaz


def test_cache_de_pontuacoes_complementa_igual_a_avaliar_tudo():
    p = synth.generate("s0", 9, 5, DRAWS)
    segs = {"fim": list(range(600, DRAWS))}
    st: dict = {}
    a = cache.scores(p, 2, DRAWS, SPECS, segs, 2, st)
    assert st == {"reaproveitados": 0, "avaliados": 2}
    st = {}
    b = cache.scores(p, 5, DRAWS, SPECS, segs, 2, st)
    assert st == {"reaproveitados": 2, "avaliados": 3}
    assert b["bayes_expansivel"][:2] == a["bayes_expansivel"]
    direto = golearn.evaluate({"input": str(p), "draws": DRAWS, "histories": 5, "models": SPECS,
                               "workers": 1, "segments": segs})["scores"]
    assert b["bayes_expansivel"] == direto["bayes_expansivel"]
    st = {}
    cache.scores(p, 5, DRAWS, SPECS, segs, 2, st)
    assert st == {"reaproveitados": 5, "avaliados": 0}
    st = {}
    cache.scores(p, 5, DRAWS, SPECS, {"fim": list(range(650, DRAWS))}, 2, st)
    assert st["avaliados"] == 5                           # recorte diferente: chave nova


def test_binario_novo_confere_por_amostra(monkeypatch):
    p = synth.generate("s0", 9, 4, DRAWS)
    segs = {"fim": list(range(600, DRAWS))}
    cache.scores(p, 4, DRAWS, SPECS, segs, 2)
    monkeypatch.setattr(synth, "_BIN_HASH", "outro-binario")   # simula um rebuild do Go
    st: dict = {}
    cache.scores(p, 4, DRAWS, SPECS, segs, 2, st)
    assert st == {"conferidos": 3, "reaproveitados": 4, "avaliados": 0}
    # cache adulterado: a amostra não bate e tudo é recalculado
    k = cache.key(synth.read_key(p), SPECS[0], segs)
    scores, _ = cache.load(k)
    scores[0]["delta_log_loss"] += 1
    cache.save(k, scores)
    monkeypatch.setattr(synth, "_BIN_HASH", "mais-um-binario")
    st = {}
    cache.scores(p, 4, DRAWS, SPECS, segs, 2, st)
    assert st == {"reaproveitados": 0, "avaliados": 4}
