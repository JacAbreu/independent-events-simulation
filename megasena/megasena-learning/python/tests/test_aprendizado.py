import numpy as np

from megalearn import aprendizado, models, palpite


def test_learned_matches_palpite_and_no_scores(tmp_path, monkeypatch, capsys):
    spec = models.spec("bayes_ponto")
    a = aprendizado.learned(spec, palpite.TRAIN_LAST)
    # a primeira linha é exatamente a versão congelada do palpite
    assert np.allclose(a["p"], palpite.probabilities(spec, palpite.TRAIN_LAST))
    assert a["sorteadas"] == [4, 19, 22, 23, 28, 37]            # concurso 3091
    assert 0 <= a["p_bias"] <= 1 and 1 <= a["ponto"] <= 3091
    # relatório: grava no caminho do teste, uma linha por concurso, sem placar
    monkeypatch.setattr(aprendizado, "REPORT_MD", tmp_path / "a.md")
    monkeypatch.setattr(aprendizado, "default_models", lambda: {"todo": "bayes_ponto", "ponto": "bayes_ponto"})
    assert aprendizado.main([]) == 0
    md = (tmp_path / "a.md").read_text()
    from megasena import io
    last = int(io.load_clean()["Concurso"].max())
    rows = [ln for ln in md.splitlines() if ln.startswith("| 3")]
    assert [int(r.split("|")[1]) for r in rows] == list(range(palpite.TRAIN_LAST, last + 1))
    assert md.count("### bayes_ponto") == 1                     # mesmo modelo nos dois aprendizados: uma tabela
    for word in ("acerto", "p-valor =", "ΔLL ="):
        assert word not in md.lower().replace("não há acertos, δll nem p-valor", "")


def test_counting_model_without_changepoint_columns():
    spec = models.spec("bayes_expansivel")
    h = aprendizado.history(spec, palpite.TRAIN_LAST, palpite.TRAIN_LAST + 1)
    assert "p_bias" not in h[0]
    md = "\n".join(aprendizado.table("bayes_expansivel", h))
    assert "P(viés)" not in md and "Maiores mudanças" in md
