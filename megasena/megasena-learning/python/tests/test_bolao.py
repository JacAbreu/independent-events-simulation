import numpy as np

from megalearn import bolao


def test_model_weights_reproduce_probabilities():
    p = np.full(60, 0.1)
    p[9], p[25] = 0.12, 0.08
    w = bolao.model_weights(p * 0.9999)  # soma fora de 6 é normalizada
    assert w.shape == (60,) and np.argmax(w) == 9 and np.argmin(w) == 25
    assert np.allclose(w / w.mean(), bolao.model_weights(p) / bolao.model_weights(p).mean())


def test_main_writes_file(tmp_path, capsys):
    f = tmp_path / "b.txt"
    assert bolao.main(["--n", "2", "--dezenas", "9", "--saida", str(f), "--sims", "20000"]) == 0
    rows = [l.split() for l in f.read_text().splitlines() if not l.startswith("#")]
    assert len(rows) == 2 and all(len(r) == 9 for r in rows)
    out = capsys.readouterr().out
    assert "custo de 168 apostas simples" in out and "1 em 297.999" in out
