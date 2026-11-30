import pytest

from megasena import geral


@pytest.mark.slow
def test_geral_resumo(capsys):
    assert geral.main(["3", "14", "15", "32", "47", "59", "--resumo"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("VISÃO GERAL: 03 14 15 32 47 59")
    for text in ("sena 1 em 50.063.860", "quadra 2x", "14,95% tiveram mais quadras",
                 "sena fator 0,866", "P(máquina justa) = 34,7%", "p = 0,217"):
        assert text in out, text


def test_geral_rejects_bad_bet():
    with pytest.raises(SystemExit):
        geral.main(["1", "2", "3"])
