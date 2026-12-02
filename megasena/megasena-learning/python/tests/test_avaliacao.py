import math

from megalearn import avaliacao as av


def test_holm_monotono():
    adj = av.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert math.isclose(adj["a"], 0.03)
    assert math.isclose(adj["c"], 0.06)
    assert math.isclose(adj["b"], 0.06)  # monotonia: não fica abaixo do anterior


def test_z_no_acaso_e_zero():
    assert av.z_rank(30.5, 100) == 0
    assert av.z_top6(0.6, 100) == 0


def test_variancias_exatas():
    # posição de uma dezena sorteada: uniforme em 1..60 → var (60²−1)/12
    assert math.isclose(av.RANK_VAR_DRAW * 6 * 59 / 54, (60 * 60 - 1) / 12)
    # acertos do top-6: hipergeométrica(60, 6, 6) → var 6·0,1·0,9·54/59
    assert math.isclose(av.TOP6_VAR_DRAW, 0.54 * 54 / 59)


def _null(rng, k, h=499):
    return {f"t{i}": rng.normal(size=h).tolist() for i in range(k)}


def test_white_testes_identicos_nao_pagam_por_multiplicidade():
    # 10 cópias do mesmo teste: o reality check dá o p de um teste só; Holm multiplicaria por 10
    import numpy as np
    z = np.random.default_rng(1).normal(size=499)
    null = {f"t{i}": z.tolist() for i in range(10)}
    real = {k: 2.0 for k in null}
    rc = av.reality_check(real, null)
    single = (1 + (z >= 2.0).sum()) / 500
    assert math.isclose(rc["p"], single, rel_tol=1e-9)


def test_white_passo_a_passo_monotono_e_piso():
    import numpy as np
    rng = np.random.default_rng(2)
    null = _null(rng, 5)
    real = {"t0": 10.0, "t1": 0.5, "t2": -1.0, "t3": 1.5, "t4": 0.0}
    rc = av.reality_check(real, null)
    assert rc["melhor"] == "t0" and math.isclose(rc["p"], 1 / 500)
    ordem = sorted(real, key=lambda k: -rc["t"][k])
    ps = [rc["p_stepm"][k] for k in ordem]
    assert ps == sorted(ps)                       # monótono na ordem de t
    assert rc["p_stepm"]["t2"] > 0.5              # o pior teste não é rejeitado


def test_white_independentes_mais_exigente_que_um_teste():
    import numpy as np
    rng = np.random.default_rng(3)
    null = _null(rng, 15)
    real = {k: 0.0 for k in null}
    real["t0"] = 2.0                              # p de um teste só ≈ 0,02
    rc = av.reality_check(real, null)
    assert rc["p"] > 0.1                          # com 15 testes independentes, o máximo ≥ 2 é comum
