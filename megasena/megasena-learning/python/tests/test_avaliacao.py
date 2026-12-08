import json
import math

import numpy as np
import pytest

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


def test_bootstrap_ci_deterministico_e_cobre_a_media():
    x = np.random.default_rng(1).normal(0.3, 1.0, 2000)
    lo, hi = av.bootstrap_ci(x)
    assert (lo, hi) == av.bootstrap_ci(x)                      # seed fixa
    assert lo < x.mean() < hi
    se = x.std(ddof=1) / np.sqrt(len(x))
    assert hi - lo == pytest.approx(2 * 1.96 * se, rel=0.1)     # bate com a aproximação normal
    assert av.bootstrap_ci(np.full(50, 2e-5)) == pytest.approx((2e-5, 2e-5))  # sem variação, sem largura


def test_bootstrap_cobertura_no_nulo():
    """Sob média zero, o IC 95% contém o zero em cerca de 95% das amostras."""
    rng = np.random.default_rng(2)
    cover = 0
    for s in range(200):
        lo, hi = av.bootstrap_ci(rng.normal(0, 1, 300), b=400, seed=s)
        cover += lo <= 0 <= hi
    assert 0.90 <= cover / 200 <= 0.99


def test_segment_positions_e_auc():
    pos = av.segment_positions(3091, 2591)
    assert len(pos["total"]) == 2591 and len(pos["desde_2013"]) == 1546 and len(pos["virada"]) == 18
    assert pos["desde_2013"][0] == 1545 - 500 and pos["total"][-1] == 2590
    # AUC = (345 − 6 m) / 324: confere com a contagem direta de pares num caso conhecido
    ranks = [1, 2, 3, 40, 50, 60]                          # posições das 6 sorteadas
    pairs = sum(sum(1 for r in range(1, 61) if r not in ranks and r > x) for x in ranks)
    assert pairs / (6 * 54) == pytest.approx((345 - 6 * np.mean(ranks)) / 324)


def test_per_draw_confere_com_o_treino():
    """O ΔLL por concurso do Go, na média, reproduz o ΔLL do treino em todos os recortes."""
    treino = json.loads(av.TREINO_JSON.read_text())
    pd = av.real_per_draw(treino)
    res = av.evaluate(treino, None, pd)                        # levanta erro se não conferir
    assert all("ic95" in r and r["ic95"][0] < r["delta_ll"] < r["ic95"][1] for r in res["linhas"])
    bad = {k: v[:-1] for k, v in pd.items()}                   # um concurso a menos: precisa recusar
    with pytest.raises(RuntimeError):
        av.evaluate(treino, None, bad)
