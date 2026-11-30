import numpy as np

from megasena import io, repetidas


def _df():
    df = io.load_clean()
    return df[df["Concurso"] <= repetidas.LAST_SEEN].reset_index(drop=True)


def test_masks_roundtrip():
    d = np.array([[1, 2, 3, 58, 59, 60]])
    m = repetidas.subset_masks(d, 4)
    assert m.shape == (1, 15)
    assert sorted(repetidas.mask_to_numbers(int(x)) for x in m[0])[0] == [1, 2, 3, 58]


def test_distribution_sums_to_all_subsets():
    d = io.draws(_df())
    for size, per in ((2, 15), (3, 20), (4, 15), (5, 6)):
        dist = repetidas.count_distribution(d, size)
        assert sum(k * v for k, v in dist.items()) == len(d) * per


def test_known_quadras_and_quina():
    """Quadras campeãs (4 vezes) conferidas à parte; a quina de 308/309 sai 2 vezes."""
    top = repetidas.top_groups(_df(), 4, 0)
    assert len(top) == 5 and all(g["vezes"] == 4 for g in top)
    first = top[0]
    assert first["dezenas"] == [2, 13, 41, 53]
    assert [c for c, _, _ in first["sorteios"]] == [830, 1689, 1748, 2869]
    assert {tuple(g["dezenas"]) for g in top} >= {(4, 18, 21, 38), (30, 38, 46, 59)}
    quinas = repetidas.top_groups(_df(), 5, 0)
    q = next(g for g in quinas if g["dezenas"] == [4, 11, 25, 39, 55])
    assert [c for c, _, _ in q["sorteios"]] == [308, 309]


def test_pair_counts_match_randomness():
    from megasena.randomness import pair_counts
    d = io.draws(_df())
    _, counts = repetidas.count_table(d, 2)
    assert counts.max() == pair_counts(d).max() == 43


def test_cli_runs(capsys):
    assert repetidas.main(["--faixa", "4", "--sims", "20"]) == 0
    out = capsys.readouterr().out
    assert "04 18 21 38  — 4 vezes" in out and "5 quadras empatadas" in out
