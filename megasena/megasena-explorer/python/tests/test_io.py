"""Etapa 1: validação do dataset (números do CLAUDE.md, seção Dados)."""

import numpy as np
import pandas as pd
import pytest

from megasena import io

VIRADA = [1035, 1140, 1245, 1350, 1455, 1560, 1665, 1775, 1890, 2000,
          2110, 2220, 2330, 2440, 2550, 2670, 2810, 2955]


def test_parse_brl():
    assert io.parse_brl("R$1.234,56") == 1234.56
    assert io.parse_brl("R$0,00") == 0.0
    assert np.isnan(io.parse_brl(np.nan))
    with pytest.raises(TypeError):
        io.parse_brl(1234.5)


def test_validation(raw):
    v = io.validate(raw)
    assert v["n"] == 3091
    assert (v["first"], v["last"]) == (1, 3091)
    assert v["missing"] == []
    assert v["duplicated"] == []
    assert v["out_of_range"] == 0
    assert v["rows_with_repeated_ball"] == 0
    assert v["balls_ascending"] is True
    assert v["dates_out_of_order"] == 0
    assert v["repeated_combinations"] == 0


def test_dates(df):
    assert df["data"].iloc[0] == pd.Timestamp("1996-03-11")
    assert df["data"].iloc[-1] == pd.Timestamp("2026-11-26")


def test_virada(df):
    assert df.loc[df["virada"], "Concurso"].tolist() == VIRADA


def test_virada_resets_special_accumulation(df):
    """Checagem cruzada: o acumulado especial vale 0 no concurso da Virada (a partir
    de 2009; na de 2008 a coluna ainda não seguia essa regra) e volta a crescer no seguinte.

    Não exige queda em relação ao concurso anterior: antes do 1665 ele já era 0.
    """
    acc = df.set_index("Concurso")["Acumulado Sorteio Especial Mega da Virada"]
    for c in VIRADA[1:]:
        assert acc[c] == 0, c
        assert acc[c + 1] > 0, c


def test_processed_csv_matches_pipeline(df):
    """O CSV em data/processed/ deve ser idêntico ao que o pipeline gera."""
    if not io.CLEAN_CSV.exists():
        pytest.skip("CSV limpo ainda não gerado (rode `make data`)")
    disk = io.load_clean()
    cols = ["Concurso", *io.SORTED_COLS, "virada", "dia_semana", *io.MONEY_COLS]
    pd.testing.assert_frame_equal(disk[cols], df[cols], check_dtype=False)
    assert (disk["data"] == df["data"]).all()
