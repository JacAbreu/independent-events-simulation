"""Etapa 1: validação do dataset (números do CLAUDE.md, seção Dados).

Os números publicados são dos concursos 1–3091; os testes continuam valendo depois
de `make atualizar` trazer concursos novos.
"""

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


LAST_SEEN = 3091


def test_validation(raw):
    v = io.validate(raw)
    assert v["first"] == 1 and v["last"] >= LAST_SEEN
    assert v["n"] == v["last"]
    assert v["missing"] == []
    assert v["duplicated"] == []
    assert v["out_of_range"] == 0
    assert v["rows_with_repeated_ball"] == 0
    assert v["balls_ascending"] is True
    assert v["dates_out_of_order"] == 0
    assert v["repeated_combinations"] == 0


def test_dates(df):
    assert df["data"].iloc[0] == pd.Timestamp("1996-03-11")
    assert df.loc[df["Concurso"] == LAST_SEEN, "data"].item() == pd.Timestamp("2026-11-26")
    assert df["data"].is_monotonic_increasing


def test_virada(df):
    seen = df[df["Concurso"] <= LAST_SEEN]
    assert seen.loc[seen["virada"], "Concurso"].tolist() == VIRADA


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


def test_sheet_counts_published():
    """A planilha em data/raw tem pelo menos os 3.091 concursos publicados."""
    v = io.validate(io.load_raw())
    assert v["last"] >= LAST_SEEN and v["n"] == v["last"]


def test_brl_roundtrip():
    for x in (0.0, 0.01, 1234.56, 3052431720.0, 164536680.47):
        assert io.parse_brl(io.format_brl(x)) == x
    assert io.format_brl(1234.5) == "R$1.234,50"


def test_api_matches_spreadsheet():
    """A API (ordem_sorteio.jsonl), convertida, reproduz a planilha em todos os concursos
    que as duas têm, nas colunas usadas pelas análises."""
    api = io.load_api()
    if not api:
        pytest.skip("respostas da API ainda não baixadas (python -m megasena.ordem baixar)")
    sheet = io.load_raw()
    conv = io.api_to_raw([api[n] for n in sorted(api)])
    assert io.compare_sources(sheet, conv) == []
    common = sorted(set(api) & set(sheet["Concurso"]))
    assert len(common) >= LAST_SEEN
    # também as colunas de texto, que as análises não usam
    a = conv.set_index("Concurso").loc[common]
    b = sheet.set_index("Concurso").loc[common]
    for col in ("Cidade / UF", "Observação"):
        assert ((a[col] == b[col]) | (a[col].isna() & b[col].isna())).all(), col


def test_compare_sources_detects_divergence():
    sheet = io.load_raw().head(5)
    other = sheet.copy()
    other.loc[2, "Bola1"] = 60
    problems = io.compare_sources(sheet, other)
    assert len(problems) == 1 and "concurso 3" in problems[0] and "Bola1" in problems[0]


def test_api_rows_extend_spreadsheet(tmp_path):
    """Concursos que só a API tem entram depois da planilha, marcados como fonte "api"."""
    import json
    api = io.load_api()
    if not api:
        pytest.skip("respostas da API ainda não baixadas")
    xlsx = tmp_path / "parcial.xlsx"
    with pd.ExcelWriter(xlsx) as w:
        io.load_raw().head(100).to_excel(w, sheet_name=io.RAW_SHEET, index=False)
    jl = tmp_path / "api.jsonl"
    jl.write_text("".join(json.dumps(api[n], ensure_ascii=False) + "\n" for n in range(1, 151)))
    raw = io.load_sources(xlsx, jl)
    assert raw["Concurso"].tolist() == list(range(1, 151))
    assert (raw["fonte"] == "planilha").sum() == 100 and (raw["fonte"] == "api").sum() == 50
    full = io.load_raw().head(150)
    pd.testing.assert_frame_equal(raw.drop(columns="fonte")[io.CHECKED_COLS], full[io.CHECKED_COLS],
                                  check_dtype=False)
