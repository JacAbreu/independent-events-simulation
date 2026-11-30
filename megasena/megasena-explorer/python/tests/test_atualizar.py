"""Atualização dos dados: só a checagem local (sem rede)."""

import pandas as pd

from megasena import atualizar, io


def _write(df, path):
    with pd.ExcelWriter(path) as w:
        df.to_excel(w, sheet_name=io.RAW_SHEET, index=False)


def test_same_sheet_is_accepted(tmp_path):
    new = tmp_path / "nova.xlsx"
    _write(io.load_raw(), new)
    assert atualizar.check_sheet(new) == []


def test_shorter_or_divergent_sheet_is_rejected(tmp_path):
    raw = io.load_raw()
    short = tmp_path / "curta.xlsx"
    _write(raw.head(3000), short)
    assert any("vai só até o concurso 3000" in p for p in atualizar.check_sheet(short))
    changed = raw.copy()
    changed.loc[10, "Rateio 4 acertos"] = "R$1,00"
    bad = tmp_path / "alterada.xlsx"
    _write(changed, bad)
    problems = atualizar.check_sheet(bad)
    assert len(problems) == 1 and "concurso 11" in problems[0]


def test_not_a_spreadsheet(tmp_path):
    f = tmp_path / "x.xlsx"
    f.write_text("não é planilha")
    assert "não deu para ler" in atualizar.check_sheet(f)[0]
