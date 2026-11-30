"""Ingestão, validação e limpeza da planilha oficial da Caixa (etapa 1).

Migrado de `analises_iniciais/01_limpeza.py`, com caminhos absolutos a partir
da raiz do repositório.

Uso: ``python -m megasena.io`` regenera ``data/processed/megasena_limpo.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW_XLSX = ROOT / "data" / "raw" / "Mega-Sena-Resultado-Dataset.xlsx"
RAW_SHEET = "MEGA SENA"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "megasena_limpo.csv"

BALL_COLS = [f"Bola{i}" for i in range(1, 7)]
SORTED_COLS = [f"d{i}" for i in range(1, 7)]
MONEY_COLS = [
    "Rateio 6 acertos",
    "Rateio 5 acertos",
    "Rateio 4 acertos",
    "Acumulado 6 acertos",
    "Arrecadação Total",
    "Estimativa prêmio",
    "Acumulado Sorteio Especial Mega da Virada",
]


def parse_brl(value) -> float:
    """Converte texto monetário ``"R$1.234,56"`` em float.

    Recusa valores já numéricos: remover pontos de ``1234.5`` produziria
    ``12345``, então um número aqui indica mudança de formato da planilha.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if not isinstance(value, str):
        raise TypeError(f"valor monetário não textual (formato mudou?): {value!r}")
    text = value.replace("R$", "").replace(".", "").replace(",", ".").strip()
    return float(text) if text else np.nan


def load_raw(path: Path = RAW_XLSX) -> pd.DataFrame:
    """Lê a planilha bruta sem transformações."""
    return pd.read_excel(path, sheet_name=RAW_SHEET)


def is_virada(dates: pd.Series) -> pd.Series:
    """Marca a Mega da Virada: sorteio em 31/12 ou 01/01, a partir de 2008.

    Regra heurística herdada da etapa 1. Existem sorteios em 31/12 antes de
    2008 (concursos 148, 200, 725, 829, 931) que ela exclui de propósito; se
    eram especiais está a verificar.
    """
    md = dates.dt.strftime("%m-%d")
    return md.isin(["12-31", "01-01"]) & (dates.dt.year >= 2008)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Converte valores monetários e datas e acrescenta colunas derivadas."""
    df = raw.copy()
    for col in MONEY_COLS:
        df[col] = df[col].map(parse_brl)
    df["data"] = pd.to_datetime(df["Data do Sorteio"], format="%d/%m/%Y")
    df["virada"] = is_virada(df["data"])
    df["dia_semana"] = df["data"].dt.day_name()
    sorted_balls = np.sort(df[BALL_COLS].to_numpy(), axis=1)
    for i, col in enumerate(SORTED_COLS):
        df[col] = sorted_balls[:, i]
    return df


def validate(df: pd.DataFrame) -> dict:
    """Checagens de integridade; cada contagem de problema deve ser zero."""
    balls = df[BALL_COLS].to_numpy()
    s = np.sort(balls, axis=1)
    dates = pd.to_datetime(df["Data do Sorteio"], format="%d/%m/%Y")
    return {
        "n": len(df),
        "first": int(df["Concurso"].min()),
        "last": int(df["Concurso"].max()),
        "missing": sorted(set(range(1, int(df["Concurso"].max()) + 1)) - set(df["Concurso"])),
        "duplicated": df["Concurso"][df["Concurso"].duplicated()].tolist(),
        "out_of_range": int(((balls < 1) | (balls > 60)).sum()),
        "rows_with_repeated_ball": int((s[:, 1:] == s[:, :-1]).any(axis=1).sum()),
        "balls_ascending": bool((np.diff(balls, axis=1) > 0).all()),
        "dates_out_of_order": int((dates.diff().dt.days < 0).sum()),
        "repeated_combinations": int(pd.Series([tuple(r) for r in s]).duplicated().sum()),
    }


def build_clean(raw_path: Path = RAW_XLSX, out_path: Path = CLEAN_CSV) -> pd.DataFrame:
    """Pipeline da etapa 1: lê, valida, limpa e grava o CSV limpo."""
    raw = load_raw(raw_path)
    checks = validate(raw)
    problems = {k: v for k, v in checks.items()
                if k in ("missing", "duplicated", "out_of_range", "rows_with_repeated_ball",
                         "dates_out_of_order", "repeated_combinations") and v}
    if problems:
        raise ValueError(f"planilha falhou na validação: {problems}")
    df = clean(raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


def load_clean(path: Path = CLEAN_CSV) -> pd.DataFrame:
    """Lê o CSV limpo gerado por :func:`build_clean`."""
    return pd.read_csv(path, parse_dates=["data"])


def draws(df: pd.DataFrame) -> np.ndarray:
    """Matriz N×6 de dezenas ordenadas."""
    return df[SORTED_COLS].to_numpy()


if __name__ == "__main__":
    out = build_clean()
    print(f"{len(out)} concursos gravados em {CLEAN_CSV}")
