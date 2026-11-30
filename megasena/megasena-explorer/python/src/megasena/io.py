"""Ingestão, validação e limpeza da planilha oficial da Caixa (etapa 1).

Migrado de `analises_iniciais/01_limpeza.py`, com caminhos absolutos a partir
da raiz do repositório.

Uso: ``python -m megasena.io`` regenera ``data/processed/megasena_limpo.csv``.

Fontes, ambas em ``data/raw/`` e nunca editadas à mão:
  - a planilha oficial da Caixa (``Mega-Sena-Resultado-Dataset.xlsx``);
  - as respostas brutas da API do portal de loterias (``ordem_sorteio.jsonl``, uma
    linha JSON por concurso), baixadas por ``megasena.ordem`` / ``megasena.atualizar``.
A planilha manda. A API só completa os concursos posteriores ao último da planilha,
convertidos para o formato dela; onde as duas se sobrepõem, têm de concordar.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW_XLSX = ROOT / "data" / "raw" / "Mega-Sena-Resultado-Dataset.xlsx"
RAW_SHEET = "MEGA SENA"
API_JSONL = ROOT / "data" / "raw" / "ordem_sorteio.jsonl"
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


# ------------------------------------------------------- API do portal de loterias

def format_brl(x: float) -> str:
    """Inverso de :func:`parse_brl`: ``1234.56`` → ``"R$1.234,56"`` (como na planilha)."""
    return "R$" + f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def load_api(path: Path = API_JSONL) -> dict[int, dict]:
    """Respostas brutas da API, por número de concurso (a última linha vale, se repetida)."""
    if not path.exists():
        return {}
    out = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                j = json.loads(line)
                out[int(j["numero"])] = j
    return out


def _cities(entries: list[dict]):
    """``listaMunicipioUFGanhadores`` no formato da coluna "Cidade / UF" da planilha."""
    if not entries:
        return np.nan
    parts = []
    for c in entries:
        city, uf = c["municipio"].strip(), c["uf"].strip()
        parts.append(city if uf in ("", "--", "XX") else (f"{city}/{uf}" if city else uf))
    return "; ".join(parts)


def api_to_raw(records: list[dict]) -> pd.DataFrame:
    """Converte respostas da API para as colunas e formatos da planilha oficial.

    Conferido nos concursos 1–3091: todas as colunas usadas nas análises batem com a
    planilha (teste ``test_api_matches_spreadsheet``).
    """
    rows = []
    for j in records:
        tier = {r["faixa"]: r for r in j["listaRateioPremio"]}
        balls = sorted(int(x) for x in j["listaDezenas"])
        rows.append({
            "Concurso": int(j["numero"]),
            "Data do Sorteio": j["dataApuracao"],
            **{c: b for c, b in zip(BALL_COLS, balls)},
            "Ganhadores 6 acertos": tier[1]["numeroDeGanhadores"],
            "Cidade / UF": _cities(j["listaMunicipioUFGanhadores"]),
            "Rateio 6 acertos": format_brl(tier[1]["valorPremio"]),
            "Ganhadores 5 acertos": tier[2]["numeroDeGanhadores"],
            "Rateio 5 acertos": format_brl(tier[2]["valorPremio"]),
            "Ganhadores 4 acertos": tier[3]["numeroDeGanhadores"],
            "Rateio 4 acertos": format_brl(tier[3]["valorPremio"]),
            "Acumulado 6 acertos": format_brl(j["valorAcumuladoProximoConcurso"]),
            "Arrecadação Total": format_brl(j["valorArrecadado"]),
            "Estimativa prêmio": format_brl(j["valorEstimadoProximoConcurso"]),
            "Acumulado Sorteio Especial Mega da Virada": format_brl(j["valorAcumuladoConcursoEspecial"]),
            "Observação": (j["observacao"] or "").replace("\r\n", "") or np.nan,
        })
    return pd.DataFrame(rows)


# Colunas que as análises usam; nelas planilha e API têm de concordar.
CHECKED_COLS = ["Concurso", "Data do Sorteio", *BALL_COLS,
                "Ganhadores 6 acertos", "Ganhadores 5 acertos", "Ganhadores 4 acertos",
                "Rateio 6 acertos", "Rateio 5 acertos", "Rateio 4 acertos",
                "Acumulado 6 acertos", "Arrecadação Total", "Estimativa prêmio",
                "Acumulado Sorteio Especial Mega da Virada"]


def compare_sources(sheet: pd.DataFrame, api: pd.DataFrame) -> list[str]:
    """Divergências entre planilha e API nos concursos presentes nas duas."""
    a = api.set_index("Concurso")
    b = sheet.set_index("Concurso")
    common = b.index.intersection(a.index)
    problems = []
    for col in CHECKED_COLS[1:]:
        x, y = b.loc[common, col], a.loc[common, col]
        bad = common[(x.astype(str) != y.astype(str)).to_numpy()]
        for c in bad[:5]:
            problems.append(f"concurso {c}, {col}: planilha {b.loc[c, col]!r} ≠ API {a.loc[c, col]!r}")
        if len(bad) > 5:
            problems.append(f"{col}: mais {len(bad) - 5} divergências")
    return problems


def load_sources(xlsx: Path = RAW_XLSX, api_path: Path = API_JSONL) -> pd.DataFrame:
    """Planilha + concursos da API posteriores a ela, no formato da planilha.

    Acrescenta a coluna ``fonte`` ("planilha" ou "api"). Falha se planilha e API
    divergirem em algum concurso que as duas têm.
    """
    sheet = load_raw(xlsx).assign(fonte="planilha")
    api = load_api(api_path)
    if not api:
        return sheet
    api_df = api_to_raw([api[n] for n in sorted(api)])
    problems = compare_sources(sheet, api_df)
    if problems:
        raise ValueError("planilha e API divergem:\n  " + "\n  ".join(problems))
    extra = api_df[api_df["Concurso"] > sheet["Concurso"].max()].assign(fonte="api")
    return pd.concat([sheet, extra[sheet.columns]], ignore_index=True)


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


def build_clean(raw_path: Path = RAW_XLSX, out_path: Path = CLEAN_CSV,
                api_path: Path = API_JSONL) -> pd.DataFrame:
    """Pipeline da etapa 1: lê (planilha + API), valida, limpa e grava o CSV limpo."""
    raw = load_sources(raw_path, api_path)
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


def describe(df: pd.DataFrame) -> str:
    """Resumo de uma linha: quantos concursos e de qual fonte."""
    text = (f"{len(df)} concursos (1 a {int(df['Concurso'].max())}, "
            f"{df['Data do Sorteio'].iloc[0]} a {df['Data do Sorteio'].iloc[-1]})")
    if "fonte" in df and (df["fonte"] == "api").any():
        api = df.loc[df["fonte"] == "api", "Concurso"]
        text += f"; planilha até {int(api.min()) - 1}, API de {int(api.min())} a {int(api.max())}"
    return text


if __name__ == "__main__":
    out = build_clean()
    print(f"{describe(out)} gravados em {CLEAN_CSV.relative_to(ROOT)}")
