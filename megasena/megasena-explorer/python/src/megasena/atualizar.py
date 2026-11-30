"""Atualiza os resultados da Mega-Sena a partir das fontes oficiais da Caixa.

Uso:
    python -m megasena.atualizar             # ou: make atualizar
    python -m megasena.atualizar --so-api    # não tenta a planilha

1. Tenta baixar a planilha oficial (o endereço do link "Download de resultados" do
   portal). Só substitui data/raw/Mega-Sena-Resultado-Dataset.xlsx se a nova passar
   na validação e repetir exatamente os concursos que a antiga já tinha.
2. Baixa da API do portal os concursos que faltam em data/raw/ordem_sorteio.jsonl,
   até o último realizado. Retomável: se cair no meio, rode de novo.
3. Regera data/processed/megasena_limpo.csv: a planilha, completada pela API nos
   concursos que ela ainda não tem, com as duas conferidas entre si.

Nada é editado à mão. As análises continuam limitadas aos concursos 1–3091: os
seguintes ficam reservados ao teste prospectivo de H1 (reports/hipoteses.md).
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path

from . import io, ordem

XLSX_URL = ("https://servicebus2.caixa.gov.br/portaldeloterias/api/resultados/download"
            "?modalidade=Mega-Sena")


def download_sheet(dest: Path) -> str | None:
    """Baixa a planilha oficial em `dest`. Devolve o motivo, se não conseguir."""
    req = urllib.request.Request(XLSX_URL, headers=ordem.HEADERS | {"Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            content = r.read()
    except urllib.error.HTTPError as e:
        body = e.read()[:300].decode("utf-8", "replace")
        return f"o servidor respondeu {e.code} ({body.strip() or e.reason})"
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return f"sem conexão ({e})"
    if not content.startswith(b"PK"):  # todo .xlsx é um arquivo zip
        return "a resposta não é uma planilha .xlsx"
    dest.write_bytes(content)
    return None


def check_sheet(new_path: Path, old_path: Path = io.RAW_XLSX) -> list[str]:
    """Problemas que impedem trocar a planilha antiga pela nova (lista vazia = pode)."""
    try:
        new = io.load_raw(new_path)
        io.clean(new)  # o formato (datas, valores em R$) ainda é o esperado?
    except Exception as e:
        return [f"não deu para ler como a planilha da Caixa: {e}"]
    v = io.validate(new)
    problems = [f"{k}: {v[k]}" for k in ("missing", "duplicated", "out_of_range",
                                         "rows_with_repeated_ball", "dates_out_of_order",
                                         "repeated_combinations") if v[k]]
    if old_path.exists():
        old = io.load_raw(old_path)
        if v["last"] < int(old["Concurso"].max()):
            problems.append(f"a nova vai só até o concurso {v['last']}; a atual vai até "
                            f"{int(old['Concurso'].max())}")
        problems += io.compare_sources(old, new)
    return problems


def update_sheet() -> str:
    """Passo 1. Devolve uma linha de resumo."""
    tmp = io.RAW_XLSX.with_name(".planilha-baixada.xlsx")
    try:
        why = download_sheet(tmp)
        if why:
            return f"indisponível: {why}. Seguindo com a API."
        problems = check_sheet(tmp)
        if problems:
            return ("baixada, mas NÃO usada (a atual fica como está):\n      "
                    + "\n      ".join(problems[:10]))
        last = int(io.load_raw(tmp)["Concurso"].max())
        tmp.replace(io.RAW_XLSX)
        return f"atualizada, vai até o concurso {last}."
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megasena.atualizar", description=__doc__.split("\n\n")[0])
    ap.add_argument("--so-api", action="store_true", help="não tenta baixar a planilha oficial")
    a = ap.parse_args(argv)

    print("1) Planilha oficial da Caixa: ", end="", flush=True)
    print("pulada (--so-api)." if a.so_api else update_sheet())

    print("2) API do portal de loterias: ", end="", flush=True)
    try:
        last = ordem.latest()
    except Exception as e:
        print(f"sem resposta ({e}).")
        print("   Nada foi alterado. Tente de novo mais tarde.")
        return 1
    have = io.load_api()
    missing = sum(1 for n in range(1, last + 1) if n not in have)
    print(f"último concurso realizado: {last}; faltam {missing} no arquivo local.")
    if missing:
        ordem.download(last)

    print("3) Dados limpos: ", end="", flush=True)
    try:
        df = io.build_clean()
    except ValueError as e:
        print(f"NÃO regerados.\n   {e}")
        return 1
    print(f"{io.describe(df)}.")
    print(f"   Gravado em {io.CLEAN_CSV.relative_to(io.ROOT)}.")
    print(f"\nAs análises continuam usando só os concursos 1 a {ordem.LAST_SEEN}. Os seguintes ficam")
    print("reservados para o teste confirmatório da hipótese H1 (reports/hipoteses.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
