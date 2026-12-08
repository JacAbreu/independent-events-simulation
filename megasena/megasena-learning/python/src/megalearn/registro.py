"""Registro dos palpites: um JSON por linha em registro/palpites.jsonl.

Só se acrescenta, nunca se edita. Fazer commit do arquivo antes do sorteio é a
prova de que o palpite veio antes do resultado.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .data import ROOT

PATH = ROOT / "registro" / "palpites.jsonl"


def load(path: Path | None = None) -> list[dict]:
    path = path or PATH  # resolvido na chamada, para os testes poderem trocar PATH
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def paid(r: dict) -> bool:
    """Aposta do usuário paga na Caixa. Registros antigos, sem o campo, valem como pagos só se têm comprovante."""
    return bool(r.get("paga", "comprado_em" in r))


def effective(recs: list[dict]) -> list[dict]:
    """Aplica as correções (`tipo: "correcao"`) e as remove da lista.

    O arquivo só cresce: para corrigir um campo de um registro antigo, acrescenta-se uma linha
    {"tipo": "correcao", "alvo_criado_em": <criado_em do registro>, "campo": "paga", "valor": ...}.
    Só o campo `paga` de apostas do usuário pode ser corrigido; a última correção vale.
    """
    fix = {}
    for r in recs:
        if r.get("tipo") == "correcao" and r.get("campo") == "paga":
            fix[r["alvo_criado_em"]] = bool(r["valor"])
    return [{**r, "paga": fix[r["criado_em"]]} if r.get("tipo") == "usuario" and r["criado_em"] in fix else r
            for r in recs if r.get("tipo") != "correcao"]


def correction(target: dict, paga: bool, now: str, motivo: str) -> dict:
    return {"tipo": "correcao", "criado_em": now, "alvo_criado_em": target["criado_em"],
            "concurso": target.get("concurso"), "campo": "paga", "valor": paga, "motivo": motivo}


def append(rec: dict, path: Path | None = None) -> None:
    path = path or PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def code_version() -> str:
    """Commit do repositório, com '+alterado' se o código da trilha tiver mudanças não commitadas."""
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "go", "python"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ("+alterado" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"
