"""Ponte com o binário Go `megalearn` (contrato em go/SCHEMA.md)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .data import ROOT

BIN = ROOT / "go" / "bin" / "megalearn"


def _run(cmd: str, config: dict) -> dict:
    if not BIN.exists():
        raise FileNotFoundError(f"{BIN} não existe: rode `make go` em megasena-learning/")
    out = subprocess.run([str(BIN), cmd, "-"], input=json.dumps(config),
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"megalearn {cmd}: {out.stderr.strip()}")
    return json.loads(out.stdout)


def gen(config: dict) -> dict:
    return _run("gen", config)


def evaluate(config: dict) -> dict:
    return _run("eval", config)
