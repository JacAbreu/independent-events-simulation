"""Ponte Python → motor Go (`go/bin/megasim`). Contrato em `go/SCHEMA.md`."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np

from .io import ROOT

GO_DIR = ROOT / "go"
BINARY = GO_DIR / "bin" / "megasim"


def build(force: bool = False) -> None:
    """Compila o binário se ele não existir (ou se `force`)."""
    if BINARY.exists() and not force:
        return
    if shutil.which("go") is None:
        raise RuntimeError("Go não encontrado; instale-o ou rode `make go`")
    BINARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["go", "build", "-o", str(BINARY), "./cmd/megasim"], cwd=GO_DIR, check=True)


def available() -> bool:
    return BINARY.exists() or shutil.which("go") is not None


def run(config: dict) -> dict:
    """Executa um cenário e devolve o JSON de saída como dict."""
    build()
    proc = subprocess.run([str(BINARY), "-"], input=json.dumps(config), capture_output=True,
                          text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"megasim falhou: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def hits_fixed(bets: list[list[int]], draws: int, seed: int, weights=None,
               workers: int = 0) -> np.ndarray:
    """Matriz (apostas × 7) de acertos com estratégia fixa."""
    model = {"type": "uniform"} if weights is None else {
        "type": "weighted", "weights": [float(w) for w in weights]}
    out = run({"seed": seed, "draws": draws, "workers": workers, "model": model,
               "strategy": {"type": "fixed", "bets": [[int(x) for x in b] for b in bets]}})
    return np.array(out["hits"], dtype=np.int64)
