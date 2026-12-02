"""Trilha S: históricos sintéticos justos (controle negativo) e com viés plantado
(controle positivo), gerados pelo Go.

O viés é dado como probabilidades de inclusão por dezena (somando 6) e
convertido em pesos de Plackett-Luce com `megasena.power.calibrate_weights`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from megasena import power

from . import golearn
from .data import SYNTH_DIR

CALIB_SEED = 20261201


def inclusion_target(bias: dict[int, float]) -> np.ndarray:
    """Probabilidades de inclusão com as dezenas de `bias` fixadas (ex.: {10: 0.13})
    e as demais repartindo o resto por igual, para a soma dar 6."""
    t = np.full(60, np.nan)
    for ball, p in bias.items():
        t[ball - 1] = p
    free = np.isnan(t)
    t[free] = (6 - np.nansum(t)) / free.sum()
    return t


def biased_weights(bias: dict[int, float], seed: int = CALIB_SEED) -> list[float]:
    return np.exp(power.calibrate_weights(inclusion_target(bias), seed)).tolist()


def binary_hash() -> str:
    """SHA-256 do binário Go: muda quando o código Go muda (o build é determinístico)."""
    global _BIN_HASH
    if _BIN_HASH is None:
        _BIN_HASH = hashlib.sha256(golearn.BIN.read_bytes()).hexdigest()
    return _BIN_HASH


_BIN_HASH: str | None = None
# o que a última chamada de generate fez, por nome: (reaproveitados, gerados)
LAST: dict[str, tuple[int, int]] = {}


def history_key(seed: int, draws: int, bias: dict[int, float] | None = None, change_at: int = 0,
                change_range: tuple[int, int] | None = None, drift: bool = False) -> dict:
    """Tudo de que o arquivo depende, menos o número de históricos."""
    return {"seed": seed, "draws": draws,
            "bias": {str(k): v for k, v in sorted(bias.items())} if bias else None,
            "change_at": change_at if bias else 0,
            "change_range": list(change_range) if bias and change_range else None,
            "drift": bool(bias and drift), "calib_seed": CALIB_SEED}


def existing(name: str, key: dict) -> int:
    """Quantos históricos de data/synth/<name>.u64 servem para `key` (0 se nenhum)."""
    out, meta = SYNTH_DIR / f"{name}.u64", SYNTH_DIR / f"{name}.json"
    if not (out.exists() and meta.exists()):
        return 0
    m = json.loads(meta.read_text())
    if m.get("key") != key or out.stat().st_size != m["histories"] * key["draws"] * 8:
        return 0
    if m.get("megalearn") != binary_hash():
        return 0  # binário Go mudou: regerar é barato; o cache confere as pontuações por amostra
    return m["histories"]


def read_key(path: Path) -> dict:
    return json.loads(path.with_suffix(".json").read_text())["key"]


def generate(name: str, seed: int, histories: int, draws: int,
             bias: dict[int, float] | None = None, change_at: int = 0,
             change_range: tuple[int, int] | None = None, drift: bool = False) -> Path:
    """Garante data/synth/<name>.u64 com pelo menos `histories` históricos e devolve o caminho.

    Reaproveita o arquivo se a configuração (data/synth/<name>.json) for a mesma; se
    tiver menos históricos, gera só os que faltam (o histórico h depende só de seed e h,
    então o resultado é idêntico a gerar tudo de uma vez). Configuração diferente: refaz.

    change_range=(a, b): cada histórico sorteia o seu ponto de mudança em [a, b).
    drift=True: o viés cresce linearmente do ponto de mudança até o fim.
    """
    out, meta = SYNTH_DIR / f"{name}.u64", SYNTH_DIR / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    key = history_key(seed, draws, bias, change_at, change_range, drift)
    have = existing(name, key)
    if have >= histories:
        LAST[name] = (histories, 0)
        return out
    model = {"type": "uniform"}
    if bias:
        model = {"type": "weighted", "weights": biased_weights(bias), "change_at": change_at}
        if change_range:
            model["change_range"] = list(change_range)
        if drift:
            model["drift"] = True
    cfg = {"seed": seed, "histories": histories, "draws": draws, "model": model, "output": str(out)}
    if have:
        cfg["first"] = have
    golearn.gen(cfg)
    meta.write_text(json.dumps({"key": key, "histories": histories, "megalearn": binary_hash()}, indent=1))
    LAST[name] = (have, histories - have)
    return out
