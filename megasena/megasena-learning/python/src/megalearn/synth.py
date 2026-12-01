"""Trilha S: históricos sintéticos justos (controle negativo) e com viés plantado
(controle positivo), gerados pelo Go.

O viés é dado como probabilidades de inclusão por dezena (somando 6) e
convertido em pesos de Plackett-Luce com `megasena.power.calibrate_weights`.
"""

from __future__ import annotations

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


def generate(name: str, seed: int, histories: int, draws: int,
             bias: dict[int, float] | None = None, change_at: int = 0,
             change_range: tuple[int, int] | None = None, drift: bool = False) -> Path:
    """Gera data/synth/<name>.u64 e devolve o caminho.

    change_range=(a, b): cada histórico sorteia o seu ponto de mudança em [a, b).
    drift=True: o viés cresce linearmente do ponto de mudança até o fim.
    """
    out = SYNTH_DIR / f"{name}.u64"
    out.parent.mkdir(parents=True, exist_ok=True)
    model = {"type": "uniform"}
    if bias:
        model = {"type": "weighted", "weights": biased_weights(bias), "change_at": change_at}
        if change_range:
            model["change_range"] = list(change_range)
        if drift:
            model["drift"] = True
    golearn.gen({"seed": seed, "histories": histories, "draws": draws,
                 "model": model, "output": str(out)})
    return out
