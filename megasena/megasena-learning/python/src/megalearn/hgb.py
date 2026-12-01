"""Gradient boosting (scikit-learn) sobre os atributos calculados pelo Go.

Mesmo protocolo e mesmas métricas do walk-forward em Go: treino nos concursos
[MIN_T, b), previsão do bloco seguinte, ΔLL e ΔBrier por célula contra o nulo,
posição média das sorteadas e acertos das 6 mais prováveis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import data, golearn

MIN_T = 100  # igual a wf.MinT no Go
NF = 7
P0 = 0.1
SEED = 20261203


def features(input_path: Path, draws: int, histories: int, out: Path) -> np.memmap:
    """Gera (via Go) e abre o arquivo de atributos: histories × (draws+1) × 60 × NF."""
    golearn._run("features", {"input": str(input_path), "draws": draws,
                              "histories": histories, "output": str(out)})
    return np.memmap(out, dtype="<f4", mode="r").reshape(histories, draws + 1, 60, NF)


def _model(spec: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=spec["max_iter"], learning_rate=spec["learning_rate"],
        max_leaf_nodes=spec["max_leaf_nodes"], l2_regularization=spec["l2_regularization"],
        min_samples_leaf=spec["min_samples_leaf"], early_stopping=False, random_state=SEED)


def _fit(spec: dict, f: np.ndarray, y: np.ndarray, b: int) -> HistGradientBoostingClassifier:
    m = _model(spec)
    m.fit(np.asarray(f[MIN_T:b]).reshape(-1, NF), y[MIN_T:b].ravel())
    return m


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    """Métricas de um bloco de previsões p (T×60) contra as indicadoras y (T×60)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = y * np.log(p) + (1 - y) * np.log(1 - p)
    ll0 = y * np.log(P0) + (1 - y) * np.log(1 - P0)
    order = np.lexsort((np.broadcast_to(np.arange(60), p.shape), -p), axis=1)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(1, 61)[None, :].repeat(len(p), 0), axis=1)
    return {"delta_log_loss": float((ll - ll0).mean()),
            "delta_brier": float(((P0 - y) ** 2 - (p - y) ** 2).mean()),
            "cells": int(y.size),
            "mean_rank": float(rank[y == 1].mean()),
            "top6_hits": float(((rank <= 6) & (y == 1)).sum() / len(y))}


def run(spec: dict, f: np.ndarray, masks: np.ndarray) -> dict:
    """Walk-forward num histórico: f = (draws+1)×60×NF, masks = draws bitmasks."""
    y = data.presence(masks).astype(float)
    n = len(masks)
    preds = []
    for b in range(spec["train"], n, spec["refit"]):
        c = min(b + spec["refit"], n)
        m = _fit(spec, f, y, b)
        preds.append(m.predict_proba(np.asarray(f[b:c]).reshape(-1, NF))[:, 1].reshape(c - b, 60))
    return scores(np.vstack(preds), y[spec["train"]:])


def predict(spec: dict, f: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """60 probabilidades do próximo concurso, treinando em todo o histórico."""
    y = data.presence(masks).astype(float)
    m = _fit(spec, f, y, len(masks))
    return m.predict_proba(np.asarray(f[len(masks)]))[:, 1]
