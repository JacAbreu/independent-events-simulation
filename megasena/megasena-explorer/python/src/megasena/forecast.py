"""Validação walk-forward do modelo de frequências contra o nulo de 10%.

Para cada bloco: estima pᵢ (beta-binomial, `megasena.bayes`) na janela de
treino e pontua as 60 indicadoras de cada concurso do bloco de teste.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import bayes
from .descriptive import presence
from .simulation import simulate_draws

P0 = 0.1
LL_NULL = -(P0 * np.log(P0) + (1 - P0) * np.log(1 - P0))  # log-loss esperado do nulo


@dataclass(frozen=True)
class WalkForward:
    pred: np.ndarray  # n_test×60 probabilidades previstas
    obs: np.ndarray  # n_test×60 indicadoras
    test_start: int  # índice do primeiro concurso pontuado

    def log_loss(self, p: np.ndarray | float) -> float:
        p = np.broadcast_to(p, self.obs.shape)
        return float(-np.mean(self.obs * np.log(p) + (1 - self.obs) * np.log(1 - p)))

    def brier(self, p: np.ndarray | float) -> float:
        return float(np.mean((np.broadcast_to(p, self.obs.shape) - self.obs) ** 2))

    @property
    def delta_log_loss(self) -> float:
        """LL_nulo − LL_modelo por célula (positivo = modelo melhor)."""
        return self.log_loss(P0) - self.log_loss(self.pred)

    @property
    def delta_brier(self) -> float:
        return self.brier(P0) - self.brier(self.pred)


def walk_forward(d: np.ndarray, train: int = 500, test: int = 100, step: int = 100,
                 expanding: bool = False) -> WalkForward:
    m = presence(d)
    n = len(m)
    cum = np.vstack([np.zeros((1, 60), dtype=int), np.cumsum(m, axis=0)])
    preds, obs = [], []
    for s in range(0, n - train, step):
        a = 0 if expanding else s
        b = s + train
        c = min(b + test, n)
        counts = cum[b] - cum[a]
        p = bayes.fit_counts(counts, b - a).posterior_mean()
        preds.append(np.tile(p, (c - b, 1)))
        obs.append(m[b:c])
    return WalkForward(np.vstack(preds), np.vstack(obs).astype(float), train)


def null_deltas(n: int, reps: int, seed: int, **kw) -> np.ndarray:
    """(ΔLL, ΔBrier) do mesmo walk-forward em históricos uniformes simulados."""
    rng = np.random.default_rng(seed)
    out = np.empty((reps, 2))
    for r in range(reps):
        wf = walk_forward(simulate_draws(n, rng), **kw)
        out[r] = wf.delta_log_loss, wf.delta_brier
    return out


def calibration(wf: WalkForward, bins: int = 10) -> np.ndarray:
    """Linhas (p previsto médio, frequência observada, nº de células) por quantil."""
    p = wf.pred.ravel()
    x = wf.obs.ravel()
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = [(p[idx == k].mean(), x[idx == k].mean(), (idx == k).sum())
            for k in range(len(edges) - 1) if (idx == k).any()]
    return np.array(rows)


def confusion(wf: WalkForward, threshold: float) -> dict:
    """Matriz de confusão prevendo 'sai' quando p > limiar (ilustração da taxa base)."""
    yhat = wf.pred > threshold
    y = wf.obs.astype(bool)
    tp = int((yhat & y).sum()); fp = int((yhat & ~y).sum())
    fn = int((~yhat & y).sum()); tn = int((~yhat & ~y).sum())
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": (tp + tn) / y.size,
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn)}
