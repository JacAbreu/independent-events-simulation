"""Beta-binomial empírico (shrinkage) para a probabilidade de cada dezena.

Modelo: pᵢ ~ Beta(0,1·κ, 0,9·κ), contagem ~ Binomial(n, pᵢ). A média do prior
fica fixa em 0,1 (as 60 probabilidades somam 6). A variância entre dezenas
τ² = 0,09/(κ+1) é estimada por momentos:

    τ̂² = max(0, média((p̂ᵢ − 0,1)²) − 0,09/n)

onde 0,09/n é o valor esperado do primeiro termo sob o nulo (já contando que
as contagens somam 6n). τ̂² = 0 ⇒ κ = ∞ ⇒ o modelo coincide com o nulo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .descriptive import frequencies


@dataclass(frozen=True)
class BetaBinomialFit:
    n: int
    counts: np.ndarray
    tau2: float
    kappa: float  # np.inf quando τ̂² = 0

    @property
    def tau(self) -> float:
        return float(np.sqrt(self.tau2))

    def posterior_mean(self) -> np.ndarray:
        if np.isinf(self.kappa):
            return np.full(60, 0.1)
        return (self.counts + 0.1 * self.kappa) / (self.n + self.kappa)

    def prob_above(self, ball: int, threshold: float = 0.1) -> float:
        """P(p_ball > threshold | dados). NaN quando o modelo é o nulo."""
        if np.isinf(self.kappa):
            return float("nan")
        c = self.counts[ball - 1]
        return float(stats.beta.sf(threshold, c + 0.1 * self.kappa,
                                   self.n - c + 0.9 * self.kappa))


def fit_counts(counts: np.ndarray, n: int) -> BetaBinomialFit:
    phat = counts / n
    tau2 = max(0.0, float(np.mean((phat - 0.1) ** 2)) - 0.09 / n)
    kappa = np.inf if tau2 == 0 else 0.09 / tau2 - 1
    return BetaBinomialFit(n, np.asarray(counts), tau2, max(kappa, 0.0))


def fit(d: np.ndarray) -> BetaBinomialFit:
    return fit_counts(frequencies(d), len(d))
