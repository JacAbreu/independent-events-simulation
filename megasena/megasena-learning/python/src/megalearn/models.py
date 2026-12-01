"""Modelos da trilha, com hiperparâmetros fixados a priori (não ajustados nos dados reais).

Ordem = da mais simples para a mais complexa; é o critério de desempate na escolha.
"""

COUNTING = [
    {"name": "bayes_expansivel", "type": "bayes", "train": 500, "test": 100, "step": 100, "expanding": True},
    {"name": "bayes_movel", "type": "bayes", "train": 500, "test": 100, "step": 100, "expanding": False},
]
# Logística: reajuste a cada 250 concursos (11 ajustes por histórico) para poupar CPU.
LOGISTIC = {"name": "logistica", "type": "logistic", "train": 500, "test": 250, "step": 250, "lambda": 1.0}
# Boosting (Python): reajuste a cada 500 concursos; parâmetros fixos, sem early stopping
# (o early stopping do scikit-learn separa validação ao acaso, misturando tempos).
BOOSTING = {"name": "boosting", "type": "hgb", "train": 500, "refit": 500,
            "max_iter": 60, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0,
            "min_samples_leaf": 200}
ALL = COUNTING + [LOGISTIC, BOOSTING]
GO_TYPES = {"null", "bayes", "logistic"}


def spec(name: str) -> dict:
    for m in ALL:
        if m["name"] == name:
            return m
    raise SystemExit(f"modelo {name!r} não existe; opções: {', '.join(m['name'] for m in ALL)}")
