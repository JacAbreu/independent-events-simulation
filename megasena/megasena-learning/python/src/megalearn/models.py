"""Modelos da trilha, com hiperparâmetros fixados a priori (não ajustados nos dados reais).

Ordem = da mais simples para a mais complexa; é o critério de desempate na escolha.
"""

_WF = {"train": 500, "test": 100, "step": 100}
COUNTING = [
    {"name": "bayes_expansivel", "type": "bayes", **_WF, "expanding": True},
    {"name": "bayes_movel", "type": "bayes", **_WF, "expanding": False},          # janela 500
    {"name": "bayes_1000", "type": "bayes", **_WF, "expanding": False, "window": 1000},
    {"name": "bayes_1500", "type": "bayes", **_WF, "expanding": False, "window": 1500},
    # aprende a janela: em cada bloco, valida as candidatas nos 250 concursos anteriores
    {"name": "bayes_auto", "type": "bayes_auto", **_WF, "windows": [0, 1500, 1000, 500, 250], "val": 250},
    # ponto de mudança: média bayesiana sobre os pontos candidatos (a cada 50 concursos) e a
    # hipótese "sem viés"; prior esparso por dezena (go/internal/wf/changepoint.go)
    {"name": "bayes_ponto", "type": "changepoint", **_WF, "grid": 50, "kappa": 200.0,
     "pi_fair": 0.9, "p_null": 0.5},
]
# Logística: reajuste a cada 250 concursos (11 ajustes por histórico) para poupar CPU.
LOGISTIC = {"name": "logistica", "type": "logistic", "train": 500, "test": 250, "step": 250, "lambda": 1.0}
# Boosting (Python): reajuste a cada 500 concursos; parâmetros fixos, sem early stopping
# (o early stopping do scikit-learn separa validação ao acaso, misturando tempos).
BOOSTING = {"name": "boosting", "type": "hgb", "train": 500, "refit": 500,
            "max_iter": 60, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 1.0,
            "min_samples_leaf": 200}
ALL = COUNTING + [LOGISTIC, BOOSTING]
GO_TYPES = {"null", "bayes", "bayes_auto", "changepoint", "logistic"}


def spec(name: str) -> dict:
    for m in ALL:
        if m["name"] == name:
            return m
    raise SystemExit(f"modelo {name!r} não existe; opções: {', '.join(m['name'] for m in ALL)}")
