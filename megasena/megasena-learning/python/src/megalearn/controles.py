"""Controles da trilha S para o modelo de contagem (exploratório).

Roda o mesmo walk-forward em:
  R   concursos reais 1–3091;
  S0  históricos justos (controle negativo: distribuição nula de ΔLL);
  S1  históricos com viés plantado a partir do concurso 1546 (controle positivo: poder).

Uso: python -m megalearn.controles [--reps 1000] [--bias 10=0.13]
"""

from __future__ import annotations

import argparse

import numpy as np

from . import data, golearn, synth

SEED_S0 = 20261201
SEED_S1 = 20261202
CHANGE_AT = 1545  # índice 0-based do concurso 1546
MODELS = [
    {"name": "bayes_movel", "type": "bayes", "train": 500, "test": 100, "step": 100, "expanding": False},
    {"name": "bayes_expansivel", "type": "bayes", "train": 500, "test": 100, "step": 100, "expanding": True},
]


def scores(path, histories: int, draws: int) -> dict[str, np.ndarray]:
    out = golearn.evaluate({"input": str(path), "draws": draws, "histories": histories, "models": MODELS})
    return {k: np.array([s["delta_log_loss"] for s in v]) for k, v in out["scores"].items()}


def parse_bias(items: list[str]) -> dict[int, float]:
    return {int(k): float(v) for k, v in (x.split("=") for x in items)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.controles", description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps", type=int, default=1000, help="históricos por controle (padrão 1000)")
    ap.add_argument("--bias", nargs="+", default=["10=0.13"], help="viés plantado, ex.: 10=0.13 26=0.08")
    a = ap.parse_args(argv)
    bias = parse_bias(a.bias)

    d = data.real_draws()
    n = len(d)
    real = scores(data.write(data.SYNTH_DIR / "real_1_3091.u64", data.to_masks(d)), 1, n)
    s0 = scores(synth.generate("s0_justo", SEED_S0, a.reps, n), a.reps, n)
    s1 = scores(synth.generate("s1_vies", SEED_S1, a.reps, n, bias=bias, change_at=CHANGE_AT), a.reps, n)

    print(f"Concursos 1–{n}; {a.reps} históricos por controle; viés plantado {bias} a partir do 1546.")
    print("ΔLL = log-loss do nulo − log-loss do modelo, por célula (positivo = modelo melhor).\n")
    print(f"{'modelo':<18}{'ΔLL real':>12}{'p (vs S0)':>11}{'S0 média':>12}{'S1 média':>12}{'poder 5%':>10}")
    for m in real:
        r, z, b = real[m][0], s0[m], s1[m]
        p = (1 + (z >= r).sum()) / (1 + len(z))
        crit = np.quantile(z, 0.95)
        print(f"{m:<18}{r:>12.2e}{p:>11.3f}{z.mean():>12.2e}{b.mean():>12.2e}{(b > crit).mean():>10.1%}")
    print("\npoder 5% = fração dos históricos S1 em que o modelo passa do quantil 95% de S0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
