"""Curva de poder: a partir de que tamanho de viés os modelos o enxergam.

Uso: python -m megalearn.poder [--reps 300]

Uma dezena (a 10) com probabilidade de inclusão de 11% a 15%, nos dois aprendizados:
  todo   viés desde o concurso 1;
  ponto  viés a partir de um concurso sorteado entre 501 e 2600 (um por histórico).
Poder = fração dos históricos com ΔLL acima do quantil 95% dos históricos justos (S0),
com os mesmos 3091 concursos dos dados reais. Entram as contagens de referência e os
modelos escolhidos no último `make treinar` (reports/treino.json). As pontuações vão para o
cache (megalearn.cache): repetir custa segundos. Gera reports/poder.md.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import cache, data, models, synth
from .controles import SEED_S0
from .treino import WORKERS, cpu_seconds, dll

SIZES = [0.11, 0.12, 0.13, 0.14, 0.15]
BALL = 10
FAMILIES = {"todo": {"label": "aprendizado do todo", "change_range": None},
            "ponto": {"label": "aprendizado de um ponto em diante", "change_range": (500, 2600)}}
REFERENCE = ["bayes_expansivel", "bayes_1500", "bayes_1000"]


def chosen_models() -> list[str]:
    """Os escolhidos no último treino (sem repetir), seguidos das contagens de referência."""
    path = data.ROOT / "reports" / "treino.json"
    first = list(dict.fromkeys(json.loads(path.read_text())["escolhido"].values())) if path.exists() else []
    first = [m for m in first if models.spec(m)["type"] in models.GO_TYPES]
    return first + [m for m in REFERENCE if m not in first]
SEED_PODER = 20261204
REPORT = data.ROOT / "reports" / "poder.md"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.poder", description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps", type=int, default=300, help="históricos por tamanho de viés (padrão 300)")
    a = ap.parse_args(argv)
    t0 = cpu_seconds()
    n = len(data.real_draws())
    MODELS = chosen_models()
    specs = [models.spec(m) for m in MODELS]
    stats: dict = {}

    def scores(path):
        return cache.scores(path, a.reps, n, specs, {}, WORKERS, stats)

    s0 = synth.generate("s0_justo", SEED_S0, a.reps, n)
    crit = {m: float(np.quantile(dll(v), 0.95)) for m, v in scores(s0).items()}

    power: dict[str, dict[float, dict[str, float]]] = {f: {} for f in FAMILIES}
    k = 0
    for fam, cfg in FAMILIES.items():
        for p in SIZES:
            name = f"poder_{fam}_{round(p * 100)}"
            path = synth.generate(name, SEED_PODER + k, a.reps, n, bias={BALL: p}, change_range=cfg["change_range"])
            k += 1
            sc = scores(path)
            power[fam][p] = {m: float((dll(sc[m]) > crit[m]).mean()) for m in MODELS}
            # o histórico é refeito pela seed em décimos de segundo; as pontuações ficam no cache
            path.unlink()
            path.with_suffix(".json").unlink()
            print(f"  {cfg['label']}, {p:.0%}: " + ", ".join(f"{m} {v:.0%}" for m, v in power[fam][p].items()),
                  flush=True)

    pt = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    lines = ["# Curva de poder dos modelos (exploratório)", "",
             f"Gerado por `python -m megalearn.poder` em {time.strftime('%d/%m/%Y %H:%M')} "
             f"({round(cpu_seconds() - t0)} s de CPU), {a.reps} históricos por linha, {n} concursos cada. "
             f"Pontuações: {stats.get('reaproveitados', 0)} reaproveitadas do cache, {stats.get('avaliados', 0)} "
             f"calculadas agora. Primeira coluna: o modelo escolhido no último `make treinar`; as demais "
             f"são contagens de referência.", "",
             f"Viés plantado numa dezena (a {BALL:02d}): a probabilidade de inclusão sobe de 10% para o valor "
             "da linha. Poder = fração dos históricos em que o modelo supera o quantil 95% do ΔLL em "
             "históricos justos (falso positivo de 5%). O valor de referência usual é 80%.", ""]
    for fam, cfg in FAMILIES.items():
        when = ("desde o concurso 1" if cfg["change_range"] is None else
                f"a partir de um concurso sorteado entre {cfg['change_range'][0] + 1} e {cfg['change_range'][1]}")
        lines += [f"## {cfg['label'].capitalize()} (viés {when})", "",
                  "| Viés | " + " | ".join(MODELS) + " |", "|---|" + "---|" * len(MODELS)]
        for p in SIZES:
            lines.append(f"| {pt(p)} | " + " | ".join(pt(power[fam][p][m]) for m in MODELS) + " |")
        reach = {m: next((p for p in SIZES if power[fam][p][m] >= 0.8), None) for m in MODELS}
        lines += ["", "Menor viés com poder ≥ 80%: " + "; ".join(
            f"{m}: {pt(p) if p else 'acima de ' + pt(SIZES[-1])}" for m, p in reach.items()) + ".", ""]
    lines += ["Para comparar: o achado em aberto da dezena 10 no histórico real é de 11,8% (365 saídas em "
              "3.091 concursos), e o da 26 é de 8,1%. É um viés tamanho ~12% que o modelo precisaria ver: "
              "veja a linha de 12% acima para a chance de detectá-lo."]
    REPORT.write_text("\n".join(lines) + "\n")
    print()
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
