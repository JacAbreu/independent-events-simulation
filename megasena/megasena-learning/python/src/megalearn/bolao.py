"""Apostas de bolão montadas com as probabilidades do modelo aprendido.

Uso: python -m megalearn.bolao --n 2 --dezenas 9 [--saida bolao_9.txt]
     make bolao N=2 DEZENAS=9 [SAIDA=bolao_9.txt]

As probabilidades vêm do modelo escolhido pelo `make treinar`, treinado com todos os
concursos já sorteados (a mesma conta da versão atualizada do `palpite`). Viram pesos de
sorteio (Plackett-Luce, `megasena.power.calibrate_weights`) e as apostas saem do
`megasena.apostas.choose`, com os critérios do explorer:
  1. duas apostas têm no máximo 2 dezenas em comum;
  2. no máximo k // 3 dezenas até 31 e nada de 3 consecutivas (combinações pouco populares);
  3. entre as que cumprem 1 e 2, as de maior chance de sena segundo o modelo.

Num sorteio justo toda aposta tem a mesma chance, e a avaliação (`make avaliar`) não mostrou
que o modelo preveja melhor que o acaso: o IC do ΔLL contém o zero. O critério 3 não custa
nada, mas também não garante nada. Não grava no registro de palpites.
"""

from __future__ import annotations

import argparse
from math import comb

import numpy as np

from megasena import apostas, io, power
from megasena.prob import br

from . import models
from .palpite import default_models, probabilities

SEED_WEIGHTS = 20261208  # calibração dos pesos a partir das probabilidades do modelo


def model_weights(p: np.ndarray, seed: int = SEED_WEIGHTS) -> np.ndarray:
    """Pesos de Plackett-Luce cujas probabilidades de inclusão batem com `p` (normalizado para somar 6)."""
    p = np.asarray(p, dtype=float)
    return np.exp(power.calibrate_weights(p * 6 / p.sum(), seed))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megalearn.bolao", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2, help="número de apostas (padrão 2)")
    ap.add_argument("--dezenas", type=int, default=6, help="dezenas por aposta, de 6 a 15 (padrão 6)")
    ap.add_argument("--saida", help="grava as apostas neste arquivo, uma por linha")
    ap.add_argument("--sims", type=int, default=2_000_000, help="sorteios simulados (padrão 2 milhões)")
    a = ap.parse_args(argv)
    if a.n < 1:
        ap.error("--n precisa ser pelo menos 1")
    if not 6 <= a.dezenas <= 15:
        ap.error("--dezenas vai de 6 a 15")
    if a.sims < apostas.SIM_CHUNK:
        ap.error(f"--sims precisa ser pelo menos {apostas.SIM_CHUNK}")

    last = int(io.load_clean()["Concurso"].max())
    name = default_models()["todo"]
    spec = models.spec(name)
    p = probabilities(spec, last)
    w = model_weights(p)
    pick = apostas.choose(w, a.n, apostas.SEED_PICK, k=a.dezenas)
    rng = np.random.default_rng(apostas.SEED_RANDOM)
    rand = [sorted(int(x) for x in rng.choice(60, a.dezenas, replace=False) + 1) for _ in range(a.n)]
    designs = {f"Escolhidas (modelo {name})": pick, "Aleatórias (comparação)": rand}
    custo = a.n * comb(a.dezenas, 6)
    title = (f"{a.n} APOSTAS DE {a.dezenas} DEZENAS COM O MODELO {name} TREINADO ATÉ O {last} "
             f"(custo de {br(custo)} apostas simples)")

    res = apostas.evaluate(designs, w, a.sims)
    print(title)
    top = sorted(int(i) + 1 for i in np.argsort(-p)[:6])
    print(f"   6 dezenas mais prováveis no modelo: {apostas.bet_str(top)} "
          f"(de {br(100 * p.min(), 1)}% a {br(100 * p.max(), 1)}%; nulo 10%)\n")
    apostas.print_table(res, a.sims)
    print("   VIÉS HIPOTÉTICO aqui = o mundo em que as probabilidades do modelo fossem as verdadeiras.")
    apostas.print_bets("Apostas escolhidas", pick)
    print(f"\n   Critérios: no máx. 2 dezenas em comum entre duas apostas; no máx. {a.dezenas // 3} dezenas "
          "até 31 e nada\n   de 3 consecutivas (menos populares); entre essas, as de maior sena segundo o modelo.")
    if a.saida:
        apostas.write_bets(a.saida, pick, title)
        print(f"\n   Gravadas em {a.saida}.")
    print("\nNum sorteio justo, quaisquer apostas distintas têm a mesma chance de sena. O modelo não mostrou\n"
          "prever melhor que o acaso (IC do ΔLL contém o zero, ver reports/avaliacao.md); escolher por ele\n"
          "não custa nada, mas não aumenta a chance real. Os critérios 1 e 2 mudam a chance de prêmios\n"
          "menores e o risco de dividir o prêmio.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
