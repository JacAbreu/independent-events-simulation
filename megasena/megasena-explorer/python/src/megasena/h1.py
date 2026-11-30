"""Teste confirmatório de H1, exatamente como registrado em reports/hipoteses.md.

Uso:
    python -m megasena.h1              # situação do teste; o resultado só quando B estiver completo
    python -m megasena.h1 --parcial    # resultado com os concursos de B que já existem (NÃO confirmatório)

H1: algumas dezenas saem com frequência diferente de 10% (o desvio da 10 e da 26 visto
em 1546–3091). Plano congelado antes de ver qualquer concurso de B:

  - A = concursos 1546–3091 (fixo); B = concursos 3092–3541 (M = 450, pela análise de poder).
  - Estatística: S = Σᵢ (fᵢᴬ − eᴬ)·(fᵢᴮ − eᴮ), e = 0,1 × nº de concursos do trecho.
  - Nulo: A fixo; B simulado como M sorteios uniformes, 100.000 réplicas, seed 20261127
    (megasena.simulation). p unilateral = P(S_nulo ≥ S_obs), com +1.
  - Decisão: rejeitar H0 (máquina justa) se p < 0,05. Teste único.
  - Secundárias, binomiais unilaterais com Bonferroni (α = 0,025 cada):
      H1a: a 10 sai em mais de 10% dos concursos de B;  H1b: a 26 sai em menos de 10%.

O resultado só vale como confirmação com os 450 concursos. Olhar antes e parar quando
parecer significativo infla o erro; por isso o parcial exige --parcial e vem marcado.
Independe do modo --tudo das outras análises: A e B são sempre os registrados.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from scipy import stats

from . import io, periodo, power
from .simulation import p_value_upper, simulate_draws

A = (periodo.SPLIT + 1, periodo.H1_SEEN)   # 1546–3091
B = periodo.H1_B                           # 3092–3541
M = B[1] - B[0] + 1                        # 450
REPS = 100_000
SEED = 20261127
ALPHA = 0.05
ALPHA_SEC = 0.025


def freqs(df, lo: int, hi: int) -> tuple[np.ndarray, int]:
    part = df[(df["Concurso"] >= lo) & (df["Concurso"] <= hi)]
    return power.frequencies(io.draws(part)), len(part)


def null_s(dev_a: np.ndarray, m: int, reps: int = REPS, seed: int = SEED) -> np.ndarray:
    """S sob o nulo, como registrado: B = m sorteios uniformes por réplica, uma réplica
    depois da outra no mesmo gerador (a mesma sequência de simulation.simulate_frequencies)."""
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        f = np.bincount(simulate_draws(m, rng).ravel(), minlength=61)[1:]
        out[r] = power.s_statistic(dev_a, f, m)
    return out


def run(df, reps: int = REPS) -> dict:
    fa, na = freqs(df, *A)
    if na != A[1] - A[0] + 1:
        raise ValueError(f"trecho A incompleto: {na} concursos")
    dev_a = fa - 0.1 * na
    fb, nb = freqs(df, B[0], B[1])
    res = {"n_a": na, "n_b": nb, "complete": nb == M}
    if nb == 0:
        return res
    s_obs = float(power.s_statistic(dev_a, fb, nb))
    null = null_s(dev_a, nb, reps)
    res.update(s=s_obs, p=p_value_upper(s_obs, null), sd_null=power.s_null_sd(dev_a, nb),
               f10=int(fb[9]), f26=int(fb[25]),
               p10=float(stats.binomtest(int(fb[9]), nb, 0.1, alternative="greater").pvalue),
               p26=float(stats.binomtest(int(fb[25]), nb, 0.1, alternative="less").pvalue))
    return res


def br(x: float, nd: int = 0) -> str:
    return f"{x:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m megasena.h1", description=__doc__.split("\n\n")[0])
    ap.add_argument("--parcial", action="store_true",
                    help="calcula com os concursos de B que já existem (exploratório, NÃO confirmatório)")
    ap.add_argument("--reps", type=int, default=REPS, help=f"réplicas do nulo (registrado: {br(REPS)})")
    a = ap.parse_args(argv)

    df = io.load_clean()
    last = int(df["Concurso"].max())
    nb = int(((df["Concurso"] >= B[0]) & (df["Concurso"] <= B[1])).sum())
    print("TESTE CONFIRMATÓRIO DE H1 (pré-registrado em reports/hipoteses.md)")
    print(f"   A = concursos {A[0]}–{A[1]} (fixo)   B = concursos {B[0]}–{B[1]} (M = {M})")
    print(f"   Último concurso nos dados: {last}.  B: {nb} de {M} concursos ({br(100 * nb / M, 1)}%).")
    if nb < M:
        falta = M - nb
        print(f"   Faltam {falta} concursos (~{br(falta / 150, 1)} anos ao ritmo de ~150 por ano)."
              " Atualize com `make atualizar`.")
    if a.reps != REPS:
        print(f"   Réplicas do nulo: {br(a.reps)} (o registrado é {br(REPS)}; resultado não oficial).")

    if nb < M and not a.parcial:
        print("\nO resultado só sai com os 450 concursos de B, como registrado.")
        print("Para ver o parcial (exploratório, não confirmatório): python -m megasena.h1 --parcial")
        return 0
    if nb == 0:
        print("\nAinda não há nenhum concurso de B.")
        return 0

    r = run(df, a.reps)
    official = r["complete"] and a.reps == REPS
    head = "RESULTADO CONFIRMATÓRIO" if official else \
        f"RESULTADO PARCIAL, {r['n_b']} de {M} concursos: EXPLORATÓRIO, NÃO usar para decidir"
    print(f"\n{head}")
    print(f"   S observado = {br(r['s'], 1)}  (DP sob o nulo ≈ {br(r['sd_null'], 1)})")
    print(f"   p unilateral = {br(r['p'], 4)}  ({br(a.reps)} réplicas, seed {SEED})")
    verdict = "rejeita H0: o desvio de A se repete em B" if r["p"] < ALPHA else "não rejeita H0: nada indica viés"
    print(f"   Decisão (p < 0,05): {verdict}" + ("" if official else "  [provisório]"))
    e = 0.1 * r["n_b"]
    print(f"\n   Secundárias (binomial unilateral, α = 0,025 cada):")
    print(f"   H1a: a 10 saiu {r['f10']} vezes (esperado {br(e, 1)}), p = {br(r['p10'], 4)} → "
          + ("confirma" if r["p10"] < ALPHA_SEC else "não confirma"))
    print(f"   H1b: a 26 saiu {r['f26']} vezes (esperado {br(e, 1)}), p = {br(r['p26'], 4)} → "
          + ("confirma" if r["p26"] < ALPHA_SEC else "não confirma"))
    if not official:
        print("\n   Com poucos concursos o teste tem pouco poder: 'não rejeita' aqui não é evidência de")
        print("   nada, e um p pequeno pode sumir. Só o resultado com os 450 concursos vale.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
